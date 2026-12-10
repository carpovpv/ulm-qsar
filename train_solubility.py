import csv
import json
import os
import sys
import random
import time 
from typing import List, Sequence, Tuple
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.SaltRemover import SaltRemover

from config import UlmConfig
from tf_setup import init_tensorflow

# 1. Initialize TensorFlow BEFORE importing models/pipelines
cfg = UlmConfig(
    gpu_ids="1",
    seed=45, #int(time.time()),
    batch_size=32,
    epochs=50,
    output_dir="gen_solubility",
    precision_policy="float32"
)

tf, _ = init_tensorflow(cfg)

from tokenizer import BaseTokenizer, CharSmilesTokenizer
from pipelines.smi2smi import generate_random_smiles
from models.smi2smi import build_smi2smi_models
from qsar.cnn_head import QsarCNNConfig, build_smiles_cnn_extractor
from qsar.qsar_model import QsarTaskSpec, build_transformer_cnn_qsar

from callbacks import GpuThermalGuardCallback, GracefulInterruptCallback

RDLogger.DisableLog("rdApp.*")



# =============================================================================
# 1. DATASET LOADING, SPLITTING & TARGET SCALING
# =============================================================================
def load_solubility_csv(
    csv_path: str,
    tokenizer: BaseTokenizer,
    max_len: int = 256,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 657488,
):
    """Load `solubility.csv`, deduplicate by canonical SMILES, and split leak-free."""
    rng = random.Random(seed)
    remover = SaltRemover()
    records = {}

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        # Auto-detect SMILES and target column names (case-insensitive)
        headers = reader.fieldnames or []
        smi_col = next((h for h in headers if h.lower() in {"smiles", "smi"}), headers)
        val_col = next((h for h in headers if h != smi_col), headers)

        for row in reader:
            raw_smi = (row.get(smi_col) or "").strip()
            raw_val = (row.get(val_col) or "").strip()
            if not raw_smi or not raw_val:
                continue

            try:
                val = float(raw_val)
                if np.isnan(val):
                    continue
            except ValueError:
                continue

            mol = Chem.MolFromSmiles(raw_smi)
            if mol is None:
                continue
            mol = remover.StripMol(mol, dontRemoveEverything=True)
            if mol is None or mol.GetNumAtoms() == 0:
                continue

            canon_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            if len(canon_smi) > (max_len - 2) or not tokenizer.is_valid(canon_smi):
                continue

            if canon_smi not in records:
                records[canon_smi] = val

    all_items = list(records.items())
    rng.shuffle(all_items)

    n_total = len(all_items)
    n_test = int(n_total * test_fraction)
    n_val = int(n_total * val_fraction)

    test_items = all_items[:n_test]
    val_items = all_items[n_test : n_test + n_val]
    train_items = all_items[n_test + n_val :]

    y_min, y_max = None, None
    if len(train_items):

        # Compute mean & std strictly on the training split
        train_vals = np.array([v for _, v in train_items], dtype=np.float32)

        # min / max scaling 
        y_min = np.min(train_vals)
        y_max = np.max(train_vals)

        # increase 10% 
        add = 0.01 * (y_max - y_min)
        y_max = y_max + add
        y_min = y_min - add

        print("Regression:", y_min, "to", y_max, "scaling... [0 - 1].");

    return train_items, val_items, test_items, y_min, y_max


def augment_regression_split(
    items: Sequence[Tuple[str, float]],
    tokenizer: BaseTokenizer,
    y_min: float,
    y_max: float,
    n_augmentations: int = 10,
    max_len: int = 256,
    seed: int = 657488,
) -> List[Tuple[str, float]]:
    """Expand `(canon_smi, raw_y)` into `(random_smi, scaled_y)` pairs."""
    rng = random.Random(seed)
    augmented: List[Tuple[str, float]] = []

    for canon_smi, raw_y in items:
        scaled_y = 0.9 + 0.8 * (raw_y - y_max) / (y_max - y_min)

        mol = Chem.MolFromSmiles(canon_smi)
        variants = generate_random_smiles(
            mol, n_augmentations=n_augmentations, isomeric=True, rng=rng
        )
        for v in variants:
            if len(v) <= (max_len - 2) and tokenizer.is_valid(v):
                augmented.append((v, scaled_y))

    return augmented


# =============================================================================
# 2. BATCH GENERATOR & STEP-DECAY CALLBACK
# =============================================================================
class QsarRegressionSequence(tf.keras.utils.Sequence):
    """Yields `(src_tokens, y_with_mask)` batches for single-task regression."""

    def __init__(
        self,
        pairs: Sequence[Tuple[str, float]],
        tokenizer: BaseTokenizer,
        batch_size: int = 32,
        shuffle: bool = True,
        seed: int = 657488,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.pairs = list(pairs)
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = random.Random(seed)
        if self.shuffle:
            self.rng.shuffle(self.pairs)

    def __len__(self) -> int:
        return int(np.ceil(len(self.pairs) / self.batch_size))

    def __getitem__(self, idx: int):
        batch = self.pairs[idx * self.batch_size : (idx + 1) * self.batch_size]
        smiles = [smi for smi, _ in batch]
        targets = np.array([val for _, val in batch], dtype=np.float32)

        x = self.tokenizer.encode_batch(smiles, add_bos=True, add_eos=True)
        # Pack [target_value, validity_mask=1.0] -> shape (batch_size, 2)
        y_packed = np.stack([targets, np.ones_like(targets)], axis=-1)
        return x, y_packed

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.pairs)


class LrStepCallback(tf.keras.callbacks.Callback):
    """Replicates MessagerCallback learning rate schedule:
    - Linear warmup over the first `warmup_steps` (64) batches up to 1 / 64 (~0.0156)
    - Inverse-step decay (1 / step) down to `min_lr` (1e-4)
    """

    def __init__(self, warmup_steps: int = 64, min_lr: float = 1e-4, fixed_lr: bool = False):
        super().__init__()
        self.steps = 0
        self.warmup_steps = warmup_steps
        self.min_lr = min_lr
        self.fixed_lr = fixed_lr

    def on_batch_begin(self, batch, logs=None):
        self.steps += 1
        if not self.fixed_lr:
            lr = min(1.0, self.steps / self.warmup_steps) / max(self.steps, self.warmup_steps)
            if lr < self.min_lr:
                lr = self.min_lr
            self.model.optimizer.learning_rate.assign(lr)


# =============================================================================
# 3. TEST-TIME AUGMENTATION (TTA) EVALUATION
# =============================================================================
def evaluate_with_tta(
    model: tf.keras.Model,
    test_items: Sequence[Tuple[str, float]],
    tokenizer: BaseTokenizer,
    y_min: float,
    y_max: float,
    n_tta: int = 10,
    max_len: int = 256,
    batch_size: int = 64,
    seed: int = 657488,
):
    """Average predictions across `n_tta` random SMILES per molecule and compute RMSE & R2."""
    rng = random.Random(seed)
    y_true_raw = []
    y_pred_raw = []
    y_pred_std = []

    for canon_smi, raw_y in test_items:
        mol = Chem.MolFromSmiles(canon_smi)
        variants = generate_random_smiles(mol, n_augmentations=n_tta, isomeric=True, rng=rng)
        valid_vars = [v for v in variants if len(v) <= (max_len - 2) and tokenizer.is_valid(v)]
        if not valid_vars:
            valid_vars = [canon_smi]

        x_vars = tokenizer.encode_batch(valid_vars, add_bos=True, add_eos=True)
        preds_scaled = model.predict(x_vars, batch_size=batch_size, verbose=0).reshape(-1)
        preds_unscaled = (preds_scaled - 0.9) / 0.8 * (y_max - y_min) + y_max

        y_true_raw.append(raw_y)
        y_pred_raw.append(float(np.mean(preds_unscaled)))
        y_pred_std.append(float(np.std(preds_unscaled)))

    y_true_arr = np.array(y_true_raw, dtype=np.float32)
    y_pred_arr = np.array(y_pred_raw, dtype=np.float32)

    rmse = float(np.sqrt(np.mean((y_true_arr - y_pred_arr) ** 2)))
    ss_res = float(np.sum((y_true_arr - y_pred_arr) ** 2))
    ss_tot = float(np.sum((y_true_arr - np.mean(y_true_arr)) ** 2))
    r2 = 1.0 - (ss_res / max(ss_tot, 1e-12))

    return rmse, r2, y_true_arr, y_pred_arr, np.array(y_pred_std, dtype=np.float32)


# =============================================================================
# 4. MAIN TRAINING ENTRYPOINT
# =============================================================================
def main():
    csv_path_train = f"test/t{sys.argv[1]}.csv"
    csv_path_test = f"test/p{sys.argv[1]}.csv"
    p_file = f"test/r{sys.argv[1]}.txt"

    encoder_weights = "gen/canon_encoder.weights.h5"

    tokenizer = CharSmilesTokenizer(cfg)

    # 1. Load & split solubility.csv
    train_items, val_items, test_items, y_min, y_max = load_solubility_csv(
        csv_path=csv_path_train,
        tokenizer=tokenizer,
        max_len=cfg.max_len,
        val_fraction=0.0,
        test_fraction=0.0,
        seed=cfg.seed,
    )
    print(
        f"Molecules -> Train: {len(train_items)} | Val: {len(val_items)} | Test: {len(test_items)} "
        f"| Target Min: {y_min:.3f}, Max: {y_max:.3f}"
    )

    # Save target scaler stats for future inference
    with open(os.path.join(cfg.output_dir, "scaler.json"), "w", encoding="utf-8") as f:
        json.dump({"y_min": y_min, "y_max": y_max}, f, indent=2)

    # 2. Augment training molecules (10x) & validation molecules (1x)
    train_pairs = augment_regression_split(
        train_items, tokenizer, y_min, y_max, n_augmentations=10, max_len=cfg.max_len, seed=cfg.seed
    )

    #val_cnt = int(0.1 * len(train_pairs))
    #val_pairs = train_pairs[ : val_cnt]
    #train_pairs = train_pairs[ val_cnt : ]

    #val_pairs = augment_regression_split(
    #    val_items, tokenizer, y_min, y_max, n_augmentations=10, max_len=cfg.max_len, seed=cfg.seed
    #)

    train_seq = QsarRegressionSequence(train_pairs, tokenizer, batch_size=cfg.batch_size, shuffle=True, seed=cfg.seed)
    #val_seq = QsarRegressionSequence(val_pairs, tokenizer, batch_size=cfg.batch_size, shuffle=False, seed=cfg.seed)

    # 3. Build Transformer-CNN Regression Model
    _, encoder_model, _ = build_smi2smi_models(cfg, tokenizer)
    encoder_model.load_weights(encoder_weights)

    cnn_extractor = build_smiles_cnn_extractor(
        QsarCNNConfig(input_dim=cfg.embedding_size, output_dim=512)
    )

    qsar_model = build_transformer_cnn_qsar(
        encoder_model=encoder_model,
        cnn_extractor=cnn_extractor,
        tasks=[QsarTaskSpec(name="Solubility", task_type="regression")],
        learning_rate=1e-4,
        freeze_encoder=True)

    qsar_model.summary()

    # 4. Train with Best-Checkpoint Saving & LR Drop
    best_weights_path = os.path.join(cfg.output_dir, "solubility_best.weights.h5")
    callbacks = [
       GracefulInterruptCallback(),
       GpuThermalGuardCallback(cfg),
       LrStepCallback(warmup_steps=64, min_lr=1e-4, fixed_lr=False),
       tf.keras.callbacks.ModelCheckpoint( filepath=best_weights_path,
                                          monitor="train_loss",
                                          save_best_only=True,
                                          save_weights_only=True,
                                          verbose=1)]

    qsar_model.fit( train_seq,
                   #validation_data=val_seq,
                   epochs=200,
                   callbacks=callbacks)

    # 5. Load best validation checkpoint & evaluate with 10x Test-Time Augmentation
    #qsar_model.load_weights(best_weights_path)

    _, _, test_items, _, _ = load_solubility_csv(
        csv_path=csv_path_test,
        tokenizer=tokenizer,
        max_len=cfg.max_len,
        val_fraction=0.0,
        test_fraction=1.0,
        seed=cfg.seed,
    )
    print(
        f"Molecules -> Test: {len(test_items)} "
    )

    rmse, r2, y_true, y_pred, y_std_pred = evaluate_with_tta(model=qsar_model,
                                                             test_items=test_items,
                                                             tokenizer=tokenizer,
                                                             y_min=y_min,
                                                             y_max=y_max,
                                                             n_tta=10,
                                                             max_len=cfg.max_len,
                                                             seed=cfg.seed)

    print("\n" + "=" * 55)
    print(f"Test Set Results (10x TTA) -> RMSE: {rmse:.4f} | R²: {r2:.4f}")
    print("=" * 55)

    with open(p_file, "w") as fp:
        for (smi, _), t, p, s in list(zip(test_items, y_true, y_pred, y_std_pred)):
            print(f"{t:6.2f}\t{p:6.2f}", file=fp)
            print(f"  {smi:<35} | True: {t:6.2f} | Pred: {p:6.2f} ± {s:.2f}")


if __name__ == "__main__":
    main()

