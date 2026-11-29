from dataclasses import dataclass
from typing import Dict, List, Literal

import tensorflow as tf
from tensorflow.keras import layers

TaskType = Literal["regression", "classification"]

@dataclass
class QsarTaskSpec:
    """Defines a single QSAR endpoint."""
    name: str
    task_type: TaskType

class MaskedMseLoss(tf.keras.losses.Loss):
    """Mean Squared Error ignoring missing labels where mask == 0."""

    def __init__(self, name: str = "masked_mse", **kwargs):
        super().__init__(reduction="sum_over_batch_size", name=name, **kwargs)

    def call(self, y_true, y_pred):
        # y_true has shape (batch, 2): col 0 = target value, col 1 = validity mask (1.0 or 0.0)
        target = tf.cast(y_true[:, 0:1], tf.float32)
        mask = tf.cast(y_true[:, 1:2], tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        sq_err = tf.square(target - y_pred) * mask
        return tf.reduce_sum(sq_err) / tf.maximum(tf.reduce_sum(mask), 1.0)


class MaskedBinaryCrossentropyLoss(tf.keras.losses.Loss):
    """Binary Cross-Entropy ignoring missing labels where mask == 0."""

    def __init__(self, name: str = "masked_bce", **kwargs):
        super().__init__(reduction="sum_over_batch_size", name=name, **kwargs)

    def call(self, y_true, y_pred):
        # y_true has shape (batch, 2): col 0 = target label (0/1), col 1 = validity mask (1.0 or 0.0)
        target = tf.cast(y_true[:, 0:1], tf.float32)
        mask = tf.cast(y_true[:, 1:2], tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        eps = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        bce = -(target * tf.math.log(y_pred) + (1.0 - target) * tf.math.log(1.0 - y_pred))
        return tf.reduce_sum(bce * mask) / tf.maximum(tf.reduce_sum(mask), 1.0)


def build_transformer_cnn_qsar(
    encoder_model: tf.keras.Model,
    cnn_extractor: tf.keras.Model,
    tasks: List[QsarTaskSpec],
    learning_rate: float = 1e-4,
    freeze_encoder: bool = True,
) -> tf.keras.Model:
    """Connects the Transformer encoder and Qsar-CNN extractor to multi-task QSAR heads.

    Args:
        encoder_model: Pretrained `smi2smi_encoder` taking `uint8` token IDs.
        cnn_extractor: Trainable `smiles_text_cnn` outputting `(batch, 256)` embeddings.
        tasks: List of `QsarTaskSpec` defining regression/classification targets.
        learning_rate: Adam learning rate (default 1e-4 as in ulm-qsar).
        freeze_encoder: If True, freezes Transformer encoder weights (standard ulm-qsar).

    Returns:
        Compiled multi-task `tf.keras.Model`.
        Each target `y` passed to `fit()` should have shape `(batch_size, 2)`,
        where `[:, 0]` is the label and `[:, 1]` is the validity mask (`1.0` or `0.0`).
    """
    encoder_model.trainable = not freeze_encoder

    src_tokens = layers.Input(shape=(None,), dtype="uint8", name="src_tokens")

    # 1. Contextual sequence embeddings -> (batch, seq_len, d_model)
    seq_repr = encoder_model(src_tokens, training=not freeze_encoder)

    # 2. Fixed-size molecular vector -> (batch, 256)
    mol_embedding = cnn_extractor(seq_repr)

    # 3. Multi-task output heads (float32 for mixed-precision stability)
    outputs = []
    losses: Dict[str, tf.keras.losses.Loss] = {}

    for task in tasks:
        if task.task_type == "regression":
            out = layers.Dense(
                1,
                activation="linear",
                dtype="float32",
                name=task.name,
            )(mol_embedding)
            losses[task.name] = MaskedMseLoss(name=f"{task.name}_mse")
        elif task.task_type == "classification":
            out = layers.Dense(
                1,
                activation="sigmoid",
                dtype="float32",
                name=task.name,
            )(mol_embedding)
            losses[task.name] = MaskedBinaryCrossentropyLoss(name=f"{task.name}_bce")
        else:
            raise ValueError(f"Unsupported task_type: {task.task_type}")

        outputs.append(out)

    qsar_model = tf.keras.Model(
        inputs=src_tokens,
        outputs=outputs,
        name="transformer_cnn_qsar",
    )

    qsar_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=losses,
    )
    return qsar_model


