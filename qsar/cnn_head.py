from dataclasses import dataclass, field
from typing import List

import tensorflow as tf 
from tensorflow.keras import layers

@dataclass
class QsarCNNConfig:
    """Configuration for Karpov's Text-CNN + Highway molecular descriptor extractor.
    https://link.springer.com/article/10.1186/s13321-020-00423-w
    """

    input_dim: int = 64  # Must match encoder embedding_size
    kernel_sizes: List[int] = field(
        default_factory=lambda: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20]
    )
    num_filters: List[int] = field(
        default_factory=lambda: [100, 200, 200, 200, 200, 100, 100, 100, 100, 100, 160, 160]
    )
    dropout_rate: float = 0.25
    output_dim: int = 512       # Outputs a fixed (batch_size, 256) vector, in concordanse with yandex gpt 
    highway_bias: float = -1.0  # Initializes transform gate toward carrying identity

class HighwayLayer(layers.Layer):
    """Gated Highway layer (Srivastava et al., 2015), https://arxiv.org/abs/1505.00387 """

    def __init__(self, units: int, bias_init: float = -1.0, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.bias_init = bias_init
        self.transform_gate = layers.Dense(
            units=units,
            activation="sigmoid",
            bias_initializer=tf.keras.initializers.Constant(bias_init),
            name="highway_transform_gate",
        )
        self.transformed_proj = layers.Dense(
            units=units,
            activation="relu",
            name="highway_transformed_proj",
        )

    def call(self, inputs):
        t_gate = self.transform_gate(inputs)
        c_gate = 1.0 - t_gate
        h_trans = self.transformed_proj(inputs)
        return (t_gate * h_trans) + (c_gate * inputs)

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units, "bias_init": self.bias_init})
        return config


def build_smiles_cnn_extractor(
    cfg: QsarCNNConfig = QsarCNNConfig(),
    name: str = "smiles_qsar_cnn",
) -> tf.keras.Model:
    """Build a standalone, mask-aware Qsar-CNN + Highway feature extractor.

    Input:
        encoder_seq: Tensor of shape `(batch_size, seq_len, input_dim)` ].
    Output:
        fixed_vec: Tensor of shape `(batch_size, cfg.output_dim)` in `float32`.
    """
    if len(cfg.kernel_sizes) != len(cfg.num_filters):
        raise ValueError("`kernel_sizes` and `num_filters` must have the same length.")

    seq_in = layers.Input(shape=(None, cfg.input_dim), name="encoder_sequence")    

    # 1. Parallel 1D Convolutions (padding='same' preserves 1-to-1 timestep alignment)
    pooled_branches = []
    for k_size, n_filt in zip(cfg.kernel_sizes, cfg.num_filters):
        conv = layers.Conv1D(
            filters=n_filt,
            kernel_size=k_size,
            padding="valid",
            kernel_initializer="he_normal",
            activation="relu",
            name=f"conv1d_k{k_size}",
        )(seq_in)
        pooled = layers.GlobalMaxPooling1D(name=f"maxpool_k{k_size}")(conv)
        pooled_branches.append(pooled)

    # Concatenate -> (batch_size, 1620)
    concat = layers.Concatenate(axis=-1, name="cnn_concat")(pooled_branches)
    dropped = layers.Dropout(rate=cfg.dropout_rate, name="cnn_dropout")(concat)

    # 2. Dense projection + Gated Highway Network -> (batch_size, 256?)
    dense = layers.Dense(cfg.output_dim, activation="relu", name="cnn_dense")(dropped)
    highway = HighwayLayer(
        units=cfg.output_dim, bias_init=cfg.highway_bias, name="cnn_highway"
    )(dense)

    # Cast output to float32 for downstream numerical stability under mixed_float16
    fixed_vec = layers.Activation("linear", dtype="float32", name="molecular_embedding")(highway)

    return tf.keras.Model(inputs=seq_in, outputs=fixed_vec, name=name)


