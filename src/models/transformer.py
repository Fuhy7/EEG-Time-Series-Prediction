"""Transformer / Gated Attention 模型定义。"""

import tensorflow as tf
from tensorflow.keras import Input, Model, layers


def build_transformer(input_shape, num_heads: int = 4, ff_dim: int = 128, num_blocks: int = 2, dropout_rate: float = 0.1):
    seq_len, feature_dim = input_shape
    inputs = Input(shape=input_shape)
    pos_indices = tf.range(start=0, limit=seq_len, delta=1)
    pos_encoding = layers.Embedding(input_dim=seq_len, output_dim=feature_dim)(pos_indices)
    x = inputs + pos_encoding

    for _ in range(num_blocks):
        attn_output = layers.MultiHeadAttention(num_heads=num_heads, key_dim=feature_dim)(x, x)
        attn_output = layers.Dropout(dropout_rate)(attn_output)
        gate = layers.Dense(feature_dim, activation="sigmoid")(x)
        x = layers.LayerNormalization()(gate * attn_output + (1 - gate) * x)

        ff = layers.Dense(ff_dim, activation="gelu")(x)
        ff = layers.Dense(feature_dim)(ff)
        ff = layers.Dropout(dropout_rate)(ff)
        x = layers.LayerNormalization()(layers.Add()([x, ff]))

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="gelu")(x)
    outputs = layers.Dense(feature_dim)(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4), loss="mse", metrics=["mae"])
    return model
