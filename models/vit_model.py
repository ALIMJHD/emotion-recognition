from tensorflow.keras.layers import (
    Input, Conv2D, Reshape, Add, LayerNormalization, MultiHeadAttention,
    Dense, Dropout, GlobalAveragePooling1D
)
from tensorflow.keras.models import Model
from .base_model import EmotionModel
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class PositionalEmbedding(layers.Layer):
    """Learnable pos-emb with correct (1, N, D) shape for broadcasting."""
    def __init__(self, dim, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim

    def build(self, input_shape):
        # input_shape: (batch, num_patches, dim)
        num_patches = input_shape[1]
        self.pos = self.add_weight(
            name="pos_emb",
            shape=(1, num_patches, self.dim),
            initializer="random_normal",
            trainable=True,
        )

    def call(self, x):
        return x + self.pos


def build_vit_backbone(input_shape,
                       patch_size=16,
                       projection_dim=256,
                       transformer_layers=8,
                       num_heads=4,
                       mlp_dim=512,
                       dropout=0.1):
    """
    Simple ViT backbone (patchify -> pos embed -> Transformer encoder x L -> GAP).
    """
    inputs = Input(shape=input_shape, name="image")

    # Patch embedding via Conv2D (linear projection of patches)
    x = Conv2D(
        filters=projection_dim,
        kernel_size=patch_size,
        strides=patch_size,
        padding="valid",
        name="patch_embedding"
    )(inputs)

    # Flatten to (tokens, dim) — use -1 to avoid static-shape issues
    x = Reshape((-1, projection_dim), name="flatten_patches")(x)

    # Learnable positional embedding (1, tokens, dim)
    x = PositionalEmbedding(projection_dim, name="positional_embedding")(x)

    # Transformer encoder blocks
    for i in range(transformer_layers):
        # Self-attention block
        x1 = LayerNormalization(epsilon=1e-6, name=f"ln1_{i}")(x)
        attn = MultiHeadAttention(
            num_heads=num_heads,
            key_dim=projection_dim // num_heads,
            dropout=dropout,
            name=f"mha_{i}",
        )(x1, x1)
        x = Add(name=f"add_attn_{i}")([x, attn])

        # MLP block
        x2 = LayerNormalization(epsilon=1e-6, name=f"ln2_{i}")(x)
        mlp = Dense(mlp_dim, activation="gelu", name=f"mlp_dense1_{i}")(x2)
        mlp = Dropout(dropout, name=f"mlp_dropout_{i}")(mlp)
        mlp = Dense(projection_dim, name=f"mlp_dense2_{i}")(mlp)
        x = Add(name=f"add_mlp_{i}")([x, mlp])

    # Head input
    x = LayerNormalization(epsilon=1e-6, name="pre_head_ln")(x)
    x = GlobalAveragePooling1D(name="token_gap")(x)

    return Model(inputs=inputs, outputs=x, name="vit_backbone")


class ViTModel(EmotionModel):
    def build_model(self, input_shape, num_classes):
        base = build_vit_backbone(
            input_shape=input_shape,
            patch_size=16,           # "b16" patches
            projection_dim=256,
            transformer_layers=8,
            num_heads=4,
            mlp_dim=512,
            dropout=0.1
        )
        for layer in base.layers:
            layer.trainable = True

        x = Dropout(0.4)(base.output)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        out = Dense(num_classes, activation='softmax')(x)
        return Model(inputs=base.input, outputs=out)
