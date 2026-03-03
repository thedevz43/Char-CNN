"""
model_hybrid.py
===============
Model C: Hybrid  Multi-Scale CNN  +  BiGRU  +  Structural MLP

Architecture
------------
Inputs:
  seq_input  : (200,)  integer char sequence
  feat_input : (18,)   structural feature vector

Shared Embedding(VOCAB, 64) used by both CNN and BiGRU branches.

Branch A - CNN encoder (position-invariant n-gram matching):
  emb (200, 64)
  Conv1D(128, 3) + BN + MaxPool(2) + Dropout(0.3)  -> (100, 128)
  Conv1D(64,  5) + BN + MaxPool(2) + Dropout(0.3)  -> (50,  64)
  Conv1D(32,  7) + BN + GlobalMaxPool + Dropout(0.3) -> (32,)

Branch B - BiGRU encoder (sequential / positional URL structure):
  Same shared emb (200, 64)
  Bidirectional(GRU(32)) -> (64,)
  Forward GRU: learns "hostname ends at first /"
  Backward GRU: learns "query params start after ?"
  CNN GlobalMaxPool cannot learn this positional structure.

Branch C - Structural MLP encoder (18 syntactic features -> 32):
  Dense(64, relu) + Dropout(0.3)
  Dense(32, relu) + Dropout(0.3) -> (32,)

Fusion:
  Concatenate([CNN(32), BiGRU(64), Struct(32)]) -> (128,)
  Dense(128, relu) + Dropout(0.5)
  Dense(64,  relu)
  Output(4,  softmax, float32)

Total parameters: ~134K (well under 1.2M budget)
"""

import tensorflow as tf
from tensorflow.keras import layers, regularizers, Model

from feature_extraction import VOCAB_SIZE, MAX_SEQ_LEN, N_STRUCTURAL_FEATURES


def build_hybrid(
    vocab_size: int = VOCAB_SIZE,
    max_len: int = MAX_SEQ_LEN,
    n_features: int = N_STRUCTURAL_FEATURES,
    n_classes: int = 4,
    embed_dim: int = 64,
    l2: float = 1e-3,
    dropout_conv: float = 0.3,
    dropout_dense: float = 0.5,
) -> Model:
    """
    Build and return the Hybrid model (not yet compiled).

    Parameters
    ----------
    vocab_size   : vocabulary size for the embedding layer
    max_len      : character sequence length
    n_features   : number of structural features (18)
    n_classes    : number of output classes
    embed_dim    : embedding dimensionality shared by CNN and BiGRU
    l2           : L2 coefficient for fusion dense layers
    dropout_conv : dropout after each conv/struct block
    dropout_dense: dropout in fusion head

    Returns
    -------
    tf.keras.Model  with two inputs: [char_seq, structural_features]
    """
    # Inputs
    seq_input  = layers.Input(shape=(max_len,),    name='char_seq')
    feat_input = layers.Input(shape=(n_features,), name='structural_features')

    # Shared embedding - both CNN and BiGRU use the same weights
    emb = layers.Embedding(vocab_size, embed_dim, name='char_embedding')(seq_input)

    # ===== Branch A: CNN encoder =====
    xa = layers.Conv1D(128, 3, padding='same', activation='relu', name='cnn_conv1')(emb)
    xa = layers.BatchNormalization(name='cnn_bn1')(xa)
    xa = layers.MaxPooling1D(2, name='cnn_pool1')(xa)
    xa = layers.Dropout(dropout_conv, name='cnn_drop1')(xa)

    xa = layers.Conv1D(64, 5, padding='same', activation='relu', name='cnn_conv2')(xa)
    xa = layers.BatchNormalization(name='cnn_bn2')(xa)
    xa = layers.MaxPooling1D(2, name='cnn_pool2')(xa)
    xa = layers.Dropout(dropout_conv, name='cnn_drop2')(xa)

    xa = layers.Conv1D(32, 7, padding='same', activation='relu', name='cnn_conv3')(xa)
    xa = layers.BatchNormalization(name='cnn_bn3')(xa)
    xa = layers.GlobalMaxPooling1D(name='cnn_gmp')(xa)
    xa = layers.Dropout(dropout_conv, name='cnn_drop3')(xa)
    # xa: (batch, 32)

    # ===== Branch B: BiGRU encoder =====
    xb = layers.Bidirectional(
        layers.GRU(32, return_sequences=False),
        name='bigru',
    )(emb)
    # xb: (batch, 64)  -- 32 forward + 32 backward units

    # ===== Branch C: Structural MLP encoder =====
    xc = layers.Dense(64, activation='relu', name='struct_dense1')(feat_input)
    xc = layers.Dropout(dropout_conv, name='struct_drop1')(xc)
    xc = layers.Dense(32, activation='relu', name='struct_dense2')(xc)
    xc = layers.Dropout(dropout_conv, name='struct_drop2')(xc)
    # xc: (batch, 32)

    # ===== Fusion: 32 + 64 + 32 = 128 =====
    merged = layers.Concatenate(name='concat')([xa, xb, xc])

    x = layers.Dense(
        128, activation='relu',
        kernel_regularizer=regularizers.l2(l2),
        name='fusion_dense1',
    )(merged)
    x = layers.Dropout(dropout_dense, name='fusion_drop1')(x)
    x = layers.Dense(64, activation='relu', name='fusion_dense2')(x)

    output = layers.Dense(n_classes, activation='softmax', dtype='float32', name='output')(x)

    model = Model(
        inputs=[seq_input, feat_input],
        outputs=output,
        name='HybridCNN_BiGRU',
    )
    return model


def compile_model(model: Model, learning_rate: float = 1e-3) -> Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy'],
    )
    return model


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import numpy as np
    m = build_hybrid()
    m = compile_model(m)
    m.summary()
    total = m.count_params()
    print(f'\nTotal parameters: {total:,}')
    assert total < 1_200_000, f'Parameter budget exceeded: {total:,}'
    dummy_seq  = np.zeros((4, MAX_SEQ_LEN), dtype=np.int32)
    dummy_feat = np.zeros((4, N_STRUCTURAL_FEATURES), dtype=np.float32)
    out = m.predict([dummy_seq, dummy_feat], verbose=0)
    print(f'Output shape: {out.shape}  (sums={out.sum(axis=1).round(3)})')
