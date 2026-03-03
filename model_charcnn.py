"""
model_charcnn.py
================
Model A — Multi-Scale Parallel Character CNN  (TextCNN variant)

Architecture
------------
Input: integer sequence of shape (200,)

Embedding(VOCAB_SIZE, 128)
    │
    ├── Conv1D(128, 2) → BN → GlobalMaxPool  ← bigram motifs  (e.g. ".e", "@p")
    ├── Conv1D(128, 3) → BN → GlobalMaxPool  ← trigram        (e.g. "php", "exe", "cmd")
    ├── Conv1D(128, 4) → BN → GlobalMaxPool  ← 4-gram         (e.g. "http", ".zip")
    ├── Conv1D(128, 5) → BN → GlobalMaxPool  ← 5-gram         (e.g. "login", "https")
    └── Conv1D( 64, 7) → BN → GlobalMaxPool  ← 7-gram         (e.g. "paypal.", "account")
    │
Concatenate([all branches])  → (576,)
Dropout(0.5)
Dense(256, relu, L2=0.001)  → Dropout(0.4)
Dense(128, relu, L2=0.001)  → Dropout(0.3)
Dense(4,   softmax, float32)

Total parameters: ~483K (under 1.2M budget)

Why parallel beats sequential
------------------------------
The old sequential design (Conv→Pool→Conv→Pool→Conv) means Conv2 operates on
MaxPool(Conv1)'s output — a 2× downsampled, max-aggregated feature map. By the
third layer, position resolution is halved twice. Parallel branches each receive
the FULL embedding sequence (200 × 128) with independent gradient paths, so
a 2-gram filter and a 7-gram filter are equally well-trained.

This is especially important for the benign↔phishing confusion: phishing tokens
like "paypal" (6 chars) need a 6+ gram filter to activate reliably, but short
deceptive tokens like "@" (1 char) need a 2-gram context filter. Both are
captured simultaneously in parallel.
"""

import tensorflow as tf
from tensorflow.keras import layers, regularizers, Model

from feature_extraction import VOCAB_SIZE, MAX_SEQ_LEN


def build_charcnn(
    vocab_size: int = VOCAB_SIZE,
    max_len: int = MAX_SEQ_LEN,
    n_classes: int = 4,
    embed_dim: int = 128,
    l2: float = 1e-3,
    dropout_conv: float = 0.5,
    dropout_dense: float = 0.4,
) -> Model:
    seq_input = layers.Input(shape=(max_len,), name='char_seq')

    emb = layers.Embedding(
        input_dim=vocab_size,
        output_dim=embed_dim,
        name='char_embedding',
    )(seq_input)  # (batch, 200, 128)

    # --- Parallel multi-scale convolutions ---
    branches = []
    kernel_configs = [
        (128, 2, 'k2'),
        (128, 3, 'k3'),
        (128, 4, 'k4'),
        (128, 5, 'k5'),
        (64,  7, 'k7'),
    ]
    for filters, ksize, tag in kernel_configs:
        x = layers.Conv1D(
            filters, kernel_size=ksize,
            padding='same', activation='relu',
            name=f'conv_{tag}',
        )(emb)
        x = layers.BatchNormalization(name=f'bn_{tag}')(x)
        x = layers.GlobalMaxPooling1D(name=f'gmp_{tag}')(x)
        branches.append(x)

    # --- Merge ---
    merged = layers.Concatenate(name='concat')(branches)  # (batch, 576)
    x = layers.Dropout(dropout_conv, name='drop_merge')(merged)

    # --- Dense head ---
    x = layers.Dense(
        256, activation='relu',
        kernel_regularizer=regularizers.l2(l2),
        name='dense1_256',
    )(x)
    x = layers.Dropout(dropout_dense, name='drop_d1')(x)

    x = layers.Dense(
        128, activation='relu',
        kernel_regularizer=regularizers.l2(l2),
        name='dense2_128',
    )(x)
    x = layers.Dropout(dropout_dense - 0.1, name='drop_d2')(x)

    output = layers.Dense(n_classes, activation='softmax', dtype='float32', name='output')(x)

    model = Model(inputs=seq_input, outputs=output, name='CharCNN_MultiScale')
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
    m = build_charcnn()
    m = compile_model(m)
    m.summary()
    total = m.count_params()
    print(f'\nTotal parameters: {total:,}')
    assert total < 1_200_000, f'Parameter budget exceeded: {total:,}'
    dummy = np.zeros((4, MAX_SEQ_LEN), dtype=np.int32)
    out = m.predict(dummy, verbose=0)
    print(f'Output shape: {out.shape}  (sums={out.sum(axis=1).round(3)})')

