"""
model_structural.py
===================
Model B — Structural MLP.

Architecture
------------
Input: 11-dimensional structural feature vector (StandardScaler-normalized)

Dense(128, relu) + BatchNorm + Dropout(0.3)
Dense(64,  relu) + BatchNorm + Dropout(0.3)
Dense(4,   softmax)

Rationale
---------
• Uses ONLY hand-crafted syntactic features — no character-level information.
• Extremely fast at inference (≪ 1ms per sample) — dominates inference budget.
• Establishes a robust baseline that generalizes well because structural
  properties (entropy, path depth, TLD category) are largely invariant to
  cosmetic URL obfuscation techniques that fool token-matching.
• L2 not needed here: the feature space is small (11-D) and dense layers
  will not memorize raw domain strings.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model

from feature_extraction import N_STRUCTURAL_FEATURES


def build_structural_mlp(
    n_features: int = N_STRUCTURAL_FEATURES,
    n_classes: int = 4,
    dropout: float = 0.3,
) -> Model:
    """
    Build and return the Structural MLP model (not yet compiled).

    Parameters
    ----------
    n_features : dimensionality of the structural feature vector
    n_classes  : number of output classes
    dropout    : dropout rate after each hidden layer

    Returns
    -------
    tf.keras.Model
    """
    feat_input = layers.Input(shape=(n_features,), name='structural_features')

    x = layers.Dense(128, name='dense1_128')(feat_input)
    x = layers.BatchNormalization(name='bn1')(x)
    x = layers.Activation('relu', name='act1')(x)
    x = layers.Dropout(dropout, name='drop1')(x)

    x = layers.Dense(64, name='dense2_64')(x)
    x = layers.BatchNormalization(name='bn2')(x)
    x = layers.Activation('relu', name='act2')(x)
    x = layers.Dropout(dropout, name='drop2')(x)

    output = layers.Dense(n_classes, activation='softmax', dtype='float32', name='output')(x)

    model = Model(inputs=feat_input, outputs=output, name='StructuralMLP')
    return model


def compile_model(model: Model, learning_rate: float = 1e-3) -> Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import numpy as np
    m = build_structural_mlp()
    m = compile_model(m)
    m.summary()
    total = m.count_params()
    print(f'\nTotal parameters: {total:,}')
    assert total < 1_200_000, f'Parameter budget exceeded: {total:,}'
    dummy = np.zeros((4, N_STRUCTURAL_FEATURES), dtype=np.float32)
    out = m.predict(dummy, verbose=0)
    print(f'Output shape: {out.shape}  (sum={out.sum(axis=1).round(3)})')
