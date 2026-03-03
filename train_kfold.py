"""
train_kfold.py
==============
Stratified 5-Fold Cross-Validation training for all three model variants.

Pipeline
--------
1. Load malicious_phish.csv
2. Canonicalize ALL URLs before any split  ← bias control
3. Extract character sequences + structural features for all samples
4. Encode labels
5. Compute class weights
6. For each model variant × each fold:
     a. Fit StructuralScaler on TRAIN fold only
     b. Build + compile fresh model
     c. Train with EarlyStopping + ReduceLROnPlateau
     d. Record Accuracy / Precision / Recall / F1 / Confusion Matrix
7. Save best model weights per variant
8. Save ablation_report.json with per-fold and aggregate metrics
9. Save training_curves.png

Usage
-----
    python train_kfold.py [--models all|charcnn|structural|hybrid]
                          [--folds 5]
                          [--epochs 40]
                          [--batch 128]
                          [--data malicious_phish.csv]
"""

import argparse
import json
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix,
)
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint,
)


# ---------------------------------------------------------------------------
# Focal Loss — reduces relative loss for well-classified examples,
# letting training focus on hard / minority-class samples.
# gamma=2.0 is the standard value from Lin et al. (2017).
# Works with sparse (integer) labels — no one-hot conversion needed.
# ---------------------------------------------------------------------------
class SparseFocalLoss(tf.keras.losses.Loss):
    """Sparse-label focal loss with label smoothing.

    FL(p_t) = -(1 - p_t)^gamma * log(p_t)

    Label smoothing (epsilon=0.05) redistributes probability mass off hard
    targets: a label=1 becomes 1-eps+eps/C and label=0 becomes eps/C.
    This penalises overconfident predictions and provides calibration
    especially helpful for the ambiguous benign/phishing boundary.
    """

    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.05, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def call(self, y_true, y_pred):
        y_true   = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        n_classes = tf.shape(y_pred)[1]
        y_onehot  = tf.one_hot(y_true, n_classes)                   # (batch, C)
        eps       = self.label_smoothing
        y_smooth  = y_onehot * (1.0 - eps) + eps / tf.cast(n_classes, tf.float32)
        p_t       = tf.reduce_sum(y_pred * y_onehot, axis=-1)        # focal weight uses hard label
        p_t       = tf.clip_by_value(p_t, 1e-7, 1.0)
        focal_w   = tf.pow(1.0 - p_t, self.gamma)
        ce        = -tf.reduce_sum(y_smooth * tf.math.log(tf.clip_by_value(y_pred, 1e-7, 1.0)), axis=-1)
        return tf.reduce_mean(focal_w * ce)

    def get_config(self):
        return {'gamma': self.gamma, 'label_smoothing': self.label_smoothing,
                **super().get_config()}


# ---------------------------------------------------------------------------
# Cosine warmup LR schedule (replaces ReduceLROnPlateau)
# ---------------------------------------------------------------------------
import math as _math

def cosine_warmup_schedule(base_lr: float, warmup_epochs: int = 3, total_epochs: int = 40):
    """Return a tf.keras LambdaCallback that applies warmup then cosine decay.

    Epoch 0..warmup-1 : linearly ramp lr from base_lr/10 to base_lr
    Epoch warmup..end : cosine anneal from base_lr down to base_lr * 0.01
    """
    def schedule(epoch, _lr):
        if epoch < warmup_epochs:
            return base_lr * (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        cosine   = 0.5 * (1.0 + _math.cos(_math.pi * progress))
        return base_lr * (0.01 + 0.99 * cosine)   # floor at 1% of base_lr
    return tf.keras.callbacks.LearningRateScheduler(schedule, verbose=0)

# Local modules
from canonicalizer import canonicalize_series
from feature_extraction import (
    encode_url_batch,
    extract_structural_batch,
    StructuralScaler,
    encode_labels,
    LABEL_MAP,
    IDX_TO_LABEL,
    MAX_SEQ_LEN,
    N_STRUCTURAL_FEATURES,
)
from model_charcnn import build_charcnn, compile_model as compile_cnn
from model_structural import build_structural_mlp, compile_model as compile_mlp
from model_hybrid import build_hybrid, compile_model as compile_hybrid

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---------------------------------------------------------------------------
# GPU setup — enable memory growth + mixed precision (FP16) when GPU present.
# Mixed precision (fp16 compute / fp32 weights) gives ~2× throughput on
# Ampere/Turing GPUs with no accuracy cost since weights stay fp32.
# ---------------------------------------------------------------------------
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    print(f'[gpu] {len(gpus)} GPU(s) detected — mixed_float16 enabled.')
else:
    print('[gpu] No GPU detected — training on CPU.')

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_PATH = os.path.join(BASE_DIR, 'ablation_report.json')
CURVES_PATH = os.path.join(BASE_DIR, 'training_curves.png')
WEIGHTS_DIR = os.path.join(BASE_DIR, 'weights')
os.makedirs(WEIGHTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_class_weights(y: np.ndarray) -> dict:
    classes = np.unique(y)
    weights = compute_class_weight('balanced', classes=classes, y=y)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(range(len(LABEL_MAP)))
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision_macro': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        'recall_macro': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
        'f1_macro': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'precision_per_class': precision_score(y_true, y_pred, average=None, zero_division=0).tolist(),
        'recall_per_class': recall_score(y_true, y_pred, average=None, zero_division=0).tolist(),
        'f1_per_class': f1_score(y_true, y_pred, average=None, zero_division=0).tolist(),
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def aggregate_fold_metrics(fold_metrics: list) -> dict:
    keys = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
    agg = {}
    for k in keys:
        vals = [m[k] for m in fold_metrics]
        agg[k + '_mean'] = float(np.mean(vals))
        agg[k + '_std'] = float(np.std(vals))
    return agg


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(csv_path: str):
    print(f'[data] Loading {csv_path} ...')
    df = pd.read_csv(csv_path)
    # Keep only rows whose type is known
    df = df[df['type'].isin(LABEL_MAP.keys())].copy()
    df = df.dropna(subset=['url', 'type']).reset_index(drop=True)
    print(f'[data] {len(df):,} samples, class distribution:')
    print(df['type'].value_counts().to_string())
    return df


def preprocess(df: pd.DataFrame):
    """Canonicalize ALL URLs before any split — deterministic."""
    print('[data] Canonicalizing URLs ...')
    urls_canon = canonicalize_series(df['url'].tolist())
    labels = encode_labels(df['type'].tolist())
    print('[data] Encoding character sequences ...')
    X_seq = encode_url_batch(urls_canon)          # (N, 200)
    print('[data] Extracting structural features ...')
    X_struct_raw = extract_structural_batch(urls_canon)  # (N, 11)
    return urls_canon, X_seq, X_struct_raw, labels


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def make_model(model_name: str, lr: float = 1e-3, use_focal: bool = True, total_epochs: int = 40):
    loss = SparseFocalLoss(gamma=2.0, label_smoothing=0.05) if use_focal else tf.keras.losses.SparseCategoricalCrossentropy()
    if model_name == 'charcnn':
        m = build_charcnn()
        m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss=loss, metrics=['accuracy'])
        return m
    elif model_name == 'structural':
        m = build_structural_mlp()
        m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss=loss, metrics=['accuracy'])
        return m
    elif model_name == 'hybrid':
        m = build_hybrid()
        m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss=loss, metrics=['accuracy'])
        return m
    else:
        raise ValueError(f'Unknown model: {model_name}')


def get_inputs(model_name: str, X_seq, X_struct):
    if model_name == 'charcnn':
        return X_seq
    elif model_name == 'structural':
        return X_struct
    elif model_name == 'hybrid':
        return [X_seq, X_struct]


# ---------------------------------------------------------------------------
# Training callback helpers
# ---------------------------------------------------------------------------

def get_callbacks(model_name: str, fold: int, lr: float = 1e-3, total_epochs: int = 40):
    ckpt_path = os.path.join(WEIGHTS_DIR, f'{model_name}_fold{fold}_best.weights.h5')
    return [
        EarlyStopping(
            monitor='val_loss', patience=7,
            restore_best_weights=True, verbose=0,
        ),
        cosine_warmup_schedule(base_lr=lr, warmup_epochs=3, total_epochs=total_epochs),
        ModelCheckpoint(
            filepath=ckpt_path,
            save_best_only=True,
            save_weights_only=True,
            monitor='val_loss',
            verbose=0,
        ),
    ]


# ---------------------------------------------------------------------------
# K-Fold training loop
# ---------------------------------------------------------------------------

def train_model_kfold(
    model_name: str,
    X_seq: np.ndarray,
    X_struct_raw: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    epochs: int = 40,
    batch_size: int = 128,
    use_focal: bool = True,
):
    print(f'\n{"="*60}')
    print(f'  Training: {model_name.upper()}  ({n_folds}-fold CV)')
    print(f'{"="*60}')

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    fold_metrics = []
    histories = []
    best_val_acc = 0.0
    best_fold = 0

    class_weights = get_class_weights(y)
    print(f'  Class weights: {class_weights}')

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_seq, y)):
        fold_num = fold_idx + 1
        print(f'\n--- Fold {fold_num}/{n_folds} ---')
        t0 = time.time()

        # -------- split --------
        y_train, y_val = y[train_idx], y[val_idx]

        # -------- scaler fit on TRAIN ONLY (no leakage) --------
        scaler = StructuralScaler()
        X_struct_train = scaler.fit_transform(X_struct_raw[train_idx])
        X_struct_val = scaler.transform(X_struct_raw[val_idx])

        # Save scaler for this fold
        scaler.save(os.path.join(WEIGHTS_DIR, f'{model_name}_fold{fold_num}_scaler.pkl'))

        # -------- prepare inputs --------
        X_seq_train, X_seq_val = X_seq[train_idx], X_seq[val_idx]

        X_train = get_inputs(model_name, X_seq_train, X_struct_train)
        X_val = get_inputs(model_name, X_seq_val, X_struct_val)

        # -------- build fresh model --------
        model = make_model(model_name, use_focal=use_focal, total_epochs=epochs)
        if fold_num == 1:
            model.summary(print_fn=lambda s: print('  ' + s))
            print(f'  Params: {model.count_params():,}')

        # -------- train --------
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weights,
            callbacks=get_callbacks(model_name, fold_num, total_epochs=epochs),
            verbose=1,
        )
        histories.append(history.history)

        # -------- evaluate --------
        y_pred_proba = model.predict(X_val, batch_size=512, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        metrics = evaluate_predictions(y_val, y_pred)
        metrics['fold'] = fold_num
        metrics['epochs_trained'] = len(history.history['loss'])
        metrics['elapsed_sec'] = round(time.time() - t0, 1)
        fold_metrics.append(metrics)

        print(f'  Fold {fold_num}: acc={metrics["accuracy"]:.4f}  '
              f'F1={metrics["f1_macro"]:.4f}  '
              f'epochs={metrics["epochs_trained"]}  '
              f't={metrics["elapsed_sec"]}s')

        # Save best model weights globally
        if metrics['accuracy'] > best_val_acc:
            best_val_acc = metrics['accuracy']
            best_fold = fold_num
            model.save_weights(
                os.path.join(WEIGHTS_DIR, f'{model_name}_best_overall.weights.h5')
            )
            # Also save scaler
            scaler.save(os.path.join(WEIGHTS_DIR, f'{model_name}_best_scaler.pkl'))

        del model
        tf.keras.backend.clear_session()

    agg = aggregate_fold_metrics(fold_metrics)
    print(f'\n  {model_name.upper()} CV Summary:')
    print(f'    Accuracy : {agg["accuracy_mean"]:.4f} ± {agg["accuracy_std"]:.4f}')
    print(f'    F1 Macro : {agg["f1_macro_mean"]:.4f} ± {agg["f1_macro_std"]:.4f}')
    print(f'    Best fold: {best_fold}')

    return fold_metrics, agg, histories


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(all_histories: dict, save_path: str):
    """Plot loss and accuracy curves for all models."""
    model_names = list(all_histories.keys())
    n_models = len(model_names)
    fig, axes = plt.subplots(n_models, 2, figsize=(14, 4 * n_models))
    if n_models == 1:
        axes = axes[np.newaxis, :]

    for row, mname in enumerate(model_names):
        histories = all_histories[mname]  # list of fold histories

        ax_loss = axes[row, 0]
        ax_acc = axes[row, 1]

        for fold_idx, hist in enumerate(histories):
            fold_label = f'Fold {fold_idx + 1}'
            epochs = range(1, len(hist['loss']) + 1)
            ax_loss.plot(epochs, hist['val_loss'], alpha=0.7, label=fold_label)
            ax_acc.plot(epochs, hist['val_accuracy'], alpha=0.7, label=fold_label)

        ax_loss.set_title(f'{mname.upper()} — Validation Loss')
        ax_loss.set_xlabel('Epoch')
        ax_loss.set_ylabel('Loss')
        ax_loss.legend(fontsize=7)
        ax_loss.grid(True, alpha=0.3)

        ax_acc.set_title(f'{mname.upper()} — Validation Accuracy')
        ax_acc.set_xlabel('Epoch')
        ax_acc.set_ylabel('Accuracy')
        ax_acc.legend(fontsize=7)
        ax_acc.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'[plot] Training curves saved → {save_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Malicious URL — K-Fold Training')
    p.add_argument('--models', default='all',
                   help='charcnn | structural | hybrid | all')
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--data', default=os.path.join(BASE_DIR, 'malicious_phish.csv'))
    p.add_argument('--no_focal', action='store_true',
                   help='Disable focal loss (use standard crossentropy)')
    return p.parse_args()


def main():
    args = parse_args()

    model_names = (
        ['charcnn', 'structural', 'hybrid']
        if args.models == 'all'
        else args.models.split(',')
    )

    # -------------------- Data -------------------- #
    df = load_data(args.data)
    urls_canon, X_seq, X_struct_raw, y = preprocess(df)

    report = {}
    all_histories = {}

    # -------------------- Training -------------------- #
    for mname in model_names:
        fold_metrics, agg, histories = train_model_kfold(
            mname, X_seq, X_struct_raw, y,
            n_folds=args.folds,
            epochs=args.epochs,
            batch_size=args.batch,
            use_focal=not args.no_focal,
        )
        report[mname] = {
            'fold_metrics': fold_metrics,
            'aggregate': agg,
        }
        all_histories[mname] = histories

    # -------------------- Save report -------------------- #
    with open(REPORT_PATH, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'\n[report] Ablation report saved → {REPORT_PATH}')

    # -------------------- Plots -------------------- #
    plot_training_curves(all_histories, CURVES_PATH)

    # -------------------- Final summary -------------------- #
    print('\n' + '=' * 60)
    print('  TRAINING COMPLETE — CV SUMMARY')
    print('=' * 60)
    for mname in model_names:
        agg = report[mname]['aggregate']
        print(f'  {mname:<15}  '
              f'Acc={agg["accuracy_mean"]*100:.2f}% ± {agg["accuracy_std"]*100:.2f}%  '
              f'F1={agg["f1_macro_mean"]*100:.2f}% ± {agg["f1_macro_std"]*100:.2f}%')
    print('=' * 60)


if __name__ == '__main__':
    main()
