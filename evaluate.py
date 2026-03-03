"""
evaluate.py
===========
Post-training evaluation covering:

  Phase 5 — Ablation study (model comparison)
  Phase 6 — Cross-dataset validation on urldata.csv
  Phase 7 — Bias analysis

Loads the *best* saved weights for each model variant and runs:
  • Kaggle holdout accuracy  (10% stratified holdout from malicious_phish.csv)
  • External dataset accuracy (urldata.csv — zero-shot, no retraining)
  • Inference time measurement (single-sample, CPU)
  • Per-class recall, TLD performance, URL length bucket analysis
  • ROC-AUC (one-vs-rest macro avg)

Outputs
-------
  cross_dataset_report.json  — external evaluation metrics
  (reads)  ablation_report.json  — already produced by train_kfold.py

Usage
-----
    python evaluate.py [--external urldata.csv]
                       [--infer_samples 1000]
                       [--holdout_frac 0.10]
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

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, f1_score,
)

import tensorflow as tf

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

SEED = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(BASE_DIR, 'weights')
ABLATION_PATH = os.path.join(BASE_DIR, 'ablation_report.json')
CROSS_REPORT_PATH = os.path.join(BASE_DIR, 'cross_dataset_report.json')


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

MODEL_BUILDERS = {
    'charcnn': (build_charcnn, compile_cnn),
    'structural': (build_structural_mlp, compile_mlp),
    'hybrid': (build_hybrid, compile_hybrid),
}


def load_model(model_name: str) -> tf.keras.Model:
    builder, compiler = MODEL_BUILDERS[model_name]
    m = builder()
    m = compiler(m)
    weights_path = os.path.join(WEIGHTS_DIR, f'{model_name}_best_overall.weights.h5')
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f'Weights not found: {weights_path}\n'
            f'Run train_kfold.py first.'
        )
    m.load_weights(weights_path)
    return m


def load_scaler(model_name: str) -> StructuralScaler:
    path = os.path.join(WEIGHTS_DIR, f'{model_name}_best_scaler.pkl')
    if os.path.exists(path):
        return StructuralScaler.load(path)
    # Fallback: identity scaler (unfitted — warns)
    print(f'  [warn] No scaler found for {model_name}; using unscaled structural features.')
    s = StructuralScaler()
    # Fit on all-zeros as a fallback to avoid crash (structural MLP is less
    # sensitive to scale when features are already [0,1] normalized in extractor)
    s.fit(np.zeros((10, N_STRUCTURAL_FEATURES)))
    return s


# ---------------------------------------------------------------------------
# Feature preparation
# ---------------------------------------------------------------------------

def prepare_features(urls_canon, scaler: StructuralScaler):
    X_seq = encode_url_batch(urls_canon)
    X_struct_raw = extract_structural_batch(urls_canon)
    X_struct = scaler.transform(X_struct_raw)
    return X_seq, X_struct


def get_model_inputs(model_name: str, X_seq, X_struct):
    if model_name == 'charcnn':
        return X_seq
    elif model_name == 'structural':
        return X_struct
    elif model_name == 'hybrid':
        return [X_seq, X_struct]


# ---------------------------------------------------------------------------
# Inference timing
# ---------------------------------------------------------------------------

def measure_inference_time(model, model_name: str, scaler: StructuralScaler,
                            n_samples: int = 1000) -> float:
    """Return mean single-sample inference time in milliseconds."""
    # Generate realistic-ish dummy sequences
    rng = np.random.default_rng(SEED)
    dummy_seqs = rng.integers(0, 97, size=(n_samples, MAX_SEQ_LEN), dtype=np.int32)
    dummy_struct = scaler.transform(
        rng.random((n_samples, N_STRUCTURAL_FEATURES)).astype(np.float32)
    )
    inputs = get_model_inputs(model_name, dummy_seqs, dummy_struct)

    # Warm up
    _ = model.predict(inputs[:2], verbose=0)

    # Time n_samples predictions one at a time
    if model_name == 'charcnn':
        single_inputs = [dummy_seqs[i:i+1] for i in range(n_samples)]
    elif model_name == 'structural':
        single_inputs = [dummy_struct[i:i+1] for i in range(n_samples)]
    else:
        single_inputs = [[dummy_seqs[i:i+1], dummy_struct[i:i+1]]
                         for i in range(n_samples)]

    t0 = time.perf_counter()
    for inp in single_inputs:
        _ = model.predict(inp, verbose=0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_samples
    return elapsed_ms


# ---------------------------------------------------------------------------
# External / holdout evaluation
# ---------------------------------------------------------------------------

def evaluate_on_dataset(
    model,
    model_name: str,
    urls_canon,
    y_true: np.ndarray,
    scaler: StructuralScaler,
    dataset_label: str = 'holdout',
) -> dict:
    X_seq, X_struct = prepare_features(urls_canon, scaler)
    inputs = get_model_inputs(model_name, X_seq, X_struct)
    y_proba = model.predict(inputs, batch_size=512, verbose=0)
    y_pred = np.argmax(y_proba, axis=1)

    # Restrict to labels actually present
    present_labels = np.unique(y_true).tolist()
    present_names = [IDX_TO_LABEL.get(l, str(l)) for l in present_labels]

    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    cm = confusion_matrix(y_true, y_pred).tolist()

    # ROC-AUC one-vs-rest (only for labels present)
    roc_auc = None
    try:
        if len(present_labels) > 1:
            roc_auc = float(roc_auc_score(
                y_true, y_proba[:, :len(present_labels)],
                multi_class='ovr', average='macro',
            ))
    except Exception:
        pass

    report = classification_report(
        y_true, y_pred,
        target_names=[IDX_TO_LABEL[i] for i in range(4)],
        zero_division=0,
    )
    print(f'\n  [{dataset_label}] {model_name.upper()}')
    print(f'    Accuracy : {acc:.4f}')
    print(f'    F1 Macro : {f1:.4f}')
    if roc_auc is not None:
        print(f'    ROC-AUC  : {roc_auc:.4f}')
    print(report)

    return {
        'dataset': dataset_label,
        'model': model_name,
        'accuracy': acc,
        'f1_macro': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'classification_report': report,
    }


# ---------------------------------------------------------------------------
# Phase 7 — Bias analysis helpers
# ---------------------------------------------------------------------------

def _tld_from_url(url: str) -> str:
    try:
        host = url.split('/')[0].split('?')[0].split(':')[0]
        parts = host.split('.')
        return parts[-1] if parts else 'unknown'
    except Exception:
        return 'unknown'


def _length_bucket(url: str) -> str:
    n = len(url)
    if n <= 30:
        return '≤30'
    elif n <= 60:
        return '31-60'
    elif n <= 100:
        return '61-100'
    elif n <= 150:
        return '101-150'
    else:
        return '>150'


def bias_analysis(
    model,
    model_name: str,
    urls_canon: list,
    y_true: np.ndarray,
    scaler: StructuralScaler,
) -> dict:
    X_seq, X_struct = prepare_features(urls_canon, scaler)
    inputs = get_model_inputs(model_name, X_seq, X_struct)
    y_proba = model.predict(inputs, batch_size=512, verbose=0)
    y_pred = np.argmax(y_proba, axis=1)

    urls_arr = np.array(urls_canon)

    # --- Per-class recall ---
    from sklearn.metrics import recall_score
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0).tolist()
    per_class_recall = {IDX_TO_LABEL[i]: round(v, 4) for i, v in enumerate(recall_per_class)}

    # --- Performance by TLD ---
    tlds = np.array([_tld_from_url(u) for u in urls_canon])
    tld_counts = pd.Series(tlds).value_counts()
    # Top 15 TLDs by frequency
    top_tlds = tld_counts.head(15).index.tolist()
    tld_acc = {}
    for tld in top_tlds:
        mask = tlds == tld
        if mask.sum() < 10:
            continue
        tld_acc[tld] = {
            'count': int(mask.sum()),
            'accuracy': float(accuracy_score(y_true[mask], y_pred[mask])),
        }

    # --- Performance by URL length bucket ---
    buckets = np.array([_length_bucket(u) for u in urls_canon])
    bucket_names = ['≤30', '31-60', '61-100', '101-150', '>150']
    length_acc = {}
    for bkt in bucket_names:
        mask = buckets == bkt
        if mask.sum() < 10:
            continue
        length_acc[bkt] = {
            'count': int(mask.sum()),
            'accuracy': float(accuracy_score(y_true[mask], y_pred[mask])),
        }

    # --- False positive analysis (benign predicted as malicious) ---
    benign_idx = LABEL_MAP['benign']
    is_benign = y_true == benign_idx
    fp_mask = is_benign & (y_pred != benign_idx)
    fp_rate = float(fp_mask.sum() / is_benign.sum()) if is_benign.sum() > 0 else 0.0
    fp_breakdown = {}
    for cls_name, cls_idx in LABEL_MAP.items():
        if cls_name == 'benign':
            continue
        m = is_benign & (y_pred == cls_idx)
        fp_breakdown[f'benign_as_{cls_name}'] = int(m.sum())

    # --- False negative analysis (malicious predicted as benign) ---
    is_malicious = y_true != benign_idx
    fn_mask = is_malicious & (y_pred == benign_idx)
    fn_rate = float(fn_mask.sum() / is_malicious.sum()) if is_malicious.sum() > 0 else 0.0
    fn_breakdown = {}
    for cls_name, cls_idx in LABEL_MAP.items():
        if cls_name == 'benign':
            continue
        m = (y_true == cls_idx) & (y_pred == benign_idx)
        fn_breakdown[f'{cls_name}_as_benign'] = int(m.sum())

    bias_report = {
        'model': model_name,
        'per_class_recall': per_class_recall,
        'tld_accuracy': tld_acc,
        'length_bucket_accuracy': length_acc,
        'false_positive_rate': round(fp_rate, 4),
        'false_positive_breakdown': fp_breakdown,
        'false_negative_rate': round(fn_rate, 4),
        'false_negative_breakdown': fn_breakdown,
    }

    print(f'\n  [bias] {model_name.upper()} — Per-class recall:')
    for cls, rec in per_class_recall.items():
        print(f'    {cls:<15}: {rec:.4f}')
    print(f'  False positive rate (benign→malicious): {fp_rate:.4f}')
    print(f'  False negative rate (malicious→benign): {fn_rate:.4f}')

    return bias_report


# ---------------------------------------------------------------------------
# External dataset loader
# ---------------------------------------------------------------------------

EXTERNAL_LABEL_COL_CANDIDATES = ['type', 'label', 'category', 'class']
EXTERNAL_URL_COL_CANDIDATES = ['url', 'URL', 'domain', 'Domain', 'address']

def load_external_csv(path: str):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    url_col = next((c for c in EXTERNAL_URL_COL_CANDIDATES if c in df.columns), None)
    label_col = next((c for c in EXTERNAL_LABEL_COL_CANDIDATES if c in df.columns), None)

    if url_col is None or label_col is None:
        print(f'  [warn] External CSV columns: {df.columns.tolist()}')
        print(f'  [warn] Could not find url/label columns. Skipping external eval.')
        return None, None

    df = df[[url_col, label_col]].dropna()
    # Normalize labels to match our 4-class scheme
    label_aliases = {
        # benign
        'benign': 'benign', 'legitimate': 'benign', 'safe': 'benign',
        'good': 'benign', '0': 'benign',
        # phishing
        'phishing': 'phishing', 'phish': 'phishing', '1': 'phishing',
        # malware
        'malware': 'malware', 'malicious': 'malware', 'spam': 'malware', '2': 'malware',
        # defacement
        'defacement': 'defacement', 'defaced': 'defacement', '3': 'defacement',
    }
    df[label_col] = df[label_col].str.strip().str.lower().map(label_aliases)
    df = df[df[label_col].isin(LABEL_MAP.keys())].reset_index(drop=True)

    if len(df) == 0:
        print('  [warn] No samples with recognized labels in external dataset.')
        return None, None

    print(f'  [external] {len(df):,} samples loaded, distribution:')
    print(df[label_col].value_counts().to_string())

    urls = canonicalize_series(df[url_col].tolist())
    y = encode_labels(df[label_col].tolist())
    return urls, y


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Malicious URL — Evaluation')
    p.add_argument('--external', default=None,
                   help='Path to external CSV (e.g. urldata.csv)')
    p.add_argument('--infer_samples', type=int, default=500,
                   help='Number of samples for inference timing')
    p.add_argument('--holdout_frac', type=float, default=0.10,
                   help='Fraction of training data for holdout evaluation')
    p.add_argument('--data', default=os.path.join(BASE_DIR, 'malicious_phish.csv'))
    return p.parse_args()


def main():
    args = parse_args()

    # -------------------- Load ablation report -------------------- #
    if not os.path.exists(ABLATION_PATH):
        print(f'ERROR: {ABLATION_PATH} not found. Run train_kfold.py first.')
        sys.exit(1)

    with open(ABLATION_PATH) as f:
        ablation = json.load(f)
    trained_models = list(ablation.keys())
    print(f'[eval] Models with saved weights: {trained_models}')

    # -------------------- Kaggle holdout -------------------- #
    print(f'\n[eval] Loading {args.data} for holdout evaluation ...')
    df = pd.read_csv(args.data)
    df = df[df['type'].isin(LABEL_MAP.keys())].dropna(subset=['url', 'type'])
    df = df.reset_index(drop=True)

    _, holdout_df = train_test_split(
        df, test_size=args.holdout_frac, stratify=df['type'], random_state=SEED,
    )
    holdout_urls = canonicalize_series(holdout_df['url'].tolist())
    holdout_y = encode_labels(holdout_df['type'].tolist())
    print(f'[eval] Holdout: {len(holdout_y):,} samples')

    # -------------------- External dataset -------------------- #
    ext_urls, ext_y = None, None
    if args.external and os.path.exists(args.external):
        print(f'\n[eval] Loading external dataset: {args.external}')
        ext_urls, ext_y = load_external_csv(args.external)
    elif args.external:
        print(f'[warn] External file not found: {args.external}')

    # -------------------- Per-model evaluation -------------------- #
    cross_report = {}

    ablation_summary = {}
    for mname in trained_models:
        agg = ablation[mname]['aggregate']
        ablation_summary[mname] = {
            'cv_accuracy_mean': agg['accuracy_mean'],
            'cv_accuracy_std': agg['accuracy_std'],
            'cv_f1_mean': agg['f1_macro_mean'],
            'cv_f1_std': agg['f1_macro_std'],
        }

    for mname in trained_models:
        print(f'\n{"="*60}')
        print(f'  Evaluating: {mname.upper()}')
        print(f'{"="*60}')

        try:
            model = load_model(mname)
        except FileNotFoundError as e:
            print(f'  [skip] {e}')
            continue

        scaler = load_scaler(mname)

        # ---- Holdout ----
        holdout_result = evaluate_on_dataset(
            model, mname, holdout_urls, holdout_y, scaler,
            dataset_label='kaggle_holdout',
        )

        # ---- External ----
        ext_result = None
        if ext_urls is not None:
            ext_result = evaluate_on_dataset(
                model, mname, ext_urls, ext_y, scaler,
                dataset_label='external',
            )

        # ---- Inference time ----
        print(f'  [time] Measuring inference time ({args.infer_samples} samples) ...')
        inf_ms = measure_inference_time(model, mname, scaler, args.infer_samples)
        print(f'  [time] Mean single-sample inference: {inf_ms:.2f} ms')
        assert inf_ms < 60.0, (
            f'Inference time {inf_ms:.1f} ms exceeds 60ms budget!'
        )

        # ---- Bias analysis (on holdout) ----
        b_report = bias_analysis(model, mname, holdout_urls, holdout_y, scaler)

        cross_report[mname] = {
            'cv_summary': ablation_summary.get(mname, {}),
            'holdout': holdout_result,
            'external': ext_result,
            'inference_ms': round(inf_ms, 3),
            'bias_analysis': b_report,
        }

        del model
        tf.keras.backend.clear_session()

    # -------------------- Save cross-dataset report -------------------- #
    with open(CROSS_REPORT_PATH, 'w') as f:
        json.dump(cross_report, f, indent=2)
    print(f'\n[report] Cross-dataset report saved → {CROSS_REPORT_PATH}')

    # -------------------- Final comparison table -------------------- #
    print('\n' + '-' * 60)
    print('MODEL COMPARISON')
    print('-' * 60)

    for mname in trained_models:
        cv = ablation_summary.get(mname, {})
        cv_acc = cv.get('cv_accuracy_mean', 0) * 100
        cv_std = cv.get('cv_accuracy_std', 0) * 100

        ho = cross_report.get(mname, {}).get('holdout', {})
        ho_acc = ho.get('accuracy', 0) * 100

        ext = cross_report.get(mname, {}).get('external')
        ext_acc = ext['accuracy'] * 100 if ext else float('nan')

        inf = cross_report.get(mname, {}).get('inference_ms', float('nan'))

        print(f'  {mname:<12}  CV: {cv_acc:.2f}% ± {cv_std:.2f}%  '
              f'Holdout: {ho_acc:.2f}%  '
              f'External: {ext_acc:.2f}%  '
              f'Infer: {inf:.2f}ms')

    # Best model by CV accuracy
    if cross_report:
        best = max(
            trained_models,
            key=lambda m: ablation_summary.get(m, {}).get('cv_accuracy_mean', 0),
        )
        print(f'\nBest Model (CV): {best.upper()}')

    print('-' * 60)


if __name__ == '__main__':
    main()
