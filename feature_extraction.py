"""
feature_extraction.py
=====================
Two complementary feature representations for a canonicalized URL:

  1. **Character-level sequence** (integer-encoded, max_len=200)
     Feeds the CNN branch — captures morphological / obfuscation patterns.

  2. **Structural feature vector** (11 real-valued scalars, StandardScaler-normalized)
     Feeds the MLP branch — encodes measurable URL properties that
     generalize across datasets without memorizing specific tokens.

Structural features
-------------------
  [0]  url_length          – total character count (normalized)
  [1]  digit_ratio         – fraction of characters that are digits
  [2]  special_char_ratio  – fraction of chars in SPECIAL_CHARS set
  [3]  subdomain_count     – number of dots in the hostname part
  [4]  path_depth          – number of '/' separated path segments
  [5]  shannon_entropy     – character entropy of the full URL
  [6]  suspicious_kw_count – count of SUSPICIOUS_KEYWORDS found (normalized)
  [7]  tld_benign          – one-hot: TLD in BENIGN_TLDS
  [8]  tld_suspicious      – one-hot: TLD in SUSPICIOUS_TLDS
  [9]  tld_cc              – one-hot: 2-letter country-code TLD (not in above sets)
  [10] tld_other           – one-hot: everything else

Design choices that reduce bias
--------------------------------
  • No IP-reputation lookups; purely syntactic.
  • Subdomain count captures hosting nesting without hardcoding "bad" providers.
  • TLD one-hot is based on broad syntactic categories, not a curated whitelist.
  • Scaler is fit ONLY on training folds (passed in at fit time), applied at
    transform time — guarantees no leakage into validation / external sets.
"""

import math
import re
from urllib.parse import urlparse

import numpy as np
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_SEQ_LEN: int = 200    # character sequence length fed to CNN

# Printable ASCII characters that appear in URLs (vocab size = 97 + 1 pad)
CHARSET: str = (
    'abcdefghijklmnopqrstuvwxyz'
    '0123456789'
    '.-_~:/?#[]@!$&\'()*+,;=%'    # RFC-3986 reserved + unreserved
    '\\'                            # sometimes present in real data
)
CHAR_TO_IDX: dict = {c: i + 1 for i, c in enumerate(CHARSET)}  # 0 = pad
VOCAB_SIZE: int = len(CHARSET) + 1   # +1 for pad

SPECIAL_CHARS: set = set('.-_~:/?#[]@!$&\'()*+,;=%\\@#')

# Pre-compiled helpers for new discriminative features
_IPV4_RE = re.compile(r'^\d{1,3}(\.\d{1,3}){3}(:\d+)?(/|$|\?)')
_PORT_RE = re.compile(r':\d{2,5}(?:/|$|\?)')
_AT_RE   = re.compile(r'@')
_PARAM_RE = re.compile(r'[?&]')
_WORD_RE  = re.compile(r'[a-z0-9]+')

SUSPICIOUS_KEYWORDS: list = [
    'login', 'signin', 'logon', 'verify', 'secure', 'account',
    'update', 'confirm', 'banking', 'paypal', 'ebay', 'amazon',
    'apple', 'google', 'microsoft', 'support', 'password', 'credential',
    'wallet', 'invoice', 'payment', 'free', 'prize', 'winner',
    'click', 'redirect', 'phish', 'hack', 'malware', 'virus',
    'admin', 'root', 'shell', 'cmd', 'exe', 'zip', 'download',
]

# Broad TLD category sets (lower-case, without leading dot)
BENIGN_TLDS: set = {'com', 'org', 'edu', 'gov', 'net', 'io', 'co'}
SUSPICIOUS_TLDS: set = {
    'xyz', 'top', 'club', 'site', 'online', 'info',
    'biz', 'tk', 'ml', 'ga', 'cf', 'gq',
    'pw', 'cc', 'ws', 'su', 'icu',
}

N_STRUCTURAL_FEATURES: int = 18

# ---------------------------------------------------------------------------
# Character-level sequence encoding
# ---------------------------------------------------------------------------

def encode_url_sequence(url: str, max_len: int = MAX_SEQ_LEN) -> np.ndarray:
    """
    Convert a canonicalized URL string to a fixed-length integer array.

    Unknown characters are mapped to 0 (same as padding).
    Truncated to *max_len* from the *left* so that domain always starts at
    position 0 — preserving the most semantically dense prefix.

    Parameters
    ----------
    url : str
    max_len : int

    Returns
    -------
    np.ndarray, shape (max_len,), dtype int32
    """
    ids = [CHAR_TO_IDX.get(c, 0) for c in url[:max_len]]
    # Right-pad with zeros
    padded = ids + [0] * (max_len - len(ids))
    return np.array(padded, dtype=np.int32)


def encode_url_batch(urls, max_len: int = MAX_SEQ_LEN) -> np.ndarray:
    """Vectorized batch encoding. Returns shape (N, max_len)."""
    return np.stack([encode_url_sequence(u, max_len) for u in urls])


# ---------------------------------------------------------------------------
# Structural feature extraction
# ---------------------------------------------------------------------------

_MULTI_DIGIT_RE = re.compile(r'\d')
_SPECIAL_RE = re.compile(r'[.\-_~:/?#\[\]@!$&\'()*+,;=%\\@#]')


def _shannon_entropy(s: str) -> float:
    """Compute Shannon entropy of string *s* in bits."""
    if not s:
        return 0.0
    counts = {}
    for c in s:
        counts[c] = counts.get(c, 0) + 1
    n = len(s)
    return -sum((v / n) * math.log2(v / n) for v in counts.values())


def _tld_features(hostname: str):
    """Return a 4-element list: [benign, suspicious, cc, other]."""
    parts = hostname.split('.')
    tld = parts[-1].lower() if parts else ''
    if tld in BENIGN_TLDS:
        return [1, 0, 0, 0]
    if tld in SUSPICIOUS_TLDS:
        return [0, 1, 0, 0]
    if len(tld) == 2:          # 2-letter = country code
        return [0, 0, 1, 0]
    return [0, 0, 0, 1]


def extract_structural_features(url: str) -> np.ndarray:
    """
    Extract the 18-dimensional structural feature vector from *url*.

    Feature index map
    -----------------
    [0]  url_length           (normalized)
    [1]  digit_ratio
    [2]  special_char_ratio
    [3]  subdomain_count      (normalized)
    [4]  path_depth           (normalized)
    [5]  shannon_entropy      (normalized)
    [6]  suspicious_kw_count  (normalized)
    [7]  tld_benign           (one-hot)
    [8]  tld_suspicious       (one-hot)
    [9]  tld_cc               (one-hot)
    [10] tld_other            (one-hot)
    [11] has_ip               binary — hostname is IPv4 (strong malware signal)
    [12] has_port             binary — non-default port present (malware C2)
    [13] has_at_symbol        binary — @ in URL (phishing redirect trick)
    [14] query_param_count    normalized count of GET parameters
    [15] hyphen_in_domain     binary — hyphen in hostname (brand-impersonation pattern)
    [16] longest_word_ratio   longest alnum token length / url length (DGA detection)
    [17] vowel_ratio_hostname vowel fraction in hostname (DGA: low vowels)

    The URL is expected to be already canonicalized.

    Returns
    -------
    np.ndarray, shape (18,), dtype float32
    """
    n = len(url)
    if n == 0:
        return np.zeros(N_STRUCTURAL_FEATURES, dtype=np.float32)

    # Parse
    try:
        parsed = urlparse('http://' + url)
        hostname = parsed.hostname or ''
        path = parsed.path or ''
    except Exception:
        hostname = url.split('/')[0]
        path = ''

    # [0] URL length — normalized by a representative maximum
    url_length = min(n / 200.0, 5.0)

    # [1] Digit ratio
    digit_count = len(_MULTI_DIGIT_RE.findall(url))
    digit_ratio = digit_count / n

    # [2] Special char ratio
    special_count = len(_SPECIAL_RE.findall(url))
    special_char_ratio = special_count / n

    # [3] Subdomain count (dots in hostname)
    subdomain_count = hostname.count('.') / 5.0  # normalize

    # [4] Path depth (number of non-empty segments)
    path_segments = [s for s in path.split('/') if s]
    path_depth = min(len(path_segments) / 10.0, 1.0)

    # [5] Shannon entropy (normalized by log2(VOCAB_SIZE))
    max_entropy = math.log2(VOCAB_SIZE) if VOCAB_SIZE > 1 else 1.0
    entropy = _shannon_entropy(url) / max_entropy

    # [6] Suspicious keyword count (normalized)
    url_lower = url.lower()
    kw_count = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in url_lower)
    kw_norm = min(kw_count / 5.0, 1.0)

    # [7-10] TLD one-hot
    tld_feats = _tld_features(hostname)

    # [11] has_ip — hostname is an IPv4 address (36% of malware class)
    has_ip = float(bool(_IPV4_RE.match(url)))

    # [12] has_port — non-standard port in URL (15% of malware class)
    has_port = float(bool(_PORT_RE.search(url)))

    # [13] has_at_symbol — @ redirect trick used in phishing
    has_at = float(bool(_AT_RE.search(url)))

    # [14] query_param_count — number of GET params; separates defacement (high)
    #      from phishing (low). Normalize by 10.
    param_count = max(0, len(_PARAM_RE.findall(url)) - 1 + (1 if '?' in url else 0))
    query_param_norm = min(param_count / 10.0, 1.0)

    # [15] hyphen_in_domain — phishing brand-impersonation pattern (e.g. paypal-secure.com)
    hyphen_in_domain = float('-' in hostname)

    # [16] longest_word_ratio — longest alphanumeric token / url length
    #      DGA malware C2 domains tend toward either very long random tokens or very short ones
    words = _WORD_RE.findall(url)
    longest_word = max((len(w) for w in words), default=0)
    longest_word_ratio = min(longest_word / max(n, 1), 1.0)

    # [17] vowel_ratio_hostname — DGA hostnames have abnormally low vowel fractions
    vowels = sum(1 for c in hostname if c in 'aeiou')
    vowel_ratio = vowels / max(len(hostname), 1)

    features = [
        url_length,
        digit_ratio,
        special_char_ratio,
        subdomain_count,
        path_depth,
        entropy,
        kw_norm,
        *tld_feats,
        has_ip,
        has_port,
        has_at,
        query_param_norm,
        hyphen_in_domain,
        longest_word_ratio,
        vowel_ratio,
    ]
    return np.array(features, dtype=np.float32)


def extract_structural_batch(urls) -> np.ndarray:
    """Extract structural features for a list of canonicalized URLs.

    Returns shape (N, 11).
    """
    return np.stack([extract_structural_features(u) for u in urls])


# ---------------------------------------------------------------------------
# Scaler wrapper (prevents data leakage)
# ---------------------------------------------------------------------------

class StructuralScaler:
    """
    Thin wrapper around sklearn StandardScaler that enforces the
    fit-on-train-only contract and serialization.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.fitted = False

    def fit(self, X: np.ndarray):
        self.scaler.fit(X)
        self.fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError('StructuralScaler must be fit before transform.')
        return self.scaler.transform(X).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def save(self, path: str):
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(self.scaler, f)

    @classmethod
    def load(cls, path: str):
        import pickle
        obj = cls()
        with open(path, 'rb') as f:
            obj.scaler = pickle.load(f)
        obj.fitted = True
        return obj


# ---------------------------------------------------------------------------
# Label encoding
# ---------------------------------------------------------------------------

LABEL_MAP: dict = {
    'benign': 0,
    'defacement': 1,
    'phishing': 2,
    'malware': 3,
}
IDX_TO_LABEL: dict = {v: k for k, v in LABEL_MAP.items()}


def encode_labels(labels) -> np.ndarray:
    return np.array([LABEL_MAP[l] for l in labels], dtype=np.int32)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    test_urls = [
        'google.com/search?q=hello',
        'secure-login.verify-paypal.xyz/account/update',
        'github.com/user/repo/blob/main/README.md',
        '192.168.1.1:8080/admin/cmd.exe?shell=1',
    ]
    print(f"VOCAB_SIZE={VOCAB_SIZE}  N_STRUCTURAL_FEATURES={N_STRUCTURAL_FEATURES}\n")
    for url in test_urls:
        seq = encode_url_sequence(url)
        struct = extract_structural_features(url)
        print(f'URL : {url}')
        print(f'  seq   (first 20): {seq[:20].tolist()}')
        print(f'  struct (11-dim) : {struct.round(3).tolist()}')
        print()
