"""
canonicalizer.py
================
Deterministic URL canonicalization applied BEFORE any split.
Ensures identical preprocessing at training time and inference time,
eliminating a major source of training–serving skew (bias).

Rules applied (in order):
  1. Strip leading/trailing whitespace
  2. Lowercase the entire URL
  3. Remove scheme prefix (http://, https://, ftp://)
  4. Remove leading www. (first subdomain only)
  5. Decode percent-encoding (%xx) once
  6. Decode Punycode (IDNA) hostnames to Unicode
  7. Collapse duplicate slashes in path (// → /)
  8. Strip trailing slash from path (preserves root /)
  9. Preserve query string and fragment as-is (already lowercased)

No whitelist, no reputation lookup, no threshold — purely syntactic.
"""

import re
import unicodedata
from urllib.parse import urlparse, unquote, urlunparse


# Pre-compiled patterns for speed
_SCHEME_RE = re.compile(r'^[a-z][a-z0-9+\-.]*://', re.IGNORECASE)
_MULTI_SLASH_RE = re.compile(r'/{2,}')
_WWW_RE = re.compile(r'^www\.')


def _decode_punycode(hostname: str) -> str:
    """Convert ACE-encoded (xn--) hostname labels to Unicode."""
    try:
        labels = hostname.split('.')
        decoded = []
        for label in labels:
            if label.startswith('xn--'):
                try:
                    decoded.append(label.encode('ascii').decode('idna'))
                except (UnicodeError, UnicodeDecodeError):
                    decoded.append(label)
            else:
                decoded.append(label)
        return '.'.join(decoded)
    except Exception:
        return hostname


def canonicalize_url(url: str) -> str:
    """
    Return a canonical, deterministic form of *url*.

    Parameters
    ----------
    url : str
        Raw URL string as it appears in the dataset or at inference.

    Returns
    -------
    str
        Canonicalized URL.  Always a str; never raises.
    """
    if not isinstance(url, str):
        url = str(url)

    # 1. Whitespace
    url = url.strip()

    # 2. Lowercase
    url = url.lower()

    # 3. Remove scheme — we want scheme-agnostic features
    url = _SCHEME_RE.sub('', url)

    # Now attempt structured parse on the scheme-stripped string by
    # prepending a fake scheme so urlparse can work correctly.
    try:
        parsed = urlparse('http://' + url)
        hostname = parsed.hostname or ''
        path = parsed.path or ''
        query = parsed.query or ''
        fragment = parsed.fragment or ''

        # 4. Remove leading www.
        hostname = _WWW_RE.sub('', hostname)

        # 5. Percent-decode path and query ONCE
        path = unquote(path, errors='replace')
        query = unquote(query, errors='replace')

        # 6. Punycode decode hostname
        hostname = _decode_punycode(hostname)

        # 7. Normalize Unicode (NFC)
        hostname = unicodedata.normalize('NFC', hostname)
        path = unicodedata.normalize('NFC', path)

        # 8. Collapse duplicate slashes in path
        if path:
            path = _MULTI_SLASH_RE.sub('/', path)

        # 9. Strip trailing slash (unless path is just '/')
        if len(path) > 1 and path.endswith('/'):
            path = path.rstrip('/')

        # 10. Reconstruct — port is preserved if present
        port = parsed.port
        netloc = hostname
        if port and port not in (80, 443):
            netloc = f'{hostname}:{port}'

        # Rebuild without scheme
        reconstructed = netloc
        if path:
            reconstructed += path
        if query:
            reconstructed += '?' + query
        if fragment:
            reconstructed += '#' + fragment

        return reconstructed

    except Exception:
        # Fallback: return lowercased, scheme-stripped string
        return url


# ---------------------------------------------------------------------------
# Batch helper
# ---------------------------------------------------------------------------

def canonicalize_series(urls) -> list:
    """
    Canonicalize an iterable of URL strings.

    Parameters
    ----------
    urls : iterable of str

    Returns
    -------
    list of str
    """
    return [canonicalize_url(u) for u in urls]


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    test_cases = [
        ('http://www.GOOGLE.COM/Search?q=Test', 'google.com/search?q=test'),
        ('HTTPS://WWW.xn--bcher-kva.example.de/path//to/../page/', 'bücher.example.de/path/to/../page'),
        ('http://evil.com/%2F%2Fadmin', 'evil.com//admin'),
        ('ftp://Files.Server.org', 'files.server.org'),
        ('malicious-site.ru/', 'malicious-site.ru'),
        ('http://192.168.1.1:8080/login?user=admin', '192.168.1.1:8080/login?user=admin'),
    ]

    print(f"{'Input':<55} {'Canonical'}")
    print('-' * 100)
    for raw, _ in test_cases:
        canon = canonicalize_url(raw)
        print(f'{raw:<55} {canon}')
