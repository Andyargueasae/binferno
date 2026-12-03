"""Experimental ordered amino-acid composition features."""
import numpy as np

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
_LOOKUP = np.full(256, -1, dtype=np.int64)
for i, aa in enumerate(ALPHABET):
    _LOOKUP[ord(aa)] = _LOOKUP[ord(aa.lower())] = i


def aa2_counts(proteins):
    """Pool within-protein adjacent pairs; never bridge invalid residues."""
    counts = np.zeros(400, dtype=np.int64)
    for protein in proteins:
        codes = _LOOKUP[np.frombuffer(str(protein).encode("ascii", errors="replace"), dtype=np.uint8)]
        left, right = codes[:-1], codes[1:]
        valid = (left >= 0) & (right >= 0)
        counts += np.bincount(20 * left[valid] + right[valid], minlength=400)
    return counts


def aa2_features(counts, mode="frequency", alpha=400.0):
    """Return float32 features and the number of valid pairs.

    Enrichment shrinks the joint distribution toward smoothed independence.
    Missing observations return zero features and count zero.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if counts.shape != (400,) or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Expected 400 finite nonnegative counts")
    if mode not in ("frequency", "enrichment"):
        raise ValueError("Unknown AA2 mode")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive")
    n = counts.sum()
    if n == 0:
        return np.zeros(400, dtype=np.float32), 0
    if mode == "frequency":
        return (counts / n).astype(np.float32), int(n)
    joint = counts.reshape(20, 20)
    p = (joint.sum(axis=1) + 0.5) / (n + 10)
    q = (joint.sum(axis=0) + 0.5) / (n + 10)
    expected = np.outer(p, q)
    posterior = (joint + alpha * expected) / (n + alpha)
    return np.log2(posterior / expected).ravel().astype(np.float32), int(n)
