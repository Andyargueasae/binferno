"""Experimental codon composition, using a fixed bacterial genetic code (11)."""
from itertools import product
from collections import defaultdict

import numpy as np
from Bio.Data import CodonTable

CODONS = tuple(map("".join, product("ACGT", repeat=3)))
INDEX = {c: i for i, c in enumerate(CODONS)}
TABLE = CodonTable.unambiguous_dna_by_id[11]
SENSE = np.array([INDEX[c] for c in CODONS if c in TABLE.forward_table])
FAMILIES = defaultdict(list)
for c in CODONS:
    if c in TABLE.forward_table:
        FAMILIES[TABLE.forward_table[c]].append(INDEX[c])
SYN = [np.array(v) for _, v in sorted(FAMILIES.items()) if len(v) > 1]
LOOKUP = np.full(256, -1, dtype=np.int32)
for i, b in enumerate("ACGT"):
    LOOKUP[ord(b)] = LOOKUP[ord(b.lower())] = i
MODES = ("raw", "rscu", "rscu_shrinkage", "degeneracy", "gc_position")


def encode_codons(seq):
    """Encode in-frame triplets; ambiguous codons have index -1."""
    a = LOOKUP[np.frombuffer(str(seq).encode("ascii", errors="replace"), dtype=np.uint8)]
    t = a[:len(a)//3*3].reshape(-1, 3)
    return np.where((t >= 0).all(axis=1), t @ np.array([16, 4, 1]), -1)


def count_codons(sequences):
    out = np.zeros(64, dtype=np.int64)
    for seq in sequences:
        c = encode_codons(seq)
        out += np.bincount(c[c >= 0], minlength=64)
    return out


def _ratio(a, b, alpha):
    return (a + alpha/2) / (b + alpha) if b + alpha > 0 else 0.5


def codon_features(counts, mode="rscu_shrinkage", alpha=5.0):
    """Return float32 features and valid sense-codon count.

    RSCU modes return centered RSCU (RSCU - 1); absent families
    are neutral. Shrinkage uses a uniform family-specific prior.
    Degeneracy statistics pool prefix-specific 2/4-fold families.
    """
    c = np.asarray(counts, dtype=np.float64)
    if c.shape != (64,) or not np.isfinite(c).all() or (c < 0).any():
        raise ValueError("Expected 64 finite nonnegative counts")
    if mode not in MODES or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Invalid mode or prior")
    n = c[SENSE].sum()
    if mode == "raw":
        x = c[SENSE] / max(n, 1)
    elif mode in ("rscu", "rscu_shrinkage"):
        x = []
        for ids in SYN:
            f = c[ids]
            a = alpha if mode == "rscu_shrinkage" else 0
            den = f.sum() + a
            x.extend((len(ids)*f + a)/den - 1 if den else np.zeros(len(ids)))
    elif mode == "gc_position":
        x = [sum(c[i] for i in SENSE if CODONS[i][j] in "GC")/n if n else 0.5 for j in range(3)]
    else:
        # Group by amino acid AND first two positions, not entire sixfold families.
        boxes = defaultdict(list)
        for codon, aa in TABLE.forward_table.items():
            boxes[(aa, codon[:2])].append(codon)
        pools = {2: defaultdict(float), 4: defaultdict(float)}
        two = {"CT": defaultdict(float), "AG": defaultdict(float)}
        for box in boxes.values():
            ends = "".join(sorted(z[-1] for z in box))
            if ends in two:
                for z in box:
                    two[ends][z[-1]] += c[INDEX[z]]
            elif ends == "ACGT":
                for z in box:
                    pools[4][z[-1]] += c[INDEX[z]]
        p, q, r = two["CT"], two["AG"], pools[4]
        x = [_ratio(p["C"],sum(p.values()),alpha),
             _ratio(q["G"],sum(q.values()),alpha)]
        x += [(r[b]+alpha/4)/(sum(r.values())+alpha) for b in "CGA"]
    return np.asarray(x, dtype=np.float32), int(n)
