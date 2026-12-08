"""Prepare coordinate-aware codon features in Binferno's existing view-major order."""
import numpy as np
import pandas as pd
from ..features.coding_regions import prepare_regions, view_counts
from ..features.codon import codon_features


def prepare_codon_views(fragment_dict, namelist, regions, expected_index,
                        mode="rscu_shrinkage", alpha=5.0):
    """Return features and valid sense counts, aligned to canonical features.

    regions is the mapping returned by read_gff. No gene prediction is
    performed here. Coordinates must refer to the original assembly.
    """
    rows = {}
    counts = {}
    for name in namelist:
        entry = fragment_dict[name]
        seq = entry["sequence"]
        prepared = prepare_regions(seq, regions.get(name, []))
        for view, info in entry["fragment_info"].items():
            start, length = info["start_pos"], info["length"]
            if start < 0 or length < 0 or start + length > len(seq):
                raise ValueError(f"Invalid view coordinates: {view}")
            if view in rows:
                raise ValueError(f"Duplicate view: {view}")
            rows[view], counts[view] = codon_features(
                view_counts(prepared, start, start+length), mode, alpha
            )
    idx = pd.Index(expected_index)
    if not idx.is_unique or set(idx) != set(rows):
        raise ValueError("Codon and canonical view IDs differ")
    matrix = pd.DataFrame(np.stack([rows[v] for v in idx]), index=idx)
    matrix.columns = [f"codon_{i}" for i in range(matrix.shape[1])]
    return matrix, pd.Series([counts[v] for v in idx], index=idx, name="valid_codons")
