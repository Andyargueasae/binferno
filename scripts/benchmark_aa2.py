"""Standalone AA2/TNF genome discrimination benchmark.

Run from repository root: python scripts/benchmark_aa2.py --help
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.metrics import roc_auc_score
from binferno.features.aa2 import aa2_counts, aa2_features
from binferno.features.kmer import _calculate_kmer_composition


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fasta", required=True)
    p.add_argument("--faa", required=True)
    p.add_argument("--mapping", required=True, help="Headered TSV: contig, genome")
    p.add_argument("--protein-map", required=True, help="Headered TSV: protein, contig")
    p.add_argument("--out", required=True)
    p.add_argument("--pairs", type=int, default=100000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--alpha", type=float, default=400)
    args = p.parse_args()
    if args.pairs < 1:
        p.error("--pairs must be positive")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    truth = pd.read_csv(args.mapping, sep="\t", dtype=str)
    pm = pd.read_csv(args.protein_map, sep="\t", dtype=str)
    for frame, key, value in [(truth, "contig", "genome"), (pm, "protein", "contig")]:
        if frame[[key, value]].isna().any().any() or frame[key].duplicated().any():
            raise ValueError(f"Missing or duplicate {key} mapping")
    labels = dict(zip(truth.contig, truth.genome))
    protein_map = dict(zip(pm.protein, pm.contig))
    seqs = [(r.id, str(r.seq).upper()) for r in SeqIO.parse(args.fasta, "fasta") if r.id in labels]
    if len({x[0] for x in seqs}) != len(seqs):
        raise ValueError("Duplicate contig IDs")
    proteins = defaultdict(list)
    selected = {x[0] for x in seqs}
    for r in SeqIO.parse(args.faa, "fasta"):
        if r.id not in protein_map:
            raise ValueError(f"Unmapped protein: {r.id}")
        c = protein_map[r.id]
        if c in selected:
            proteins[c].append(str(r.seq))
    t = time.perf_counter()
    tnf = _calculate_kmer_composition(seqs).to_numpy(dtype=np.float32)
    times = {"tnf_seconds": time.perf_counter() - t}
    t = time.perf_counter()
    counts = [aa2_counts(proteins[c]) for c, _ in seqs]
    times["aa2_count_seconds"] = time.perf_counter() - t
    n = np.array([x.sum() for x in counts])
    features = {"TNF": tnf}
    for mode in ("frequency", "enrichment"):
        t = time.perf_counter()
        features[mode] = np.array([aa2_features(x, mode, args.alpha)[0] for x in counts])
        times[mode + "_seconds"] = time.perf_counter() - t
    gc = np.array([(s.count("G")+s.count("C"))/max(1,sum(s.count(b) for b in "ACGT")) for _,s in seqs])
    length = np.array([len(s) for _,s in seqs])
    g = np.array([labels[c] for c,_ in seqs])
    meta = pd.DataFrame({"contig":[c for c,_ in seqs],"genome":g,"length":length,"gc":gc,"valid_pairs":n})
    meta.to_csv(out/"contigs.tsv",sep="\t",index=False)
    np.savez_compressed(out/"features.npz", **features)
    eligible = np.flatnonzero(n > 0)
    groups = [eligible[g[eligible]==label] for label in np.unique(g[eligible])]
    positive_groups = [x for x in groups if len(x)>1]
    if len(groups)<2 or not positive_groups:
        raise ValueError("Need at least two genomes with AA2 and one with multiple contigs")
    rng = np.random.default_rng(args.seed)
    pos = np.array([rng.choice(positive_groups[rng.integers(len(positive_groups))],2,replace=False) for _ in range(args.pairs)])
    neg = np.array([[rng.choice(groups[i]),rng.choice(groups[j])] for i,j in (rng.choice(len(groups),2,replace=False) for _ in range(args.pairs))])
    pairs = np.vstack([pos,neg])
    i,j = pairs.T
    y = np.repeat([1,0],args.pairs)
    distances = {}
    for name,x in features.items():
        norm = np.linalg.norm(x,axis=1,keepdims=True)
        z = x/np.maximum(norm,1e-12)
        distances[name] = np.concatenate([1-(z[a]*z[b]).sum(axis=1) for a,b in zip(np.array_split(i, max(1,len(i)//2048)),np.array_split(j,max(1,len(j)//2048)))])
    for name in ("frequency","enrichment"):
        distances["TNF+"+name] = (distances["TNF"]+distances[name])/2
    rows = []
    for subset,mask in [("all",np.ones(len(y),dtype=bool)),("GC_matched",np.abs(gc[i]-gc[j])<=0.01)] + [(f"{lo}-{hi}bp",(length[i]>=lo)&(length[i]<hi)&(length[j]>=lo)&(length[j]<hi)) for lo,hi in [(0,2000),(2000,5000),(5000,10000),(10000,50000),(50000,np.inf)]]:
        if len(np.unique(y[mask]))<2:
            continue
        for name,d in distances.items():
            rows.append(dict(subset=subset,feature=name,positive=int(y[mask].sum()),negative=int((1-y[mask]).sum()),auroc=roc_auc_score(y[mask],-d[mask]),same_mean=float(d[mask&(y==1)].mean()),different_mean=float(d[mask&(y==0)].mean())))
    pd.DataFrame(rows).to_csv(out/"pair_metrics.tsv",sep="\t",index=False)
    times.update({name+"_bytes": x.nbytes for name,x in features.items()})
    times.update(contigs=len(seqs),missing_aa2=int((n==0).sum()),seed=args.seed,alpha=args.alpha)
    (out/"benchmark.json").write_text(json.dumps(times,indent=2))


if __name__ == "__main__":
    main()
