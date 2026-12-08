"""Measure coordinate-aware codon view stability without model training."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from Bio import SeqIO
from binferno.features.coding_regions import read_gff, prepare_regions, view_counts
from binferno.features.codon import MODES, codon_features


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fasta",required=True)
    p.add_argument("--gff",required=True)
    p.add_argument("--mapping",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--min-length",type=int,default=1000)
    p.add_argument("--views",type=int,default=6)
    p.add_argument("--alpha",type=float,default=5)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    if args.views<2 or args.min_length<3:
        p.error("Need at least two views and minimum length >=3")
    truth=pd.read_csv(args.mapping,sep="\t",dtype=str)
    if truth.contig.duplicated().any() or truth[["contig","genome"]].isna().any().any():
        raise ValueError("Invalid truth mapping")
    labels=dict(zip(truth.contig,truth.genome))
    genes=read_gff(args.gff)
    rng=np.random.default_rng(args.seed)
    meta=[]
    arrays={m:[] for m in MODES}
    for r in SeqIO.parse(args.fasta,"fasta"):
        if r.id not in labels or len(r.seq)<args.min_length:
            continue
        L=len(r.seq)
        prepared=prepare_regions(str(r.seq),genes.get(r.id,[]))
        for v in range(args.views):
            # Same crop distribution as current SimCLR (not identical RNG sequence).
            start=0 if v==0 else int(rng.integers(0,max(1,L-args.min_length)))
            length=L if v==0 else int(rng.integers(args.min_length,L-start+1))
            c=view_counts(prepared,start,start+length)
            for mode in MODES:
                x,n=codon_features(c,mode,args.alpha)
                arrays[mode].append(x)
            meta.append((r.id,labels[r.id],v,L,start,length,n))
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(meta,columns=["contig","genome","view","contig_length","start","length","valid_codons"])
    if df.empty or df[df.view==0].contig.duplicated().any():
        raise ValueError("Empty or duplicate contigs")
    df.to_csv(out/"views.tsv",sep="\t",index=False)
    arrays={m:np.stack(x) for m,x in arrays.items()}
    np.savez_compressed(out/"view_features.npz",**arrays)
    original=np.flatnonzero(df.view.to_numpy()==0)
    cropped=np.flatnonzero(df.view.to_numpy()!=0)
    parent=np.repeat(original,args.views-1)
    g=df.genome.to_numpy()
    valid=df.valid_codons.to_numpy()>0
    eligible=original[valid[original]]
    if np.unique(g[eligible]).size<2:
        raise ValueError("Need two genomes with valid original views")
    negative=np.array([rng.choice(eligible) for _ in cropped])
    bad=g[negative]==g[parent]
    while bad.any():
        negative[bad]=rng.choice(eligible,size=int(bad.sum()))
        bad=g[negative]==g[parent]
    rows=[]
    keep=valid[parent]&valid[cropped]
    for mode,x in arrays.items():
        if mode=="raw":
            x=np.sqrt(x)
        for lo,hi in [(0,np.inf),(1000,2000),(2000,5000),(5000,10000),(10000,50000),(50000,np.inf)]:
            mask=keep&(df.contig_length.to_numpy()[cropped]>=lo)&(df.contig_length.to_numpy()[cropped]<hi)
            if not mask.any():
                continue
            a,b,c=parent[mask],cropped[mask],negative[mask]
            pos=np.linalg.norm(x[a]-x[b],axis=1)
            neg=np.linalg.norm(x[c]-x[b],axis=1)
            rows.append(dict(mode=mode,lower=lo,upper=hi,pairs=len(a),positive_distance=pos.mean(),negative_distance=neg.mean(),gap=(neg-pos).mean()))
    pd.DataFrame(rows).to_csv(out/"view_metrics.tsv",sep="\t",index=False)


if __name__=="__main__":
    main()
