"""Standalone, genome-held-out codon benchmark and local graph re-ranking."""
import argparse
import json
import time
import resource
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupShuffleSplit
from binferno.features.codon import MODES, codon_features
from binferno.features.coding_regions import read_gff, prepare_regions, view_counts
from binferno.features.kmer import _calculate_kmer_composition


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def distance(x, i, j):
    return np.concatenate([np.linalg.norm(x[a]-x[b], axis=1) for a,b in zip(np.array_split(i,max(1,(len(i)+2047)//2048)),np.array_split(j,max(1,(len(j)+2047)//2048)))])


def pairs(indices, labels, n, rng):
    groups = [indices[labels[indices]==g] for g in np.unique(labels[indices])]
    pos = [g for g in groups if len(g)>1]
    if not pos or len(groups)<2:
        raise ValueError("Each split needs at least two genomes and a multi-contig genome")
    same = [rng.choice(pos[rng.integers(len(pos))],2,replace=False) for _ in range(n)]
    diff = [[rng.choice(groups[a]),rng.choice(groups[b])] for a,b in (rng.choice(len(groups),2,replace=False) for _ in range(n))]
    return np.asarray(same+diff), np.repeat([1,0],n)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fasta",required=True)
    p.add_argument("--gff",required=True,help="Prokaryotic CDS GFF3, table 11")
    p.add_argument("--mapping",required=True,help="TSV header: contig, genome")
    p.add_argument("--out",required=True)
    p.add_argument("--pairs",type=int,default=50000,help="Pairs per class per split")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--alpha",type=float,default=5)
    p.add_argument("--min-length",type=int,default=1000)
    p.add_argument("--coverage",help="Optional TSV indexed by contig; numeric nonnegative coverage columns")
    p.add_argument("--neighbors",type=int,default=100)
    args=p.parse_args()
    if args.pairs<1 or args.neighbors<10:
        p.error("Positive pairs and at least ten neighbors required")
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    truth=pd.read_csv(args.mapping,sep="\t",dtype=str)
    if truth[["contig","genome"]].isna().any().any() or truth.contig.duplicated().any():
        raise ValueError("Missing or duplicate ground truth")
    mapping=dict(zip(truth.contig,truth.genome))
    genes=read_gff(args.gff)
    seqs=[(r.id,str(r.seq).upper()) for r in SeqIO.parse(args.fasta,"fasta") if r.id in mapping and len(r.seq)>=args.min_length]
    if not seqs or len({c for c,_ in seqs})!=len(seqs):
        raise ValueError("Empty or duplicate contig set")
    ids=[c for c,_ in seqs]
    labels=np.array([mapping[c] for c in ids])
    length=np.array([len(s) for _,s in seqs])
    gc=np.array([(s.count("G")+s.count("C"))/max(1,sum(s.count(b) for b in "ACGT")) for _,s in seqs])
    t=time.perf_counter()
    tnf=_calculate_kmer_composition(seqs).to_numpy(dtype=np.float32)
    timing={"tnf_seconds":time.perf_counter()-t}
    t=time.perf_counter()
    counts=np.stack([view_counts(prepare_regions(s,genes[c]),0,len(s)) for c,s in seqs])
    timing["codon_count_seconds"]=time.perf_counter()-t
    features={"TNF":tnf}
    for mode in MODES:
        t=time.perf_counter()
        f=[codon_features(c,mode,args.alpha) for c in counts]
        features[mode]=np.stack([x for x,n in f])
        timing[mode+"_seconds"]=time.perf_counter()-t
    n=np.array([n for x,n in f])
    if args.coverage:
        cov=pd.read_csv(args.coverage,sep="\t",index_col=0)
        cov.index=cov.index.astype(str)
        x=cov.reindex(ids).to_numpy(dtype=np.float32)
        if not np.isfinite(x).all() or (x<0).any():
            raise ValueError("Invalid or missing coverage")
        features["coverage"]=np.log1p(x)
    eligible=np.flatnonzero(n>0)
    splitter=GroupShuffleSplit(n_splits=1,test_size=.3,random_state=args.seed)
    a,b=next(splitter.split(eligible,groups=labels[eligible]))
    train,test=eligible[a],eligible[b]
    split=np.full(len(ids),"missing",dtype=object)
    split[train]="calibration";split[test]="test"
    pd.DataFrame(dict(contig=ids,genome=labels,length=length,gc=gc,valid_codons=n,split=split)).to_csv(out/"contigs.tsv",sep="\t",index=False)
    np.savez_compressed(out/"features.npz",**features)
    np.save(out/"codon_counts.npy",counts)
    rng=np.random.default_rng(args.seed)
    # Hellinger geometry for frequencies; Euclidean for centered RSCU/ratios.
    vectors={k:np.sqrt(v) if k in ("TNF","raw") else v for k,v in features.items()}
    cal,ycal=pairs(train,labels,args.pairs,rng)
    held,y=pairs(test,labels,args.pairs,rng)
    scales={k:max(float(np.median(distance(v,*cal.T))),1e-8) for k,v in vectors.items()}
    def distances(p):
        return {k:distance(v,*p.T)/scales[k] for k,v in vectors.items()}
    dc,dt=distances(cal),distances(held)
    base=lambda d: (d["TNF"]+d["coverage"])/2 if "coverage" in d else d["TNF"]
    weights=[0,.01,.025,.05,.1,.2,.5,1]
    rows=[]
    i,j=held.T
    subsets={"all":np.ones(len(y),bool),"GC_close":np.abs(gc[i]-gc[j])<=.01}
    for lo,hi in [(1000,2000),(2000,5000),(5000,10000),(10000,50000),(50000,np.inf)]:
        subsets[f"{lo}-{hi}"]=(length[i]>=lo)&(length[i]<hi)&(length[j]>=lo)&(length[j]<hi)
    for mode in MODES:
        best=max(weights,key=lambda w:roc_auc_score(ycal,-((1-w)*base(dc)+w*dc[mode])))
        for w in weights:
            d=(1-w)*base(dt)+w*dt[mode]
            for name,mask in subsets.items():
                if np.unique(y[mask]).size==2:
                    rows.append(dict(mode=mode,weight=w,selected_on_calibration=w==best,subset=name,positive=int(y[mask].sum()),negative=int((1-y[mask]).sum()),auroc=roc_auc_score(y[mask],-d[mask]),auprc=average_precision_score(y[mask],-d[mask])))
    pd.DataFrame(rows).to_csv(out/"fusion_metrics.tsv",sep="\t",index=False)
    np.savez_compressed(out/"pair_distances.npz",calibration_pairs=cal,test_pairs=held,calibration_labels=ycal,test_labels=y,**{"cal_"+k:v for k,v in dc.items()},**{"test_"+k:v for k,v in dt.items()})
    # Candidate retrieval in baseline space using HNSW, followed by exact re-ranking.
    import hnswlib
    baseline=vectors["TNF"]/scales["TNF"]
    if "coverage" in vectors:
        baseline=np.concatenate([baseline,vectors["coverage"]/scales["coverage"]],axis=1)
    baseline=np.ascontiguousarray(baseline,dtype=np.float32)
    k=min(args.neighbors,len(test)-1)
    if k<1:
        raise ValueError("Insufficient held-out contigs")
    index=hnswlib.Index(space="l2",dim=baseline.shape[1])
    index.init_index(max_elements=len(test),ef_construction=200,M=16,random_seed=args.seed)
    index.add_items(baseline[test],test,num_threads=1)
    index.set_ef(max(300,k+1))
    candidates,_=index.knn_query(baseline[test],k=k+1,num_threads=1)
    # HNSW returns uint64 labels; mixing them with signed query indices
    # promotes stacked pairs to float64, which NumPy cannot use as indices.
    candidates = candidates.astype(np.intp, copy=False)
    candidates=np.stack([r[r!=q][:k] for q,r in zip(test,candidates)])
    ii=np.repeat(test,k); jj=candidates.ravel()
    graph=distances(np.column_stack([ii,jj]))
    bd=base(graph).reshape(-1,k)
    correct=labels[candidates]==labels[test,None]
    graphrows=[]
    for mode in MODES:
        md=graph[mode].reshape(-1,k)
        for w in weights:
            order=np.argsort((1-w)*bd+w*md,axis=1,kind="stable")
            hits=np.take_along_axis(correct,order,axis=1)
            for top in (10,50,100):
                if top<=k:
                    graphrows.append(dict(mode=mode,weight=w,k=top,precision=float(hits[:,:top].mean())))
    pd.DataFrame(graphrows).to_csv(out/"graph_metrics.tsv",sep="\t",index=False)
    np.savez_compressed(out/"graph_candidates.npz",queries=test,candidates=candidates,**graph)
    timing.update(scales=scales,missing=int((n==0).sum()),contigs=len(ids),peak_rss_platform_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,seed=args.seed,alpha=args.alpha,feature_bytes={k:v.nbytes for k,v in features.items()})
    (out/"benchmark.json").write_text(json.dumps(timing,indent=2))


if __name__=="__main__":
    main()
