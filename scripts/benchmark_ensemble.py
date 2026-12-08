#!/usr/bin/env python3
"""Benchmark native postprocessing with a trusted saved ClusterResult."""
import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path
from loguru import logger
from binferno.postprocessing import BinfernoPostprocessor
from binferno.postprocessing.ensemble import run_ensemble

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--backend",choices=["checkm","membership","membership-galah"],required=True)
    p.add_argument("--stage",choices=["prepare","run"],required=True)
    for key in ("cluster-dir","contigs","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--minbin-size",type=int,default=200000)
    p.add_argument("--threshold",type=float,default=0.95)
    p.add_argument("--keep",type=int,default=2)
    p.add_argument("--ani",type=float,default=99.9)
    p.add_argument("--af",type=float,default=90)
    p.add_argument("--checkm-db",default="")
    p.add_argument("--checkm2-db",default="")
    p.add_argument("--checkm2-executable",default="checkm2")
    p.add_argument("--galah",default="galah")
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    a.output=a.output.resolve()
    a.contigs=a.contigs.resolve()
    dest=a.output/"cluster_res"
    if a.stage=="prepare":
        dest.mkdir(parents=True)
        source=a.cluster_dir.resolve()/"cluster_results.pkl"
        with source.open("rb") as f:
            r=pickle.load(f)
        normalized={}
        for key,df in r.clusters.items():
            name=Path(key).name
            if name in normalized:
                raise ValueError("Duplicate candidate basename: "+name)
            normalized[name]=df
            df[["contig_id","cluster_id"]].to_csv(dest/name,sep="\t",header=False,index=False)
        r.clusters=normalized
        with (dest/"cluster_results.pkl").open("wb") as f:
            pickle.dump(r,f)
        if a.backend=="checkm":
            seed=f"weight_seed_kmeans_k_{r.n_genome}_result.tsv_bins"
            src=a.cluster_dir.resolve()/seed
            if not src.is_dir() or not any(src.glob("*.fa")):
                raise ValueError("Missing seed FASTAs: "+str(src))
            (dest/seed).symlink_to(src,target_is_directory=True)
        digest=hashlib.sha256()
        with source.open("rb") as f:
            for block in iter(lambda:f.read(1024*1024),b""):
                digest.update(block)
        (a.output/"input.json").write_text(json.dumps({"pickle_sha256":digest.hexdigest(),
            "assembly":str(a.contigs),"config":{k:str(v) for k,v in vars(a).items()}},indent=2))
        return
    with (dest/"cluster_results.pkl").open("rb") as f:
        r=pickle.load(f)
    logger.add(a.output/"postprocessing.log")
    start=time.perf_counter()
    if a.pilot:
        if a.backend=="checkm":
            raise ValueError("Pilot is for ensemble backends only")
        run_ensemble(a.contigs,r,a.output,logger,a.threads,a.minbin_size,a.threshold,a.keep,
                     a.backend=="membership-galah",a.galah,a.ani,a.af,pilot=True)
    else:
        processor=BinfernoPostprocessor(backend=a.backend,checkm_database=Path(a.checkm_db),
            reuse_checkm_profile=False,write_checkm_quality_reports=True,minbin_size=a.minbin_size,
            membership_threshold=a.threshold,ensemble_keep=a.keep,galah_executable=a.galah,
            galah_ani=a.ani,galah_af=a.af,checkm2_executable=a.checkm2_executable,
            checkm2_database=a.checkm2_db)
        processor(a.contigs,r,a.output,a.threads,logger,False)
        if not (a.output/"binferno_res.tsv").is_file():
            raise RuntimeError("Missing final assignment")
    (a.output/"summary.json").write_text(json.dumps({"backend":a.backend,"pilot":a.pilot,
        "walltime_s":time.perf_counter()-start,"final_bins":None if a.pilot else len(list((a.output/"res_bins").glob("*.fa")))},indent=2))

if __name__=="__main__":
    main()
