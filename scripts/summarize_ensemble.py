#!/usr/bin/env python3
"""Collect run resources and optional CAMI-compatible predictions."""
import argparse
import csv
import json
import re
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("root",type=Path)
p.add_argument("--sample-id")
a=p.parse_args()
rows=[]
stages=[]
for run in sorted(a.root.glob("*/rep_*")):
    if not run.is_dir():
        continue
    def read(name,default=""):
        f=run/name
        return f.read_text() if f.is_file() else default
    info=json.loads(read("summary.json","{}"))
    resources=read("resources.txt")
    rss=re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)",resources)
    rows.append(dict(backend=run.parent.name,replicate=run.name,
        status=read("exit_status.txt","unknown").strip(),pilot=info.get("pilot"),
        walltime_s=info.get("walltime_s"),peak_rss_gib=int(rss.group(1))/1024**2 if rss else None,
        final_bins=info.get("final_bins"),disk_kib=read("disk_usage_kib.txt").split("\t")[0].strip(),
        commit=read("commit.txt").strip()))
    for stage,values in json.loads(read("ensemble/stages.json","{}")).items():
        stages.append(dict(backend=run.parent.name,replicate=run.name,stage=stage,**values))
    if a.sample_id and read("exit_status.txt").strip()=="0" and (run/"binferno_res.tsv").is_file():
        (run/"prediction.binning").write_text("@Version:0.9.0\n@SampleID:"+a.sample_id+
            "\n@@SEQUENCEID\tBINID\n"+read("binferno_res.tsv"))
for name,records in [("benchmark.tsv",rows),("stages.tsv",stages)]:
    if records:
        with (a.root/name).open("w") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]),delimiter="\t")
            w.writeheader()
            w.writerows(records)
