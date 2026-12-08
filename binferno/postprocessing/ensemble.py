"""Experimental ensemble selection for candidates from a single assembly."""
from collections import defaultdict, OrderedDict, Counter
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

from .writer_utils import _iter_fasta, read_cluster_contigs

def read_quality_report(path, expected, empty_proteins=()):
    """Allow omitted scores only for independently verified empty protein files."""
    scores = {}
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"Name", "Completeness", "Contamination"} <= set(reader.fieldnames or []):
            raise ValueError("Invalid CheckM2 quality_report.tsv columns")
        for row in reader:
            name = row["Name"]
            if name in scores or name not in expected:
                raise ValueError(f"Unexpected or duplicate CheckM2 bin: {name}")
            comp, cont = float(row["Completeness"]), float(row["Contamination"])
            if not (math.isfinite(comp) and math.isfinite(cont)
                    and 0 <= comp <= 100 and cont >= 0):
                raise ValueError(f"Invalid CheckM2 scores for {name}")
            scores[name] = (comp, cont)
    missing = set(expected) - set(scores)
    unexplained = missing - set(empty_proteins)
    if unexplained:
        raise ValueError(f"Missing CheckM2 scores for {unexplained}")
    if not scores:
        raise ValueError("CheckM2 produced no usable quality scores")
    return scores


def candidate_index(bins):
    unique = {}
    assignments = {}
    for method in sorted(bins):
        assignments[method] = {}
        for label, contigs in sorted(bins[method].items()):
            key = tuple(sorted(contigs))
            if not key:
                raise ValueError("Empty candidate bin")
            if key not in unique:
                unique[key] = f"candidate_{len(unique):09d}"
            assignments[method][label] = unique[key]
    return unique, assignments


def write_candidates(assembly, unique, directory):
    """Stream assembly once; bound the number of open FASTA handles."""
    reverse = defaultdict(list)
    for contigs, name in unique.items():
        for contig in contigs:
            reverse[contig].append(name)
    handles = OrderedDict()
    seen = set()
    try:
        for contig, seq in _iter_fasta(str(assembly)):
            if contig not in reverse:
                continue
            if contig in seen or not seq:
                raise ValueError(f"Duplicate or empty assembly contig: {contig}")
            seen.add(contig)
            for name in reverse[contig]:
                if name not in handles:
                    if len(handles) >= 64:
                        _, handle = handles.popitem(last=False)
                        handle.close()
                    handles[name] = open(directory / (name + ".fa"), "a")
                handles.move_to_end(name)
                handles[name].write(f">{contig}\n{seq}\n")
    finally:
        for handle in handles.values():
            handle.close()
    if set(reverse) != seen:
        raise ValueError(f"Candidate contigs absent from assembly: {len(set(reverse) - seen)}")



def membership_screen(unique, lengths, threshold=0.95, keep=2):
    """Greedy anchor groups, not transitive connected components.

    Rank by size (proxy only), then ID. Retain up to keep per group.
    Weighted Jaccard is computed only for anchors sharing a contig.
    """
    if not 0 < threshold <= 1 or keep < 1:
        raise ValueError("Invalid membership threshold or representative count")
    sizes = {name: sum(lengths[c] for c in cs) for cs, name in unique.items()}
    by_name = {name: cs for cs, name in unique.items()}
    index = defaultdict(list)
    groups = {}
    for name in sorted(by_name, key=lambda n: (-sizes[n], n)):
        overlaps = Counter()
        for c in by_name[name]:
            for anchor in index[c]:
                overlaps[anchor] += lengths[c]
        best = None
        best_score = 0.0
        for anchor, shared in overlaps.items():
            score = shared / (sizes[name] + sizes[anchor] - shared)
            if score >= threshold and (score > best_score or
                    (score == best_score and (best is None or anchor < best))):
                best, best_score = anchor, score
        if best is None:
            groups[name] = [name]
            for c in by_name[name]:
                index[c].append(name)
        else:
            groups[best].append(name)
    retained = {n for members in groups.values() for n in members[:keep]}
    return {cs: n for cs, n in unique.items() if n in retained}, groups


def parse_galah(path, expected, keep=2):
    """Validate complete representative/member mapping and retain alternatives."""
    groups = defaultdict(list)
    seen = set()
    with open(path) as handle:
        for line in handle:
            rep, member = (Path(x).stem for x in line.rstrip("\n").split("\t"))
            if rep not in expected or member not in expected or member in seen:
                raise ValueError("Invalid Galah cluster definition: " + line)
            groups[rep].append(member)
            seen.add(member)
    if seen != expected:
        raise ValueError("Incomplete Galah cluster definition")
    for rep, members in groups.items():
        if rep not in members:
            raise ValueError("Galah representative absent from own cluster")
    return groups


def select_nonoverlapping(unique, scores, min_completeness=0, max_contamination=100,
                          ani_groups=None):
    """Select intact bins by C-5T; never trim a scored bin."""
    by_name = {n: cs for cs, n in unique.items()}
    occupied, used_groups, selected = set(), set(), []
    group_of = {n: rep for rep, members in (ani_groups or {}).items() for n in members}
    for name in sorted(scores, key=lambda n: (-(scores[n][0]-5*scores[n][1]),
                                              -scores[n][0], scores[n][1], n)):
        comp, cont = scores[name]
        if comp < min_completeness or cont > max_contamination or comp-5*cont <= 0:
            continue
        group = group_of.get(name, name)
        if group in used_groups or occupied.intersection(by_name[name]):
            continue
        selected.append(name)
        occupied.update(by_name[name])
        used_groups.add(group)
    return selected


def run_ensemble(assembly, result, output, logger, threads=16, min_size=200000,
                 threshold=0.95, keep=2, use_galah=False, galah="galah",
                 ani=99.9, af=90.0, checkm2="checkm2", database="",
                 pilot=False, min_completeness=0, max_contamination=100):
    """Fresh-run experiment. Pilot stops before expensive CheckM2 prediction."""
    if threads < 1 or min_size < 1 or keep < 1 or not 0 < threshold <= 1:
        raise ValueError("Invalid ensemble configuration")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "binferno_res.tsv").exists() or ((output / "res_bins").exists() and any((output / "res_bins").iterdir())):
        raise ValueError("Use a fresh output directory for ensemble postprocessing")
    if use_galah and shutil.which(galah) is None:
        raise ValueError(f"Galah executable not found: {galah}")
    if not pilot:
        if shutil.which(checkm2) is None:
            raise ValueError(f"CheckM2 executable not found: {checkm2}")
        db = Path(database or os.environ.get("CHECKM2DB", "")).expanduser().resolve()
        if not db.is_file() or db.suffix != ".dmnd":
            raise ValueError("CheckM2 database must be a .dmnd file")
    work = output / "ensemble"
    work.mkdir()
    metrics = {}
    def record(stage, pool, start):
        metrics[stage] = {"bins": len(pool), "bases": sum(sum(lengths[c] for c in cs)
                          for cs in pool), "seconds": time.perf_counter()-start}
        (work / "stages.json").write_text(json.dumps(metrics, indent=2))
        logger.info(f"{stage}: {metrics[stage]}")
    start = time.perf_counter()
    lengths = {}
    for c, seq in _iter_fasta(str(assembly)):
        if c in lengths or not seq:
            raise ValueError(f"Duplicate or empty assembly contig: {c}")
        lengths[c] = len(seq)
    bins, _ = read_cluster_contigs(result.clusters)
    # DBSCAN noise is not a biological bin.
    for method in bins:
        bins[method].pop("-1", None)
    unique, assignments = candidate_index(bins)
    if not unique:
        raise ValueError("No candidates")
    record("exact", unique, start)
    with (work / "provenance.tsv").open("w") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["method", "cluster_id", "candidate"])
        for method, mapping in assignments.items():
            writer.writerows((method, label, n) for label,n in mapping.items())
    start = time.perf_counter()
    unique = {cs:n for cs,n in unique.items() if sum(lengths[c] for c in cs) >= min_size}
    record("size_filter", unique, start)
    start = time.perf_counter()
    unique, groups = membership_screen(unique, lengths, threshold, keep)
    (work / "membership_groups.json").write_text(json.dumps(groups))
    record("membership", unique, start)
    if not unique:
        raise ValueError("No candidates survive minimum size")
    ani_groups = None
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONNOUSERSITE"] = "1"
    if use_galah or not pilot:
        start = time.perf_counter()
        inputs = work / "candidates"
        inputs.mkdir()
        write_candidates(assembly, unique, inputs)
        record("fasta", unique, start)
    if use_galah:
        start = time.perf_counter()
        paths = work / "genomes.txt"
        paths.write_text("".join(str(inputs / (n+".fa"))+"\n" for n in sorted(unique.values())))
        definition = work / "galah_clusters.tsv"
        subprocess.run([galah, "cluster", "--genome-fasta-list", str(paths),
                        "--ani", str(ani), "--min-aligned-fraction", str(af),
                        "--both-min-aligned-fraction", "--threads", str(threads),
                        "--output-cluster-definition", str(definition)], check=True, env=env)
        ani_groups = parse_galah(definition, set(unique.values()), keep)
        sizes = {n:sum(lengths[c] for c in cs) for cs,n in unique.items()}
        retained = set()
        for rep, members in ani_groups.items():
            retained.add(rep)
            retained.update(sorted((n for n in members if n != rep),
                                   key=lambda n:(-sizes[n],n))[:keep-1])
        unique = {cs:n for cs,n in unique.items() if n in retained}
        record("galah", unique, start)
    with (work / "retained_membership.tsv").open("w") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["candidate","contig_id"])
        for cs,n in unique.items():
            writer.writerows((n,c) for c in cs)
    if pilot:
        return
    start = time.perf_counter()
    db = Path(database or os.environ.get("CHECKM2DB","")).expanduser().resolve()
    if not db.is_file() or db.suffix != ".dmnd":
        raise ValueError("CheckM2 database must be a .dmnd file")
    qa_input = work / "qa_input"
    qa_input.mkdir()
    for n in unique.values():
        (qa_input / (n+".fa")).symlink_to(inputs / (n+".fa"))
    prediction = work / "prediction"
    subprocess.run([checkm2, "predict", "--input", str(qa_input),
                    "--output-directory", str(prediction), "--threads", str(threads),
                    "--extension", "fa", "--database_path", str(db)], check=True, env=env)
    expected = set(unique.values())
    empty = {n for n in expected if (prediction/"protein_files"/(n+".faa")).is_file()
             and (prediction/"protein_files"/(n+".faa")).stat().st_size == 0}
    scores = read_quality_report(prediction/"quality_report.tsv", expected, empty)
    record("checkm2", unique, start)
    start = time.perf_counter()
    selected = select_nonoverlapping(unique, scores, min_completeness, max_contamination, ani_groups)
    chosen = set(selected)
    final = output / "res_bins"
    final.mkdir(exist_ok=True)
    if any(final.iterdir()):
        raise ValueError(f"Final bin directory is not empty: {final}")
    with (output/"binferno_res.tsv").open("w") as f, (work/"selection.tsv").open("w") as q:
        writer = csv.writer(q, delimiter="\t")
        writer.writerow(["Name","Completeness","Contamination","status"])
        for cs,n in unique.items():
            writer.writerow([n,*scores.get(n,("","")), "selected" if n in chosen else
                             ("not_selected" if n in scores else "empty_protein")])
            if n in chosen:
                shutil.copy2(inputs/(n+".fa"), final/(n+".fa"))
                for c in cs:
                    f.write(f"{c}\t{n}\n")
    record("selected", {cs:n for cs,n in unique.items() if n in chosen}, start)
