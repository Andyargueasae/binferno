"""Batch CheckM2 evaluation of unique candidate bins."""
from collections import defaultdict, OrderedDict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from .profile_cache import file_digest, read_state, write_state
from .writer_utils import (
    _iter_fasta, read_cluster_contigs, summarize_method_quality,
    savecontigs_with_high_bin_quality, write_estimated_bin_quality,
)


def read_quality_report(path, expected):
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
    if set(scores) != set(expected):
        raise ValueError(f"Missing CheckM2 scores for {set(expected) - set(scores)}")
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


def evaluate_candidates(assembly, cluster_result, res_path, database, threads,
                        logger, executable="checkm2", reuse=True):
    if threads < 1:
        raise ValueError("CheckM2 threads must be positive")
    exe = shutil.which(str(executable))
    if exe is None:
        raise RuntimeError("CheckM2 not found; install it in a separate conda environment")
    exe = str(Path(exe).absolute())
    env = dict(os.environ)
    env["PATH"] = str(Path(exe).parent) + os.pathsep + env.get("PATH", "")
    database = Path(database or env.get("CHECKM2DB", "")).expanduser().resolve()
    if not database.is_file() or database.suffix != ".dmnd":
        raise ValueError("Set --postprocessor.checkm2-database to the downloaded .dmnd file")
    bins, _ = read_cluster_contigs(cluster_result.clusters)
    if not bins:
        raise ValueError("No candidate clusterings")
    unique, assignments = candidate_index(bins)
    expected = set(unique.values())
    work = Path(res_path) / "checkm2_profile"
    work.mkdir(parents=True, exist_ok=True)
    report = work / "quality_report.tsv"
    state_path = work / "profile_state.json"
    stat = database.stat()
    version = subprocess.run([exe, "--version"], env=env, check=True,
                             capture_output=True, text=True)
    signature = hashlib.sha256(json.dumps({
        "schema": 1, "assembly": file_digest(assembly),
        "candidates": list(unique.items()),
        "database": [str(database), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns],
        "tool": [exe, file_digest(exe), version.stdout, version.stderr],
    }, sort_keys=True).encode()).hexdigest()
    state = read_state(state_path)
    scores = None
    if reuse and state.get("signature") == signature and report.is_file():
        try:
            if state.get("report_digest") == file_digest(report):
                scores = read_quality_report(report, expected)
        except (OSError, ValueError, TypeError):
            pass
    if scores is None:
        logger.info(f"CheckM2: evaluating {len(unique)} unique candidate bins")
        with tempfile.TemporaryDirectory(prefix="predict-", dir=work) as tmp:
            root = Path(tmp)
            inputs = root / "bins"
            inputs.mkdir()
            write_candidates(assembly, unique, inputs)
            cmd = [exe, "predict", "--input", str(inputs), "--output-directory",
                   str(root / "prediction"), "--threads", str(threads),
                   "--extension", "fa", "--database_path", str(database)]
            subprocess.run(cmd, check=True, env=env)
            generated = root / "prediction" / "quality_report.tsv"
            scores = read_quality_report(generated, expected)
            shutil.copy2(generated, work / "quality_report.tmp")
            (work / "quality_report.tmp").replace(report)
            write_state(state_path, {"signature": signature, "report_digest": file_digest(report)})
    else:
        logger.info("Reusing validated CheckM2 report")
    quality = {method: {label: scores[name] for label, name in mapping.items()}
               for method, mapping in assignments.items()}
    with open(work / "candidate_mapping.tsv", "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["method", "cluster_id", "Name", "Completeness", "Contamination"])
        for method, mapping in assignments.items():
            for label, name in mapping.items():
                writer.writerow([method, label, name, *scores[name]])
    stats, best = summarize_method_quality(bins, sorted(bins), quality)
    savecontigs_with_high_bin_quality(bins, best, quality, res_path)
    write_estimated_bin_quality(stats, Path(res_path) / "estimate_res.txt")
    return best
