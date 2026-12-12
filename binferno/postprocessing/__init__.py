"""Binette-first experimental postprocessing; CheckM remains an optional legacy backend."""
from collections import defaultdict
import csv
import gzip
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Literal

from loguru import logger as default_logger
from pydantic import Field
from .base import BasePostprocessor
from ..clustering.base import ClusterResult


def fasta_records(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    name, parts = None, []
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(parts)
                name, parts = line[1:].split()[0], []
            elif name is not None:
                parts.append(line.strip())
        if name is not None:
            yield name, "".join(parts)


def export_partitions(result, folder):
    """Export each partition separately, excluding noise and exact duplicate partitions."""
    folder.mkdir(parents=True, exist_ok=True)
    paths, signatures = [], set()
    for _, frame in sorted(result.clusters.items()):
        if not {"contig_id", "cluster_id"} <= set(frame.columns):
            raise ValueError("Missing clustering columns")
        groups, used = defaultdict(list), set()
        for contig, label in frame[["contig_id", "cluster_id"]].itertuples(index=False, name=None):
            c, b = str(contig), str(label)
            if b in {"-1", "-1.0"}:
                continue
            if not c or any(x in c for x in "\t\r\n") or c in used:
                raise ValueError(f"Invalid or duplicate contig in partition: {c}")
            used.add(c)
            groups[b].append(c)
        signature = tuple(sorted(tuple(sorted(cs)) for cs in groups.values()))
        if not signature or signature in signatures:
            continue
        signatures.add(signature)
        path = folder / f"partition_{len(paths):05d}.tsv"
        with path.open("w") as handle:
            for i, cs in enumerate(signature):
                for c in cs:
                    handle.write(f"{c}\tbin_{i}\n")
        paths.append(path)
    if not paths:
        raise ValueError("No nonempty clustering partitions")
    return paths


def publish_bins(assembly, source, output, min_size):
    """Validate assignments and write consistent FASTA names and mapping."""
    mapping = {}
    with source.open() as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) != 2:
                raise ValueError("Invalid Binette assignment row")
            c, b = row
            if c in mapping or not c or not b or Path(b).name != b or b in {".", ".."}:
                raise ValueError(f"Invalid or duplicate assignment: {row}")
            mapping[c] = b
    lengths, sizes = {}, defaultdict(int)
    for c, seq in fasta_records(assembly):
        if c in mapping:
            if c in lengths or not seq:
                raise ValueError(f"Duplicate or empty contig: {c}")
            lengths[c] = len(seq)
            sizes[mapping[c]] += len(seq)
    if lengths.keys() != mapping.keys():
        raise ValueError("Binette output contains contigs absent from assembly")
    keep = {b for b, n in sizes.items() if n >= min_size}
    output.mkdir(parents=True, exist_ok=True)
    final = output / "res_bins"
    if final.exists() and any(final.iterdir()):
        raise ValueError("Final bin directory must be empty")
    if (output / "binferno_res.tsv").exists():
        raise ValueError("Final mapping already exists")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        tmp = Path(tmp)
        bins = tmp / "res_bins"
        bins.mkdir()
        with (tmp / "binferno_res.tsv").open("w") as table:
            for c, seq in fasta_records(assembly):
                b = mapping.get(c)
                if b in keep:
                    with (bins / (b + ".fa")).open("a") as handle:
                        handle.write(f">{c}\n{seq}\n")
                    table.write(f"{c}\t{b}\n")
        if final.exists():
            final.rmdir()
        bins.rename(final)
        (tmp / "binferno_res.tsv").rename(output / "binferno_res.tsv")


class BinfernoPostprocessor(BasePostprocessor):
    backend: Literal["binette", "checkm"] = "binette"
    binette_executable: str = "binette"
    binette_conda_env: str = Field(default="", description="Optional absolute Conda environment prefix")
    checkm2_database: str = Field(default="", description="CheckM2 DIAMOND .dmnd database")
    minbin_size: int = Field(default=200000, gt=0)
    binette_max_length: int = Field(default=10000000, gt=0)
    binette_min_completeness: float = Field(default=40, ge=0, le=100)
    binette_max_contamination: float = Field(default=10, ge=0)
    binette_contamination_weight: float = Field(default=2, ge=0)
    binette_low_mem: bool = False
    checkm_database: Path = Field(default=Path(""))
    reuse_checkm_profile: bool = True
    write_checkm_quality_reports: bool = True

    def __call__(self, contigs: Path, cluster_result: ClusterResult, output_path: Path,
                 num_threads: int = 5, logger=None, plastid: bool = False):
        logger = logger or default_logger
        if contigs is None or output_path is None or num_threads < 1:
            raise ValueError("Assembly, output directory and positive threads are required")
        if self.backend == "checkm":
            from .legacy_checkm import LegacyCheckMPostprocessor
            return LegacyCheckMPostprocessor(
                checkm_database=self.checkm_database, minbin_size=self.minbin_size,
                reuse_checkm_profile=self.reuse_checkm_profile,
                write_checkm_quality_reports=self.write_checkm_quality_reports,
            )(contigs, cluster_result, output_path, num_threads, logger, plastid)
        if plastid:
            raise ValueError("Binette/CheckM2 is not validated for plastids; use --postprocessor.backend checkm with the legacy extra")
        assembly = Path(contigs).resolve()
        database = Path(self.checkm2_database or os.environ.get("CHECKM2DB", "")).expanduser().resolve()
        if not assembly.is_file() or not database.is_file() or database.suffix != ".dmnd":
            raise ValueError("Provide an existing assembly and CheckM2 .dmnd database")
        if self.binette_max_length < self.minbin_size:
            raise ValueError("Maximum length is below minimum bin size")
        output = Path(output_path).resolve()
        output.mkdir(parents=True, exist_ok=True)
        # Fresh run prevents silently reusing annotations for changed partitions.
        work = Path(tempfile.mkdtemp(prefix="binette-", dir=output))
        tables = export_partitions(cluster_result, work / "partitions")
        prefix = []
        if self.binette_conda_env:
            env_path = Path(self.binette_conda_env).expanduser().resolve()
            if not (env_path / "conda-meta").is_dir():
                raise ValueError(f"Invalid Conda environment: {env_path}")
            conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
            if not conda:
                raise RuntimeError("conda executable not found")
            prefix = [conda, "run", "--no-capture-output", "-p", str(env_path)]
        elif not shutil.which(self.binette_executable):
            raise RuntimeError("Binette executable not found; configure binette-conda-env")
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env.update(CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1")
        result = work / "results"
        cmd = prefix + [self.binette_executable, "--contig2bin_tables", *map(str, tables),
                        "--contigs", str(assembly), "--checkm2_db", str(database),
                        "--threads", str(num_threads), "--min_length", str(self.minbin_size),
                        "--max_length", str(self.binette_max_length),
                        "--min_completeness", str(self.binette_min_completeness),
                        "--max_contamination", str(self.binette_max_contamination),
                        "--contamination_weight", str(self.binette_contamination_weight),
                        "--outdir", str(result), "--no-write-fasta-bins"]
        if self.binette_low_mem:
            cmd.append("--low_mem")
        logger.info(f"Binette: {len(tables)} distinct partitions; work directory {work}")
        subprocess.run(cmd, check=True, env=env)
        if not (result / "final_bins_quality_reports.tsv").is_file():
            raise RuntimeError("Missing Binette quality report")
        publish_bins(assembly, result / "final_contig_to_bin.tsv", output, self.minbin_size)
