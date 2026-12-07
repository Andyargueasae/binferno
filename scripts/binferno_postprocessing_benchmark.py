
#!/usr/bin/env python3

import argparse
import hashlib
import json
import pickle
import shutil
import time
from pathlib import Path

from loguru import logger

import binferno.postprocessing as postprocessing
from binferno.postprocessing import BinfernoPostprocessor

def prepare_inputs(args):
    """Prepare identical clustering inputs for both backends."""

    output = args.output.resolve()
    source = args.cluster_dir.resolve()

    output.mkdir(parents=True, exist_ok=True)

    cluster_dir = output / "cluster_res"
    cluster_dir.mkdir(exist_ok=False)

    pkl = source / "cluster_results.pkl"

    # Load trusted Binferno clustering results.
    with pkl.open("rb") as handle:
        result = pickle.load(handle)

    if not result.clusters:
        raise ValueError("ClusterResult contains no candidates")

    # ========================================================
    # Normalise candidate keys to basenames.
    # ========================================================

    normalised_clusters = {}
    candidate_mapping = {}

    for original_name, df in result.clusters.items():

        name = Path(original_name).name

        if not name or name in {".", ".."}:
            raise ValueError(
                f"Invalid candidate name: {original_name}"
            )

        if name in normalised_clusters:
            raise ValueError(
                f"Duplicate candidate basename: {name}"
            )

        # Validate required DataFrame columns.
        required_columns = {"contig_id", "cluster_id"}

        if not required_columns.issubset(df.columns):
            raise ValueError(
                f"Missing required columns in {original_name}"
            )

        normalised_clusters[name] = df

        candidate_mapping[str(original_name)] = name

        # Write candidate assignment to benchmark directory.
        df[["contig_id", "cluster_id"]].to_csv(
            cluster_dir / name,
            sep="\t",
            index=False,
            header=False,
        )

    # IMPORTANT:
    # Update the ClusterResult object itself.
    result.clusters = normalised_clusters

    logger.info(
        f"Prepared {len(result.clusters)} clustering candidates"
    )

    # ========================================================
    # Prepare seed K-means bins required by CheckM.
    # ========================================================

    seed_name = (
        f"weight_seed_kmeans_k_{result.n_genome}"
        "_result.tsv_bins"
    )

    seed_source = source / seed_name

    if args.backend == "checkm":

        if not seed_source.is_dir():
            raise FileNotFoundError(
                f"Missing original seed bins: {seed_source}"
            )

        seed_fastas = list(seed_source.glob("*.fa"))

        if not seed_fastas:
            raise ValueError(
                f"No seed FASTA bins found in {seed_source}"
            )

        (cluster_dir / seed_name).symlink_to(
            seed_source,
            target_is_directory=True,
        )

        logger.info(
            f"Linked {len(seed_fastas)} original seed bins"
        )

    # ========================================================
    # Save normalised ClusterResult.
    # Do NOT copy the original pickle directly.
    # ========================================================

    with (cluster_dir / "cluster_results.pkl").open("wb") as f:
        pickle.dump(
            result,
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    # Record original candidate names for reproducibility.
    (output / "candidate_name_mapping.json").write_text(
        json.dumps(candidate_mapping, indent=2)
    )

    # ========================================================
    # Metadata and input checksum.
    # ========================================================

    digest = hashlib.sha256()

    with pkl.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(block)

    metadata = {
        "backend": args.backend,
        "source_module": str(postprocessing.__file__),
        "clustering_input": str(pkl),
        "clustering_sha256": digest.hexdigest(),
        "n_seed_genomes": result.n_genome,
        "n_candidates": len(result.clusters),
        "assembly": str(args.contigs.resolve()),
        "minbin_size": args.minbin_size,
        "threads": args.threads,
        "normalised_candidate_names": True,
    }

    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    return result

def run_postprocessing(args):

    output = args.output.resolve()

    logger.add(output / "postprocessing.log")

    with (output / "cluster_res/cluster_results.pkl").open("rb") as f:
        result = pickle.load(f)

    if args.backend == "checkm":

        processor = BinfernoPostprocessor(
            checkm_database=Path(args.checkm_db),
            reuse_checkm_profile=False,
            write_checkm_quality_reports=True,
            minbin_size=args.minbin_size,
        )

    else:

        processor = BinfernoPostprocessor(
            checkm2_database=args.checkm2_db,
            checkm2_executable=args.checkm2_executable,
            reuse_checkm2_profile=False,
            minbin_size=args.minbin_size,
        )

    start = time.perf_counter()

    # Directly invoke the original postprocessing API.
    processor(
        contigs=args.contigs.resolve(),
        cluster_result=result,
        output_path=output,
        num_threads=args.threads,
        logger=logger,
        plastid=False,
    )

    elapsed = time.perf_counter() - start

    final_bins = list((output / "res_bins").glob("*.fa"))

    assignment = output / "binferno_res.tsv"

    if not assignment.is_file():
        raise RuntimeError("Final bin assignment TSV is missing")

    summary = {
        "backend": args.backend,
        "postprocessing_walltime_s": elapsed,
        "postprocessing_walltime_min": elapsed / 60,
        "n_clustering_candidates": len(result.clusters),
        "n_final_bins": len(final_bins),
        "final_bins_bytes": sum(
            p.stat().st_size for p in final_bins
        ),
    }

    (output / "postprocessing_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    logger.info(summary)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--backend",
        choices=["checkm", "checkm2"],
        required=True,
    )

    parser.add_argument(
        "--stage",
        choices=["prepare", "run"],
        required=True,
    )

    parser.add_argument("--contigs", type=Path, required=True)
    parser.add_argument("--cluster-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    parser.add_argument("--checkm-db", default="")
    parser.add_argument("--checkm2-db", default="")
    parser.add_argument("--checkm2-executable", default="checkm2")

    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--minbin-size", type=int, default=200000)

    args = parser.parse_args()

    if args.stage == "prepare":
        prepare_inputs(args)

    else:
        run_postprocessing(args)


if __name__ == "__main__":
    main()
