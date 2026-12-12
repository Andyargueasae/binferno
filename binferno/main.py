import argparse
from pathlib import Path

import tyro
from loguru import logger
from typing_extensions import Annotated

from binferno import __version__
from binferno.cache import (
    atomic_pickle, cache_key, config_identity, file_identity, frame_identity,
    load_stage, save_stage,
)

from binferno.training import BinfernoTrainer
from binferno.clustering import BinfernoClustering
from binferno.postprocessing import BinfernoPostprocessor
from binferno.features import BinfernoFeatureBuilder
from binferno.reducer import BinfernoReducer


def binferno(
    contigs: Annotated[
        Path,
        tyro.conf.arg(
            name="contigs",
            metavar="CONTIGS",
            help="Path to the input contigs in fasta format.",
        ),
    ],
    bam_dir: Annotated[
        Path,
        tyro.conf.arg(
            name="bam_dir",
            metavar="BAM_DIR",
            help="Path to the input directory of BAM files, must be paired with contigs. Used for calculating coverage mean and std.",
        ),
    ],
    output_dir: Annotated[
        Path,
        tyro.conf.arg(
            name="output_dir",
            metavar="OUTPUT_DIR",
            help="Path to the output directory to store all results, including intermediate results and final bins.",
        ),
    ],
    features: BinfernoFeatureBuilder,
    training: BinfernoTrainer,
    clustering: BinfernoClustering,
    postprocessor: BinfernoPostprocessor,
    reducer: BinfernoReducer,
    threads: Annotated[
        int,
        tyro.conf.arg(
            name="threads",
            metavar="THREADS",
            help="Number of threads to use for parallel processing.",
        ),
    ] = 4,
    train_only: Annotated[
        bool,
        tyro.conf.arg(
            name="train_only",
            metavar="TRAIN_ONLY",
            help="True: only run training, False: full process.",
        ),
    ] = False,
    postprocess_only: Annotated[
        bool,
        tyro.conf.arg(
            name="postprocess_only",
            help="Finish postprocessing from OUTPUT_DIR/cluster_res/cluster_results.pkl, skipping all earlier stages.",
        ),
    ] = False,
) -> None:

    if train_only and postprocess_only:
        raise ValueError("--train-only and --postprocess-only cannot be used together.")

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.add(f"{output_dir}/binferno.log", rotation="1 MB", retention="10 days")

    def archive_final_outputs():
        import tempfile
        paths = [p for p in (output_dir / "res_bins", output_dir / "binferno_res.tsv")
                 if p.exists()]
        if not paths:
            return
        archive_root = output_dir / ".resume"
        archive_root.mkdir(exist_ok=True)
        archive = Path(tempfile.mkdtemp(prefix="previous-postprocessing-", dir=archive_root))
        for path in paths:
            path.rename(archive / path.name)
        logger.info(f"Preserved previous final outputs in {archive}.")

    if postprocess_only:
        import pickle
        from binferno.clustering.base import ClusterResult

        result_path = output_dir / "cluster_res" / "cluster_results.pkl"
        if not result_path.is_file():
            raise FileNotFoundError(f"Postprocessing requires existing clustering results: {result_path}")
        with result_path.open("rb") as handle:
            cluster_result = pickle.load(handle)
        if not isinstance(cluster_result, ClusterResult) or not cluster_result.clusters:
            raise ValueError(f"No valid clustering candidates in {result_path}")
        logger.info(f"Finishing postprocessing from {result_path}.")
        archive_final_outputs()
        (output_dir / ".resume" / "postprocessing.pkl").unlink(missing_ok=True)
        (output_dir / "res_bins").mkdir(parents=True, exist_ok=True)
        postprocessor(
            contigs=contigs,
            cluster_result=cluster_result,
            num_threads=threads,
            output_path=output_dir,
            plastid=clustering.plastid,
            logger=logger,
        )
        logger.info("Binferno postprocessing completed successfully.")
        return

    embeddings = training(
        contigs=contigs,
        bam=bam_dir,
        output_dir=output_dir,
        features=features,
        threads=threads,
        logger=logger,
    )

    if train_only:
        logger.info("Training completed; skipping clustering and results generation.")
        return

    resume_dir = output_dir / ".resume"
    reduction_key = cache_key("reduction-v1", frame_identity(embeddings), config_identity(reducer))
    reduced = load_stage(resume_dir / "reduction.pkl", reduction_key, logger)
    if reduced is None:
        logger.info("Starting dimension reduction before clustering.")
        reduced = reducer(data=embeddings, logger=logger, threads=threads)
        save_stage(resume_dir / "reduction.pkl", reduction_key, reduced)
    else:
        logger.info("Reusing completed dimension reduction.")
    embeddings = reduced

    taxonomy = None
    if (
        clustering.cluster_method.value == "leiden"
        and features.use_taxonomy
        and clustering.leiden.taxonomy_edge_factor < 1.0
        and training.use_barlowtwins # currently, we only apply taxonomy to barlow twins branch.
    ):
        taxonomy, _ = features.taxonomy(contigs=contigs, logger=logger)

    cluster_output_dir = output_dir / "cluster_res"
    cluster_output_dir.mkdir(parents=True, exist_ok=True)
    cluster_key = cache_key(
        "clustering-v1", file_identity(contigs), frame_identity(embeddings),
        config_identity(clustering),
        frame_identity(taxonomy) if taxonomy is not None else None,
    )
    # Sweep TSV names do not encode all clustering options. Preserve an old
    # run separately when its inputs change, so Leiden cannot adopt stale TSVs.
    input_record = resume_dir / "clustering-inputs.txt"
    if input_record.is_file() and input_record.read_text() != cluster_key:
        import tempfile

        archive = Path(tempfile.mkdtemp(prefix="previous-run-", dir=resume_dir))
        for path in (cluster_output_dir, output_dir / "res_bins", output_dir / "binferno_res.tsv"):
            if path.exists():
                path.rename(archive / path.name)
        cluster_output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Clustering inputs changed; preserved previous results in {archive}.")
    input_record.write_text(cluster_key)

    cluster_cache = resume_dir / "clustering.pkl"
    cluster_result = load_stage(cluster_cache, cluster_key, logger)
    cached_cluster = cluster_result is not None
    legacy_path = cluster_output_dir / "cluster_results.pkl"
    if cluster_result is None and not cluster_cache.exists() and legacy_path.is_file():
        # Old releases wrote this only after clustering returned successfully.
        # No configuration was recorded, so adoption assumes the same job options.
        import pickle
        from binferno.clustering.base import ClusterResult

        try:
            with legacy_path.open("rb") as handle:
                candidate = pickle.load(handle)
            if isinstance(candidate, ClusterResult):
                cluster_result = candidate
                logger.warning(
                    "Reusing legacy cluster_results.pkl, assuming the same inputs "
                    "and clustering options as the original run."
                )
        except (OSError, EOFError, pickle.UnpicklingError, ValueError, TypeError):
            logger.warning("Ignoring incomplete legacy clustering result.")

    if cluster_result is None:
        logger.info("Starting clustering and writing MAGs.")
        cluster_result = clustering(
            contigs=contigs,
            embeddings=embeddings,
            taxonomy=taxonomy,
            output_path=cluster_output_dir,
            threads=threads,
            logger=logger,
        )
        atomic_pickle(legacy_path, cluster_result)
        # A new clustering result always requires postprocessing again.
        (resume_dir / "postprocessing.pkl").unlink(missing_ok=True)
    else:
        logger.info("Reusing completed clustering.")
    if not cached_cluster:
        # Record clustering's files before postprocessing adds its own reports.
        artifacts = [p for p in cluster_output_dir.iterdir() if p.is_file()]
        artifacts += [
            p for d in cluster_output_dir.glob("*_bins")
            for p in d.iterdir() if p.is_file()
        ]
        save_stage(cluster_cache, cluster_key, cluster_result, artifacts)

    # Run Output results generation
    logger.info("Start writing results.")
    results_output_dir = output_dir / "res_bins"
    results_output_dir.mkdir(parents=True, exist_ok=True)

    post_key = cache_key("postprocessing-v1", cluster_key, config_identity(postprocessor))
    if getattr(postprocessor, "backend", None) != "binette" and load_stage(resume_dir / "postprocessing.pkl", post_key, logger):
        logger.info("Reusing completed postprocessing. Binferno pipeline already completed successfully.")
        return

    archive_final_outputs()
    results_output_dir.mkdir(parents=True, exist_ok=True)
    postprocessor(
        contigs=contigs,
        cluster_result=cluster_result,
        num_threads=threads,
        output_path=output_dir,
        plastid=clustering.plastid,
        logger=logger,
    )

    final_outputs = list(results_output_dir.glob("*"))
    final_outputs.append(output_dir / "binferno_res.tsv")
    if all(p.is_file() for p in final_outputs):
        save_stage(resume_dir / "postprocessing.pkl", post_key, True, final_outputs)

    logger.info("Binferno pipeline completed successfully.")
    return


def main():
    # Handle --version before Tyro validates the required pipeline arguments.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--version", action="version", version=f"binferno {__version__}")
    parser.parse_known_args()
    tyro.cli(
        binferno,
        description="Metagenomic binning pipeline. Use --version to print the installed version and exit.",
    )


if __name__ == "__main__":
    main()
