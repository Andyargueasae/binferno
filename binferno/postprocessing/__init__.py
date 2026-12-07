from __future__ import annotations

from pathlib import Path

import loguru
from pydantic import Field
from typing import Tuple, Dict

from .base import BasePostprocessor
from .checkm2_quality import evaluate_candidates
from ..clustering.base import ClusterResult
from .writer_utils import (
    estimate_bins_quality_nobins,
    estimate_bins_quality_nobins_pltd,
    filter_small_bins,
    GenomeProfiler,
)


class BinfernoPostprocessor(BasePostprocessor):
    checkm2_database: str = Field(default="", description="CheckM2 DIAMOND .dmnd file; defaults to CHECKM2DB.")
    checkm2_executable: str = Field(default="checkm2", description="CheckM2 executable, optionally in a separate conda environment.")
    reuse_checkm2_profile: bool = Field(default=True, description="Reuse a validated CheckM2 candidate report.")
    checkm_database: Path = Field(default="", description="Legacy CheckM database for plastid mode only")
    reuse_checkm_profile: bool = Field(
        default=True,
        description="Reuse matching, successfully completed CheckM profiling steps.",
    )
    write_checkm_quality_reports: bool = Field(
        default=True,
        description="Write CheckM QA summary reports; disable to run only marker QA needed for selection.",
    )
    minbin_size: int = Field(
        default=200_000,
        description="Minimum bin size for filtering contigs before clustering.",
    )

    class Config:
        arbitrary_types_allowed = True

    def __call__(
        self,
        contigs: Path,
        cluster_result: ClusterResult,
        output_path: Path,
        num_threads: int = 5,
        logger: loguru._logger.Logger = None,
        plastid: bool = False,
    ) -> None:

        checkm_database = self.checkm_database

        if output_path is None:
            raise ValueError("output_path is required")
        if contigs is None:
            raise ValueError("contigs is required")

        output_path = Path(output_path)
        cluster_res_dir = output_path / "cluster_res"
        unitem_profile_dir = cluster_res_dir / "unitem_profile"

        if not plastid:
            cluster_res_dir.mkdir(parents=True, exist_ok=True)
            best_method = evaluate_candidates(
                contigs, cluster_result, cluster_res_dir, self.checkm2_database,
                num_threads, logger, self.checkm2_executable, self.reuse_checkm2_profile,
            )
            logger.info(f"Final result:\t{cluster_res_dir / best_method}")
            filter_small_bins(logger, str(contigs), str(cluster_res_dir / best_method),
                              str(output_path), minbinsize=self.minbin_size)
            return

        n_genome = cluster_result.n_genome

        logger.info(f"Seed_num:\t{n_genome}")
        logger.info(f"Run unitem profile:\t{n_genome}")

        res_name = f"weight_seed_kmeans_k_{n_genome}_result.tsv"

        # Dict[str, Tuple[str, str]]: res_name -> (bin_path, suffix)
        bin_dirs: Dict[str, Tuple[str, str]] = {
            res_name: (str(cluster_res_dir / f"{res_name}_bins"), "fa")
        }

        unitem_profile_dir.mkdir(parents=True, exist_ok=True)

        profile = GenomeProfiler(cpus=num_threads, logger=logger)
        profile.profile_setup(checkm_database)

        if plastid:
            profile.run_pltd(
                bin_dirs,
                str(unitem_profile_dir),
                skip_existing=self.reuse_checkm_profile,
                quality_reports=self.write_checkm_quality_reports,
            )
        else:
            profile.run(
                bin_dirs,
                str(unitem_profile_dir),
                skip_existing=self.reuse_checkm_profile,
                quality_reports=self.write_checkm_quality_reports,
            )  # make sure that kmeans bins should be there.

        bac_mg_table = (
            unitem_profile_dir
            / "binning_methods"
            / res_name
            / "checkm_bac"
            / "marker_gene_table.tsv"
        )
        ar_mg_table = (
            unitem_profile_dir
            / "binning_methods"
            / res_name
            / "checkm_ar"
            / "marker_gene_table.tsv"
        )
        pltd_mg_table = (
            unitem_profile_dir
            / "binning_methods"
            / res_name
            / "checkm_pltd"
            / "marker_gene_table.tsv"
        )

        if plastid:
            best_method = estimate_bins_quality_nobins_pltd(
                pltd_mg_table=str(pltd_mg_table),
                res_path=cluster_res_dir,
                cluster_result=cluster_result,
            )
        else:
            best_method = estimate_bins_quality_nobins(
                bac_mg_table=str(bac_mg_table),
                ar_mg_table=str(ar_mg_table),
                res_path=cluster_res_dir,
                cluster_result=cluster_result,
            )

        logger.info(f"Final result:\t{cluster_res_dir / best_method}")

        filter_small_bins(
            logger,
            str(contigs),
            str(cluster_res_dir / best_method),
            str(output_path),
            minbinsize=self.minbin_size,
        )
        return
