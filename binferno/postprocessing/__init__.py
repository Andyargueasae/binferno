from __future__ import annotations

from pathlib import Path

import loguru
from pydantic import Field
from typing import Tuple, Dict, Literal

from .base import BasePostprocessor
from ..clustering.base import ClusterResult
from .writer_utils import (
    estimate_bins_quality_nobins,
    estimate_bins_quality_nobins_pltd,
    filter_small_bins,
    GenomeProfiler,
)


class BinfernoPostprocessor(BasePostprocessor):
    backend: Literal["checkm", "membership", "membership-galah"] = "checkm"
    membership_threshold: float = Field(default=0.95, gt=0, le=1)
    ensemble_keep: int = Field(default=2, ge=1)
    galah_executable: str = "galah"
    galah_ani: float = Field(default=99.9, gt=0, le=100)
    galah_af: float = Field(default=90.0, gt=0, le=100)
    checkm2_executable: str = "checkm2"
    checkm2_database: str = ""
    ensemble_min_completeness: float = Field(default=0, ge=0, le=100)
    ensemble_max_contamination: float = Field(default=100, ge=0)
    checkm_database: Path = Field(default="", description="Path to CheckM database")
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

        if self.backend != "checkm":
            if plastid:
                raise ValueError("CheckM2 ensemble is not supported for plastid mode")
            from .ensemble import run_ensemble
            return run_ensemble(
                contigs, cluster_result, output_path, logger, num_threads,
                self.minbin_size, self.membership_threshold, self.ensemble_keep,
                self.backend == "membership-galah", self.galah_executable,
                self.galah_ani, self.galah_af, self.checkm2_executable,
                self.checkm2_database, min_completeness=self.ensemble_min_completeness,
                max_contamination=self.ensemble_max_contamination,
            )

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
