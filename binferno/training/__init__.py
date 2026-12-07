from pathlib import Path
from pydantic import Field
from loguru._logger import Logger
import pandas as pd
import torch
import torch.nn.functional as F

from .barlowtwins import BarlowTwinsTrainer
from .simclr import SimCLRTrainer
from .base import BaseTrainer
from ..features import BinfernoFeatureBuilder
from .config import CommonTrainingConfig, SCGConfig
from .esmc import ESMCConfig


class BinfernoTrainer(BaseTrainer):
    common: CommonTrainingConfig = Field(default_factory=CommonTrainingConfig)
    scg: SCGConfig = Field(default_factory=SCGConfig)
    esmc: ESMCConfig = Field(default_factory=ESMCConfig)
    simclr: SimCLRTrainer
    use_simclr: bool = Field(
        default=False,
        description="Whether to use SimCLR for training. If False, only Barlow Twins will be used for training.",
    )
    barlowtwins: BarlowTwinsTrainer
    use_barlowtwins: bool = Field(
        default=False,
        description="Whether to use Barlow Twins for training. If False, only SimCLR will be used for training.",
    )
    concat: bool = Field(
        default=True,
        description="Whether to concatenate the embeddings from SimCLR and Barlow Twins. If False, the embeddings are added and normalized.",
    )

    def __call__(
        self,
        contigs: Path,
        bam: Path,
        output_dir: Path,
        features: BinfernoFeatureBuilder = None,
        threads: int = 4,
        logger: Logger = None,
        **kwargs,
    ) -> pd.DataFrame:
        """
        The step incorporates both augmentation-data generation and training.
        Args:
            contigs: path to the input contigs in fasta format.
            bam: path to the input bam file directory.
            temperature: temperature parameter for contrastive learning.
        Returns:
            embeddings: a dataframe containing the embeddings for each contig.
        """
        # determine the training method to be used.
        simclr, barlow_twins = self.use_simclr, self.use_barlowtwins
        if (self.simclr.use_rscu or self.simclr.codon_gff is not None) and not simclr:
            raise ValueError("RSCU requires --training.use-simclr")
        train_modules = []
        output_dirs = []
        embeddings = pd.DataFrame()
        if not simclr and not barlow_twins:
            raise ValueError(
                "At least one training method must be chosen. \
                            Please set training_method to (True, False) for SimCLR, \
                            (False, True) for Barlow Twins, or (True, True) for both."
            )
        if simclr:
            output_dirs.append(output_dir / "simclr")
            train_modules.append(self.simclr)
        if barlow_twins:
            output_dirs.append(output_dir / "barlow_twins")
            train_modules.append(self.barlowtwins)

        for out_dir, train_module in zip(output_dirs, train_modules):
            train_module._common = self.common
            train_module._scg = self.scg
            train_module._esmc = self.esmc
            out_dir.mkdir(
                parents=True, exist_ok=True
            )  # ensure now output directory exists for the training method.
            logger.info(
                f"Start augmentation and training for {train_module.__class__.__name__}."
            )
            output_emb = train_module(
                contigs=contigs,
                bam=bam,
                output_dir=out_dir,
                logger=logger,
                threads=threads,
                features=features,
            )
            # normalized output_emb before concatenations, use F.normalize from torch.

            embeddings = pd.concat([embeddings, output_emb], axis=1)
        if not self.concat:
            # split the embeddings first, then add and normalize them.
            num_methods = len(train_modules)
            split_embs = torch.split(
                torch.tensor(embeddings.values),
                embeddings.shape[1] // num_methods,
                dim=1,
            )
            summed_emb = torch.zeros_like(split_embs[0])
            for emb in split_embs:
                summed_emb += emb
            normalized_emb = F.normalize(summed_emb, p=2, dim=1)
            embeddings = pd.DataFrame(normalized_emb.numpy(), index=embeddings.index)
        return embeddings
