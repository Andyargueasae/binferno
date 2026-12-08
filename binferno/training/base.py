import math
import os
import random
import numpy as np
from pydantic import BaseModel, PrivateAttr
import pandas as pd
from pathlib import Path
import torch
import pyfastx
import torch.nn.functional as F
import torch.nn as nn
from loguru._logger import Logger
from typing import List, Dict, Tuple

from ..features import BinfernoFeatureBuilder
from ..cache import cache_key, config_identity, file_identity, load_stage, save_stage
from .config import CommonTrainingConfig, SCGConfig
from .protein_batch import feature_tensor

TAX_NODES = "tax_node"
TAX_NODE_INDICES = "tax_node_index"
PARENTAL_ARRAY = "parental_array"
TAXONOMY_DF = "contig_taxonomy_df"


class BaseTrainer(BaseModel):
    # Defaults also support trainers invoked without the Binferno orchestrator.
    _common: CommonTrainingConfig = PrivateAttr(default_factory=CommonTrainingConfig)
    _scg: SCGConfig = PrivateAttr(default_factory=SCGConfig)

    def __call__(
        self,
        contigs: Path,
        bam: Path,
        output_dir: Path,
        features: BinfernoFeatureBuilder = None,
        threads: int = 4,
        logger: Logger = None,
    ) -> pd.DataFrame:
        raise NotImplementedError(
            "The __call__ method must be implemented by the subclass."
        )
    def load_completed_embeddings(self, path, contigs, logger, extra_files=()):
        if not path.is_file() or any(not Path(p).is_file() for p in extra_files):
            return None
        try:
            embeddings = pd.read_csv(path, sep="\t", header=0, index_col=0, dtype={0: str})
            expected = [str(name).split()[0] for name, seq in pyfastx.Fastx(str(contigs))
                        if len(seq) >= self._common.contig_length]
            if (embeddings.empty or not embeddings.index.is_unique
                    or set(embeddings.index) != set(expected)
                    or not np.isfinite(embeddings.to_numpy(dtype=float)).all()):
                raise ValueError("Incomplete or invalid embedding table")
        except (OSError, ValueError, pd.errors.ParserError):
            logger.warning(f"Ignoring incomplete embeddings at {path}; resuming inference/training.")
            return None
        logger.info(f"Reusing completed embeddings at {path}.")
        return embeddings

    def cached_augmentation(self, contigs, view_num, contig_length, output_dir):
        """Persist crops together with coordinates, which FASTA alone cannot recover.

        Legacy FASTAs can retain their feature caches only when regenerated crops
        exactly match them. In repetitive sequence, substring searches cannot
        reliably recover the original coverage/CDS coordinates.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        key = cache_key(
            "augmentation-v1", file_identity(contigs), type(self).__name__,
            config_identity(self), view_num, contig_length, self._common.seed,
        )
        cache_path = output_dir / "fragments.pkl"
        cached = load_stage(cache_path, key)
        if cached is not None:
            return cached

        fragments, all_fragments = self.augmentation(
            fasta_file=str(contigs), num_views=view_num,
            length_threshold=contig_length,
        )
        views = {
            output_dir / f"augmented_fragments_view{view}.fasta": [
                (header, seq) for header, seq in all_fragments
                if header.endswith(f".{view}")
            ]
            for view in range(view_num)
        }
        matches = True
        for path, expected in views.items():
            try:
                actual = list(pyfastx.Fastx(str(path))) if path.is_file() else None
                matches = matches and actual == expected
            except (OSError, RuntimeError, ValueError):
                matches = False
        if not matches:
            # These tables describe crop sequences/coordinates, not just IDs.
            for name in ("features.tsv", "coverage_features.tsv", "kmer_features.tsv",
                         "taxonomy_features.tsv"):
                (output_dir / name).unlink(missing_ok=True)
            for path, records in views.items():
                temporary = path.with_suffix(".fasta.tmp")
                with temporary.open("w") as handle:
                    for header, seq in records:
                        handle.write(f">{header}\n{seq}\n")
                temporary.replace(path)
        save_stage(cache_path, key, (fragments, all_fragments), views)
        return fragments, all_fragments

    def seed_worker(self, worker_id: int):
        """Seed worker processes for DataLoader reproducibility."""
        worker_seed = torch.initial_seed() % 2**10
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    def unify_seeds(self, seed):
        # synchronize random seeds for reproducibility.
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        # torch.use_deterministic_algorithms(True)

        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    class EarlyStoppingManager:
        def __init__(self, patience=10):
            self.patience = patience
            self._lowest_loss = float("inf")
            self._saved_state = None
            self._stagnant_epochs = 0

        def check_improvement(self, loss, model_state):
            improved = loss < self._lowest_loss

            if improved:
                self._lowest_loss = loss
                self._saved_state = model_state
                self._stagnant_epochs = 0
                return

            self._stagnant_epochs += 1

        def should_stop(self):
            return self._stagnant_epochs >= self.patience

        def get_best_state(self):
            """Return the best checkpoint state and its associated loss."""
            return self._saved_state, self._lowest_loss

    def print_stats(self, stats, epoch, method="barlow_twins", logger=None):
        if logger is None:
            raise ValueError(
                "Logger is not provided for printing stats. Please provide a logger."
            )
        if method == "barlow_twins":
            logger.info(
                f"Epoch {epoch+1} - mean diagonal: {stats['mean_diagonal']:.4f}, std_diagonal: {stats['std_diagonal']:.4f}, "
                f"Mean off-diagonal: {stats['mean_abs_off_diagonal']:.4f}, max off-diagonal: {stats['max_abs_off_diagonal']:.4f}, "
                f"Invariance Loss: {stats['invariance_loss']:.4f}, Redundancy Loss: {stats['redundancy_loss']:.4f}"
            )
        else:
            logger.info(
                f"Epoch {epoch+1} - SimCLR Loss: {stats['loss']:.4f} - Top-1 Accuracy: {stats['top1_acc']:.2f}%"
            )

    def warmup_cosine_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        min_learning_rate: float,
        epochs: int,
        warmup: bool = False,
        warmup_epochs: int = 10,
        max_lr_hold_epochs: int = 0,
        learning_rate: float = 2.5e-3,
    ):
        max_lr = learning_rate
        # warmup_start_lr = max_lr * 0.1
        start_lr = max_lr * 0.1

        hold_end = warmup_epochs + max_lr_hold_epochs  # epoch where cosine decay begins
        for param_group in optimizer.param_groups:
            param_group["lr"] = start_lr  # base for LambdaLR

        def lr_lambda(current_epoch):

            if current_epoch < warmup_epochs:
                if warmup:
                    # Linear ramp from start_lr to max_lr
                    progress = current_epoch / max(warmup_epochs - 1, 1)
                    lr = start_lr + progress * (max_lr - start_lr)
                else:
                    if current_epoch < hold_end:
                        lr = max_lr

            else:
                decay_epochs = epochs - hold_end
                if decay_epochs <= 0:
                    lr = min_learning_rate
                else:
                    progress = (current_epoch - hold_end) / decay_epochs
                    progress = min(progress, 1.0)
                    cosine = 0.5 * (1 + math.cos(math.pi * progress))
                    lr = min_learning_rate + (max_lr - min_learning_rate) * cosine

            return lr / start_lr

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return scheduler

    def get_embeddings(
        self,
        model=None,
        data_df=None,
        output_path=None,
        batch_size=1024,
        save_individual_embs=False,
    ) -> pd.DataFrame:

        if not os.path.exists(os.path.dirname(output_path)):
            raise ValueError(
                f"Output path {output_path} does not exist. Please create it before calling get_embeddings."
            )

        embeddings_path = output_path
        model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        embeddings = dict()
        kmer_embs = dict()
        cov_embs = dict()
        orig_contigs = data_df[data_df.index.str.endswith(".original")].copy()
        suffix = ".original"

        if orig_contigs.empty:
            # reformat the data_df index by finding those not containing ".", rename them as .original.
            orig_contigs = data_df[data_df.index.str.endswith(".0")].copy()
            suffix = ".0"

        with torch.no_grad():
            for i in range(0, len(orig_contigs), batch_size):
                batch_encode = orig_contigs.iloc[i : i + batch_size]
                batch_features = feature_tensor(batch_encode).to(device)

                batch_embeddings = model.get_embedding(batch_features)
                batch_embeddings = F.normalize(batch_embeddings, p=2, dim=-1)
                for j, header in enumerate(batch_encode.index):
                    clean_header = header.replace(suffix, "")
                    embeddings[clean_header] = batch_embeddings[j].cpu().numpy()

                    # Save encoder embeddings if requested
                    if save_individual_embs:
                        kmer_emb, cov_emb = model.get_separate_modality_embs(
                            batch_features
                        )
                        kmer_embs[clean_header] = kmer_emb[j].cpu().numpy()
                        cov_embs[clean_header] = cov_emb[j].cpu().numpy()

        embeddings_df = pd.DataFrame.from_dict(embeddings, orient="index")
        embeddings_df.to_csv(str(embeddings_path), sep="\t")

        if save_individual_embs:
            kmer_embeddings = os.path.join(
                os.path.dirname(output_path), "tnf_embeddings.tsv"
            )
            coverage_embeddings = os.path.join(
                os.path.dirname(output_path), "cov_embeddings.tsv"
            )
            kmer_emb_df = pd.DataFrame.from_dict(kmer_embs, orient="index")
            cov_emb_df = pd.DataFrame.from_dict(cov_embs, orient="index")

            kmer_emb_df.to_csv(kmer_embeddings, sep="\t")
            cov_emb_df.to_csv(coverage_embeddings, sep="\t")

        return embeddings_df

    def sort_features_by_method(
        self,
        features_df: pd.DataFrame,
        simclr: bool = False,
        contig_ids: list = None,
    ) -> pd.DataFrame:
        if not contig_ids:
            raise ValueError(
                "contig_ids is required for sorting features. Please provide the list of contig names in the "
                "order they were processed during augmentation."
            )
        if not simclr:
            # sort the features_df by index.
            features_df = features_df.sort_index()
            return features_df
        else:
            # for simclr, group by view, stack the features of same view together, then concatenate the features.
            features_df["view"] = (
                features_df.index.str.rsplit(".", n=1).str[-1].astype(str)
            )
            # replace "original" as "0".
            # features_df["view"] = features_df["view"].replace("original", "0")
            features_df["view"] = features_df["view"].astype(int)

            features_df = features_df.sort_values(by=["view"], ascending=True)
            for i, view in enumerate(features_df["view"].unique()):
                view_df = features_df[features_df["view"] == view]
                # reindex view_df to make sure the order of features is the same across views.
                view_df.index = [ind.rsplit(".", 1)[0] for ind in view_df.index]
                view_df = view_df.reindex(
                    contig_ids
                )  # reindexing to ensure the same order of contigs across views
                view_df.index = [
                    f"{idx}.{view}" for idx in view_df.index
                ]  # restore the original index format after reindexing
                if i == 0:
                    sorted_features_df = view_df
                else:
                    sorted_features_df = pd.concat(
                        [sorted_features_df, view_df], axis=0
                    )
            # for each view, make sure to sort the features by index.
            features_df = sorted_features_df.drop(columns=["view"])
            return features_df

    class taxonomy_hloss(nn.Module):
        def __init__(self, lambda_tax=1.0):
            super().__init__()
            self.lambda_tax = lambda_tax

        def forward(self, tax_logits, base_ids):
            # tax_logits: (batch_size, num_taxa)
            # base_ids: (batch_size,) with values in [0, num_base_contigs-1]
            batch_size = tax_logits.size(0)
            device = tax_logits.device

            # Create a mask for pairs of samples that come from the same base contig
            mask = (
                torch.eq(base_ids.unsqueeze(1), base_ids.unsqueeze(0))
                .float()
                .to(device)
            )

            # Compute pairwise distances between taxonomic logits
            diff = tax_logits.unsqueeze(1) - tax_logits.unsqueeze(
                0
            )  # (batch_size, batch_size, num_taxa)
            dist_squared = (diff**2).sum(dim=-1)  # (batch_size, batch_size)

            # We want to minimize distances for pairs from the same contig and maximize for different contigs
            loss_same = (mask * dist_squared).sum() / (
                mask.sum() + 1e-8
            )  # Avoid division by zero
            loss_diff = ((1 - mask) * F.relu(1.0 - dist_squared.sqrt())).sum() / (
                (1 - mask).sum() + 1e-8
            )

            loss = self.lambda_tax * (loss_same + loss_diff)
            return loss


def label_augmented_views(
    taxonomy_df: pd.DataFrame, augmented_indices: list, node_indices: dict = None
) -> pd.DataFrame:
    """
    This function is to label the augmented views with the same taxonomy label as the original contig.
    """

    # Select only numeric columns to avoid object dtype issues
    numeric_cols = taxonomy_df.select_dtypes(include=[np.number]).columns.tolist()
    tax_df = taxonomy_df[numeric_cols]
    contig_to_taxonomy = dict(zip(tax_df.index, tax_df.values))
    # create a new dataframe to store the taxonomy labels for the augmented views.
    augmented_taxonomy_df = pd.DataFrame(
        index=augmented_indices, columns=tax_df.columns
    )
    for index in augmented_indices:
        contig_name = index.rsplit(".", 1)[0]
        if contig_name in contig_to_taxonomy:
            augmented_taxonomy_df.loc[index] = contig_to_taxonomy[contig_name]
        else:
            augmented_taxonomy_df.loc[index] = np.full(
                len(numeric_cols), node_indices.get("unclassified", -1)
            )  # assign -1 for unknown contigs
    return augmented_taxonomy_df.astype(
        int
    )  # ensure the index order matches the order of the features dataframe after sorting by method.


# # TODO: next step: refactor this function, without any vamb-style coding. Intuitive.
def build_mask(
    contig_names: List[str], contig_taxonomy: Dict[str, int], node_indices: Dict
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    contig_names    : list[str], in the SAME order as your feature matrix rows
    contig_taxonomy : dict name -> ContigTaxonomy (or missing/None if unlabeled)
    node_indices    : dict taxon_name -> node index   (from make_graph's ind_nodes)
    """
    n = len(contig_names)
    mask = np.zeros(n, dtype=bool)  # default False
    for i, name in enumerate(
        contig_names
    ):  # i index is with same order of contig_names.
        name = name.rsplit(".", 1)[0]  # remove any suffices.
        tax = contig_taxonomy.get(name, None)
        if tax is None:
            raise ValueError(
                f"Warning: Contig {name} not found in taxonomy. Assigning root index and mask False."
            )
        if tax == node_indices.get(
            "root", -1
        ):  # back in feature module, all unclassified contigs are assigned to root.
            continue
        mask[i] = True

    return torch.from_numpy(mask)
