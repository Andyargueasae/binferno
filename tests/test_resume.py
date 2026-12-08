"""Regression coverage for interrupted jobs and reuse of completed stages."""
import numpy as np
import pandas as pd
import pytest
from loguru import logger

from binferno.cache import atomic_pickle, load_stage, save_stage
from binferno.main import binferno
from binferno.training.simclr import SimCLRTrainer
from binferno.training.barlowtwins import BarlowTwinsTrainer
from .test_main_pipeline import (
    DummyTraining, DummyClustering, DummyPostprocessor, DummyFeatures,
    DummyReducer, _write_contigs,
)


class CountingReducer(DummyReducer):
    def __init__(self):
        self.called = 0

    def __call__(self, **kwargs):
        self.called += 1
        return kwargs["data"]


class WritingPostprocessor(DummyPostprocessor):
    fail = False

    def __call__(self, **kwargs):
        self.called += 1
        if self.fail:
            raise RuntimeError("interrupted")
        output = kwargs["output_path"]
        (output / "binferno_res.tsv").write_text("contig_1\tgroup0\n")
        (output / "res_bins" / "group0.fa").write_text(">contig_1\nACGT\n")


@pytest.fixture
def job(tmp_path):
    contigs = tmp_path / "contigs.fa"
    _write_contigs(contigs)
    return dict(
        contigs=contigs, bam_dir=tmp_path / "bam", output_dir=tmp_path / "out",
        training=DummyTraining(), clustering=DummyClustering(),
        postprocessor=WritingPostprocessor(), features=DummyFeatures(),
        reducer=CountingReducer(), threads=1,
    )


def test_completed_pipeline_reuses_later_stages(job):
    binferno(**job)
    binferno(**job)
    assert job["reducer"].called == 1
    assert job["clustering"].called == 1
    assert job["postprocessor"].called == 1


def test_resume_failed_postprocessing(job):
    job["postprocessor"].fail = True
    with pytest.raises(RuntimeError, match="interrupted"):
        binferno(**job)
    job["postprocessor"].fail = False
    binferno(**job)
    assert job["reducer"].called == 1
    assert job["clustering"].called == 1
    assert job["postprocessor"].called == 2


def test_missing_final_bin_restarts_postprocessing_only(job):
    binferno(**job)
    (job["output_dir"] / "res_bins" / "group0.fa").unlink()
    binferno(**job)
    assert job["clustering"].called == 1
    assert job["postprocessor"].called == 2


def test_legacy_cluster_pickle_is_adopted(job):
    path = job["output_dir"] / "cluster_res" / "cluster_results.pkl"
    result = job["clustering"](None, None, None, None, None, None)
    job["clustering"].called = 0
    atomic_pickle(path, result)
    binferno(**job)
    assert job["clustering"].called == 0
    assert job["postprocessor"].called == 1


def test_corrupt_clustering_cache_restarts_clustering(job):
    binferno(**job)
    (job["output_dir"] / ".resume" / "clustering.pkl").write_bytes(b"partial pickle")
    binferno(**job)
    assert job["clustering"].called == 2
    assert job["postprocessor"].called == 2


def test_changed_embeddings_invalidate_downstream_caches(job, monkeypatch):
    binferno(**job)
    original = DummyTraining.__call__

    def changed(self, **kwargs):
        return original(self, **kwargs) + 1

    monkeypatch.setattr(DummyTraining, "__call__", changed)
    binferno(**job)
    assert job["reducer"].called == 2
    assert job["clustering"].called == 2
    assert job["postprocessor"].called == 2


@pytest.mark.parametrize("trainer_type", [SimCLRTrainer, BarlowTwinsTrainer])
def test_augmented_crops_and_coordinates_are_reused(tmp_path, monkeypatch, trainer_type):
    contigs = tmp_path / "contigs.fa"
    _write_contigs(contigs)
    trainer = trainer_type()
    expected = trainer.gen_views(contigs, tmp_path / "aug", view_num=3)

    def forbidden(*args, **kwargs):
        raise AssertionError("augmentation must not rerun")

    monkeypatch.setattr(trainer_type, "augmentation", forbidden)
    actual = trainer.gen_views(contigs, tmp_path / "aug", view_num=3)
    assert actual == expected
    for name, entry in actual[0].items():
        sequences = dict(actual[1])
        for fragment, info in entry["fragment_info"].items():
            start, length = info["start_pos"], info["length"]
            assert sequences[fragment] == entry["sequence"][start:start + length]


def test_changed_views_invalidate_feature_cache(tmp_path):
    contigs = tmp_path / "contigs.fa"
    _write_contigs(contigs)
    output = tmp_path / "aug"
    trainer = SimCLRTrainer()
    trainer.gen_views(contigs, output, view_num=3)
    features = output / "features.tsv"
    features.write_text("old features")
    trainer.gen_views(contigs, output, view_num=4)
    assert not features.exists()


def test_legacy_augmentation_keeps_matching_features(tmp_path):
    contigs = tmp_path / "contigs.fa"
    _write_contigs(contigs)
    output = tmp_path / "aug"
    trainer = SimCLRTrainer()
    trainer.unify_seeds(42)
    expected = trainer.gen_views(contigs, output, view_num=3)
    (output / "fragments.pkl").unlink()
    (output / "features.tsv").write_text("saved features")
    trainer.unify_seeds(42)
    assert trainer.gen_views(contigs, output, view_num=3) == expected
    assert (output / "features.tsv").read_text() == "saved features"


@pytest.mark.parametrize("contents", ["", "\t0\nc1\tNaN\n", "\t0\nc1\t0.5\n"])
def test_incomplete_embeddings_are_rejected(tmp_path, contents):
    contigs = tmp_path / "contigs.fa"
    _write_contigs(contigs)
    path = tmp_path / "embeddings.tsv"
    path.write_text(contents)
    assert SimCLRTrainer().load_completed_embeddings(path, contigs, logger) is None


def test_completed_embeddings_can_have_different_row_order(tmp_path):
    contigs = tmp_path / "contigs.fa"
    _write_contigs(contigs)
    path = tmp_path / "embeddings.tsv"
    expected = pd.DataFrame([[1., 2.], [3., 4.]], index=["contig_2", "contig_1"])
    expected.to_csv(path, sep="\t")
    actual = SimCLRTrainer().load_completed_embeddings(path, contigs, logger)
    np.testing.assert_array_equal(actual.values, expected.values)


def test_stage_cache_requires_matching_key_and_artifacts(tmp_path):
    path = tmp_path / "stage.pkl"
    output = tmp_path / "result.tsv"
    output.write_text("done")
    save_stage(path, "key", 42, [output])
    assert load_stage(path, "key") == 42
    assert load_stage(path, "other") is None
    output.unlink()
    assert load_stage(path, "key") is None
    path.write_bytes(b"partial")
    assert load_stage(path, "key") is None


def test_frame_key_survives_training_tsv_roundtrip(tmp_path):
    from binferno.cache import frame_identity
    original = pd.DataFrame(
        np.random.default_rng(42).normal(size=(3, 8)).astype("float32"),
        index=["a", "b", "c"],
    )
    path = tmp_path / "embeddings.tsv"
    original.to_csv(path, sep="\t")
    loaded = pd.read_csv(path, sep="\t", index_col=0)
    assert frame_identity(original) == frame_identity(loaded)


def test_changed_clustering_inputs_preserve_old_sweep_files(job, monkeypatch):
    binferno(**job)
    candidate = job["output_dir"] / "cluster_res" / "old_sweep.tsv"
    candidate.write_text("old parameters")
    original = DummyTraining.__call__
    monkeypatch.setattr(DummyTraining, "__call__", lambda self, **kwargs: original(self, **kwargs) + 1)
    binferno(**job)
    assert not candidate.exists()
    archived = list((job["output_dir"] / ".resume").glob("previous-run-*/cluster_res/old_sweep.tsv"))
    assert len(archived) == 1
    assert archived[0].read_text() == "old parameters"


@pytest.mark.parametrize("codon,esmc", [(False, False), (True, False), (True, True)])
def test_existing_hashed_training_embeddings_skip_augmentation(tmp_path, monkeypatch, codon, esmc):
    from types import SimpleNamespace
    from binferno.training.esmc import ESMCConfig

    contigs = tmp_path / "contigs.fa"
    _write_contigs(contigs)
    gff = tmp_path / "genes.gff"
    gff.write_text("##gff-version 3\n")
    trainer = SimCLRTrainer(temperature=0.1, codon_gff=gff if codon else None)
    trainer._esmc = ESMCConfig(enabled=esmc)
    features = SimpleNamespace(
        use_kmer=True, use_coverage=True, use_taxonomy=False,
        model_dump_json=lambda: "{}",
    )
    captured = {}

    def interrupted(self, **kwargs):
        captured["augmentation"] = kwargs["output_dir"]
        raise RuntimeError("augmentation reached")

    monkeypatch.setattr(SimCLRTrainer, "gen_views", interrupted)
    output = tmp_path / "simclr"
    arguments = dict(contigs=contigs, bam=tmp_path / "bam", output_dir=output,
                     features=features, threads=1, logger=logger)
    with pytest.raises(RuntimeError, match="augmentation reached"):
        trainer(**arguments)
    directories = list((output / "training").rglob("codon-*")) if codon else [output / "training"]
    assert len(directories) == 1
    if esmc:
        assert directories[0].parent.name.startswith("esmc-")
    expected = pd.DataFrame([[1., 2.], [3., 4.]], index=["contig_1", "contig_2"])
    expected.to_csv(directories[0] / "embeddings.tsv", sep="\t")
    # A fresh process/config must select the exact same hash directory.
    fresh = SimCLRTrainer(temperature=0.1, codon_gff=gff if codon else None)
    fresh._esmc = ESMCConfig(enabled=esmc)
    np.testing.assert_array_equal(fresh(**arguments).values, expected.values)


def test_missing_augmented_fasta_repairs_before_reusing_features(tmp_path):
    contigs = tmp_path / "contigs.fa"
    _write_contigs(contigs)
    trainer = SimCLRTrainer()
    output = tmp_path / "aug"
    trainer.unify_seeds(42)
    trainer.gen_views(contigs, output, view_num=3)
    (output / "augmented_fragments_view1.fasta").unlink()
    (output / "features.tsv").write_text("stale features")
    trainer.unify_seeds(42)
    trainer.gen_views(contigs, output, view_num=3)
    assert (output / "augmented_fragments_view1.fasta").is_file()
    assert not (output / "features.tsv").exists()


def test_postprocessing_reports_do_not_invalidate_clustering(job):
    binferno(**job)
    report = job["output_dir"] / "cluster_res" / "postprocessing_report.tsv"
    report.write_text("old report")
    binferno(**job)
    report.write_text("updated postprocessing report")
    binferno(**job)
    assert job["clustering"].called == 1


def test_postprocess_only_bypasses_all_earlier_stages(job):
    path = job["output_dir"] / "cluster_res" / "cluster_results.pkl"
    result = job["clustering"](None, None, None, None, None, None)
    job["clustering"].called = 0
    atomic_pickle(path, result)
    binferno(**job, postprocess_only=True)
    assert job["training"].called == 0
    assert job["reducer"].called == 0
    assert job["clustering"].called == 0
    assert job["postprocessor"].called == 1
    assert not (job["output_dir"] / ".resume").exists()


def test_postprocess_only_requires_existing_results(job):
    with pytest.raises(FileNotFoundError, match="existing clustering results"):
        binferno(**job, postprocess_only=True)
    assert job["training"].called == 0
    assert job["postprocessor"].called == 0


def test_postprocess_only_rejects_train_only(job):
    with pytest.raises(ValueError, match="cannot be used together"):
        binferno(**job, postprocess_only=True, train_only=True)


def test_postprocessing_rerun_does_not_keep_stale_bins(job):
    binferno(**job)
    out = job["output_dir"]
    stale = out / "res_bins" / "stale.fa"
    stale.write_text(">stale\\nACGT\\n")
    (out / ".resume" / "postprocessing.pkl").unlink()
    binferno(**job)
    assert not stale.exists()
    assert list((out / ".resume").glob("previous-postprocessing-*/res_bins/stale.fa"))
    assert job["postprocessor"].called == 2
