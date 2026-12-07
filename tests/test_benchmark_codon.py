import json
import sys

import numpy as np
import pandas as pd

from scripts.benchmark_codon import main


def test_benchmark_graph_reranking(tmp_path, monkeypatch):
    """Exercise real HNSW labels through re-ranking and saved graph outputs."""
    rng = np.random.default_rng(42)
    fasta = tmp_path / "contigs.fasta"
    gff = tmp_path / "genes.gff"
    mapping = tmp_path / "mapping.tsv"
    out = tmp_path / "results"
    sequences, regions, truth = [], [], ["contig\tgenome\n"]
    for genome in range(8):
        for contig in range(5):
            name = f"g{genome}_c{contig}"
            sequence = "".join(rng.choice(["GCT", "GCC", "AAA", "AAG", "GGT", "GGC"], 400))
            sequences.append(f">{name}\n{sequence}\n")
            regions.append(f"{name}\ttest\tCDS\t1\t{len(sequence)}\t.\t+\t0\tID={name}_cds\n")
            truth.append(f"{name}\tg{genome}\n")
    fasta.write_text("".join(sequences))
    gff.write_text("".join(regions))
    mapping.write_text("".join(truth))
    monkeypatch.setattr(sys, "argv", [
        "benchmark_codon", "--fasta", str(fasta), "--gff", str(gff),
        "--mapping", str(mapping), "--out", str(out),
        "--pairs", "10", "--neighbors", "10",
    ])

    main()

    with np.load(out / "graph_candidates.npz") as graph, np.load(out / "features.npz") as features:
        queries, candidates = graph["queries"], graph["candidates"]
        assert np.issubdtype(candidates.dtype, np.signedinteger)
        assert candidates.shape == (len(queries), 10)
        assert not np.any(candidates == queries[:, None])
        assert np.isin(candidates, queries).all()
        scale = json.loads((out / "benchmark.json").read_text())["scales"]["TNF"]
        vectors = np.sqrt(features["TNF"])
        expected = np.linalg.norm(vectors[queries, None] - vectors[candidates], axis=2) / scale
        np.testing.assert_allclose(graph["TNF"].reshape(expected.shape), expected)
    metrics = pd.read_csv(out / "graph_metrics.tsv", sep="\t")
    assert set(metrics["k"]) == {10}
    assert metrics["precision"].between(0, 1).all()
