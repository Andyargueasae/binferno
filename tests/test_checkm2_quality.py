import pandas as pd
import pytest
from binferno.postprocessing.checkm2_quality import candidate_index, read_quality_report, write_candidates
from binferno.postprocessing.writer_utils import summarize_method_quality


def test_unique_candidates_and_mapping(tmp_path):
    bins = {"a": {"0": {"c1", "c2"}}, "b": {"x": {"c2", "c1"}, "y": {"c3"}}}
    unique, mapping = candidate_index(bins)
    assert len(unique) == 2
    assert mapping["a"]["0"] == mapping["b"]["x"]
    assembly = tmp_path / "assembly.fa"
    assembly.write_text(">c1\nAAAA\n>c2\nCCCC\n>c3\nGGGG\n")
    out = tmp_path / "bins"
    out.mkdir()
    write_candidates(assembly, unique, out)
    assert (out / (mapping["a"]["0"] + ".fa")).read_text() == ">c1\nAAAA\n>c2\nCCCC\n"
    report = tmp_path / "quality_report.tsv"
    report.write_text("Name\tCompleteness\tContamination\n" +
                      mapping["a"]["0"] + "\t95\t2\n" +
                      mapping["b"]["y"] + "\t75\t3\n")
    scores = read_quality_report(report, set(unique.values()))
    quality = {m: {b: scores[n] for b, n in v.items()} for m, v in mapping.items()}
    assert summarize_method_quality(bins, sorted(bins), quality)[1] == "b"
    with pytest.raises(ValueError, match="Missing"):
        read_quality_report(report, set(unique.values()) | {"missing"})


@pytest.mark.parametrize("value", ["nan", "-1", "101"])
def test_invalid_completeness(tmp_path, value):
    path = tmp_path / "report.tsv"
    path.write_text(f"Name\tCompleteness\tContamination\nx\t{value}\t1\n")
    with pytest.raises(ValueError):
        read_quality_report(path, {"x"})
