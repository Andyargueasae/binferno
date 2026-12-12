import pandas as pd
import pytest
from binferno.clustering.base import ClusterResult
from binferno.postprocessing import BinfernoPostprocessor, export_partitions, publish_bins

def test_export(tmp_path):
    a = pd.DataFrame({"contig_id":["a","b","c"],"cluster_id":[1,1,-1]})
    b = pd.DataFrame({"contig_id":["b","a"],"cluster_id":[9,9]})
    paths = export_partitions(ClusterResult(1,{"a":a,"b":b}),tmp_path)
    assert len(paths)==1
    assert paths[0].read_text()=="a\tbin_0\nb\tbin_0\n"

def test_publish(tmp_path):
    fa=tmp_path/"a.fa"
    fa.write_text(">a\nAAAA\n>b\nCC\n")
    table=tmp_path/"mapping.tsv"
    table.write_text("a\tbin1\nb\tbin2\n")
    out=tmp_path/"out"
    publish_bins(fa,table,out,3)
    assert (out/"binferno_res.tsv").read_text()=="a\tbin1\n"
    assert (out/"res_bins/bin1.fa").read_text()==">a\nAAAA\n"
    assert not (out/"res_bins/bin2.fa").exists()

def test_duplicate_rejected(tmp_path):
    f=tmp_path/"map.tsv"
    f.write_text("a\tb1\na\tb2\n")
    with pytest.raises(ValueError,match="duplicate"):
        publish_bins(tmp_path/"missing.fa",f,tmp_path/"out",1)

def test_mocked_binette(tmp_path, monkeypatch):
    from binferno import postprocessing as p
    fa=tmp_path/"a.fa"
    fa.write_text(">a\nAAAA\n")
    db=tmp_path/"db.dmnd"
    db.touch()
    frame=pd.DataFrame({"contig_id":["a"],"cluster_id":[0]})
    monkeypatch.setattr(p.shutil,"which",lambda _: "/mock/binette")
    def run(cmd, **kwargs):
        from pathlib import Path
        out=Path(cmd[cmd.index("--outdir")+1])
        out.mkdir()
        (out/"final_contig_to_bin.tsv").write_text("a\tbinette_bin1\n")
        (out/"final_bins_quality_reports.tsv").write_text("name\nbinette_bin1\n")
        assert kwargs["check"] is True
        assert "--no-write-fasta-bins" in cmd
        assert cmd[cmd.index("--min_completeness")+1] == "50"
    monkeypatch.setattr(p.subprocess,"run",run)
    out=tmp_path/"out"
    BinfernoPostprocessor(checkm2_database=str(db),minbin_size=1,binette_min_completeness=50)(
        fa,ClusterResult(1,{"a":frame}),out,1)
    assert (out/"res_bins/binette_bin1.fa").exists()
