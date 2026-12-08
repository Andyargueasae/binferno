import pytest
from binferno.postprocessing.ensemble import (
    membership_screen, parse_galah, select_nonoverlapping, read_quality_report,
)

def test_membership_length_weighted_and_keep():
    unique={("a","b"):"A",("a","b","c"):"B",("d",):"D"}
    lengths={"a":1000,"b":1000,"c":10,"d":500}
    kept,groups=membership_screen(unique,lengths,0.95,1)
    assert set(kept.values())=={"B","D"}
    assert groups["B"]==["B","A"]
    kept,_=membership_screen(unique,lengths,0.95,2)
    assert len(kept)==3

def test_selection_exclusivity_and_quality():
    u={("a","b"):"A",("b","c"):"B",("d",):"D",("e",):"E"}
    scores={"A":(95,1),"B":(99,5),"D":(80,0),"E":(20,30)}
    assert select_nonoverlapping(u,scores)==["A","D"]
    assert select_nonoverlapping(u,scores,ani_groups={"A":["A","D"]})==["A"]

def test_galah_complete_mapping(tmp_path):
    p=tmp_path/"clusters.tsv"
    p.write_text("/tmp/A.fa\t/tmp/A.fa\n/tmp/A.fa\t/tmp/B.fa\n/tmp/D.fa\t/tmp/D.fa\n")
    assert dict(parse_galah(p,{"A","B","D"}))=={"A":["A","B"],"D":["D"]}
    with pytest.raises(ValueError,match="Incomplete"):
        parse_galah(p,{"A","B","D","E"})

def test_empty_protein(tmp_path):
    p=tmp_path/"quality_report.tsv"
    p.write_text("Name\tCompleteness\tContamination\nA\t95\t1\n")
    assert read_quality_report(p,{"A","B"},{"B"})=={"A":(95,1)}
    with pytest.raises(ValueError,match="Missing"):
        read_quality_report(p,{"A","B"})


def test_ensemble_mocked_prediction(tmp_path, monkeypatch):
    import pandas as pd
    from loguru import logger
    from binferno.clustering.base import ClusterResult
    from binferno.postprocessing import BinfernoPostprocessor
    from binferno.postprocessing import ensemble
    fasta=tmp_path/"assembly.fa"
    fasta.write_text(">a\nAAAA\n>b\nCCCC\n>c\nGGGG\n>d\nTTTT\n")
    db=tmp_path/"db.dmnd"
    db.touch()
    out=tmp_path/"out"
    (out/"res_bins").mkdir(parents=True)
    result=ClusterResult(n_genome=2,clusters={
        "first.tsv":pd.DataFrame({"contig_id":["a","b","c","d"],"cluster_id":[0,0,1,1]}),
        "second.tsv":pd.DataFrame({"contig_id":["a","b","c","d"],"cluster_id":[0,1,0,1]}),
    })
    monkeypatch.setattr(ensemble.shutil,"which",lambda _: "/mock/checkm2")
    def predict(cmd, **kwargs):
        from pathlib import Path
        inputs=Path(cmd[cmd.index("--input")+1])
        pred=Path(cmd[cmd.index("--output-directory")+1])
        pred.mkdir()
        proteins=pred/"protein_files"
        proteins.mkdir()
        files=sorted(inputs.glob("*.fa"))
        rows=["Name\tCompleteness\tContamination"]
        for i,f in enumerate(files):
            if i==3:
                (proteins/(f.stem+".faa")).touch()
            else:
                rows.append(f"{f.stem}\t{99-i}\t1")
        (pred/"quality_report.tsv").write_text("\n".join(rows)+"\n")
    monkeypatch.setattr(ensemble.subprocess,"run",predict)
    processor=BinfernoPostprocessor(backend="membership",minbin_size=1,
                                    checkm2_database=str(db))
    processor(fasta,result,out,1,logger,False)
    lines=(out/"binferno_res.tsv").read_text().splitlines()
    ids=[line.split("\t")[0] for line in lines]
    assert len(ids)==len(set(ids))==4
    assert len(list((out/"res_bins").glob("*.fa")))==2
    assert "empty_protein" in (out/"ensemble/selection.tsv").read_text()
