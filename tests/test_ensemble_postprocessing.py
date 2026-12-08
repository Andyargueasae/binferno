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
