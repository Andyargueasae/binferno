import numpy as np
import pytest
from Bio.Seq import Seq
from binferno.features.codon import INDEX, MODES, count_codons, codon_features
from binferno.features.coding_regions import CodingRegion, prepare_regions, view_counts, read_gff


def test_counts_frame_and_ambiguity():
    c = count_codons(["GCTNNNGCCAA", "aaa", "TAA"])
    assert c.sum() == 4
    assert c[INDEX["GCT"]] == c[INDEX["GCC"]] == c[INDEX["AAA"]] == 1
    assert codon_features(c, "raw")[1] == 3


@pytest.mark.parametrize("mode,dim", zip(MODES, [61,59,59,5,3]))
def test_dimensions_and_missing(mode,dim):
    x,n=codon_features(np.zeros(64),mode)
    assert x.shape==(dim,)
    assert np.isfinite(x).all()
    assert n==0


def test_shrinkage():
    c=count_codons(["GCT"*20])
    raw,_=codon_features(c,"rscu")
    small,_=codon_features(c,"rscu_shrinkage",5)
    large,_=codon_features(c,"rscu_shrinkage",100)
    assert np.linalg.norm(raw)>np.linalg.norm(small)>np.linalg.norm(large)


@pytest.mark.parametrize("strand",[1,-1])
def test_crop(strand):
    cds="ATGGCTAAAGGCTAA"
    seq=cds if strand==1 else str(Seq(cds).reverse_complement())
    g=CodingRegion("c",0,len(seq),strand)
    prepared=prepare_regions(seq,[g])
    np.testing.assert_array_equal(view_counts(prepared,0,len(seq)),count_codons([cds]))
    np.testing.assert_array_equal(view_counts(prepared,1,14),count_codons(["GCTAAAGGC"]))


def test_phase():
    seq="AAGCTAAA"
    g=CodingRegion("c",0,len(seq),1,2)
    np.testing.assert_array_equal(view_counts(prepare_regions(seq,[g]),0,len(seq)),count_codons(["GCTAAA"]))


def test_gff(tmp_path):
    p=tmp_path/"genes.gff"
    p.write_text("c\tcaller\tCDS\t2\t10\t.\t-\t0\tID=g1\n")
    assert read_gff(p)["c"]==[CodingRegion("c",1,10,-1,0)]
