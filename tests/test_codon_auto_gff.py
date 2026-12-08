from binferno.features.coding_regions import generate_codon_gff, read_gff


def test_auto_gff(tmp_path):
    fasta = tmp_path / "assembly.fna"
    fasta.write_text(">a\n" + "ATG" + "GCT" * 400 + "TAA\n"
                     + ">b\n" + "ATG" + "GCC" * 400 + "TAA\n")
    gff = tmp_path / "annotations" / "genes.gff"
    assert generate_codon_gff(fasta, gff, threads=2) == gff
    assert gff.read_text().startswith("##gff-version 3\n")
    regions = read_gff(gff)
    assert set(regions).issubset({"a", "b"})
    assert all(g.end <= 1206 for genes in regions.values() for g in genes)
    assert not list(gff.parent.glob("*.faa"))
