"""Coordinate-aware codon extraction for contiguous prokaryotic CDS."""
from dataclasses import dataclass
from collections import defaultdict
import numpy as np
from Bio.Seq import Seq
from .codon import encode_codons


@dataclass(frozen=True)
class CodingRegion:
    contig_id: str
    start: int
    end: int
    strand: int
    phase: int = 0

    def __post_init__(self):
        if self.start < 0 or self.end <= self.start or self.strand not in (-1, 1) or self.phase not in (0, 1, 2):
            raise ValueError("Invalid CDS coordinates")


def read_gff(path):
    """Read contiguous table-11 CDS in GFF3; reject repeated CDS IDs."""
    regions = defaultdict(list)
    seen = set()
    with open(path) as handle:
        for line in handle:
            if line.startswith("##FASTA"):
                break
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9:
                raise ValueError("Expected nine GFF3 columns")
            if fields[2] != "CDS":
                continue
            attrs = dict(x.split("=", 1) for x in fields[8].split(";") if "=" in x)
            ident = attrs.get("ID")
            if ident is not None:
                if ident in seen:
                    raise ValueError("Multi-segment CDS not supported")
                seen.add(ident)
            if attrs.get("transl_table", "11") != "11":
                raise ValueError("Only translation table 11 supported")
            regions[fields[0]].append(CodingRegion(fields[0], int(fields[3])-1, int(fields[4]), {"+":1,"-":-1}[fields[6]], int(fields[7])))
    return regions


def prepare_regions(seq, regions):
    """Encode each CDS once in coding direction."""
    result = []
    for gene in regions:
        if gene.end > len(seq):
            raise ValueError("CDS outside contig")
        cds = seq[gene.start:gene.end]
        if gene.strand == -1:
            cds = str(Seq(cds).reverse_complement())
        result.append((gene, encode_codons(cds[gene.phase:])))
    return result


def view_counts(prepared, start, end):
    """Count complete in-frame codons contained in [start, end)."""
    if start < 0 or end < start:
        raise ValueError("Invalid view")
    counts = np.zeros(64, dtype=np.int64)
    for g, codes in prepared:
        lo, hi = max(start,g.start), min(end,g.end)
        if lo >= hi:
            continue
        u,v = (lo-g.start,hi-g.start) if g.strand == 1 else (g.end-hi,g.end-lo)
        first = max(0,(u-g.phase+2)//3)
        last = min(len(codes),(v-g.phase)//3)
        if last > first:
            c = codes[first:last]
            counts += np.bincount(c[c>=0], minlength=64)
    return counts
