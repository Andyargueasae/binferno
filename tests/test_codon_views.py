import numpy as np
import torch
from binferno.features.coding_regions import CodingRegion
from binferno.training.codon_features import prepare_codon_views
from binferno.training.models.codon_encoder import CodonEncoder


def test_view_alignment():
    fragments = {}
    genes = {}
    for name in ("a", "b"):
        fragments[name] = {"sequence": "GCTGCCAAA", "fragment_info": {
            name+".0": {"start_pos": 0, "length": 9},
            name+".1": {"start_pos": 1, "length": 7}}}
        genes[name] = [CodingRegion(name,0,9,1)]
    idx = ["a.0","b.0","a.1","b.1"]
    x,n = prepare_codon_views(fragments,["a","b"],genes,idx)
    assert x.index.tolist() == idx
    assert n.tolist() == [3,3,1,1]
    assert x.shape == (4,59)


def test_normalized_codon_block_and_missing():
    model = CodonEncoder(output_dim=16, alpha=.05, tau=300)
    x = torch.randn(1, 59).expand(4, -1)
    y = model(x, torch.tensor([0., 1., 300., 10000.]))
    assert y.shape == (4, 16)
    torch.testing.assert_close(y[0], torch.zeros_like(y[0]))
    torch.testing.assert_close(y[1:].norm(dim=-1), torch.ones(3))
    torch.testing.assert_close(y[1:], y[1].expand(3, -1))
