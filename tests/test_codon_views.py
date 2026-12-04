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


def test_residual_bound_and_missing():
    model = CodonEncoder(output_dim=16, alpha=.05, tau=300)
    z = torch.randn(4,16)
    x = torch.randn(4,59)
    n = torch.tensor([0.,300.,600.,10000.])
    y = model(z,x,n)
    torch.testing.assert_close(y[0],z[0])
    bound = .05*n/(n+300)*z.norm(dim=-1)
    assert torch.all((y-z).norm(dim=-1)<=bound+1e-6)
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
