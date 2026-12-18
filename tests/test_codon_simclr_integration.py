import torch
from binferno.training.models.simclr import SimCLRNet, EmbeddingNet
from binferno.training.models.codon_encoder import CodonEncoder


def test_simclr_codon_trailer_and_gradient():
    torch.manual_seed(42)
    cov = EmbeddingNet(4, 8, [16, 16], [0], use_bn=False)
    encoder = CodonEncoder(output_dim=8, alpha=.1)
    model = SimCLRNet(136+8, 8, [16, 16], [0], use_bn=False,
                      cov_model=cov, codon_encoder=encoder)
    model.eval()
    tnf, coverage = torch.rand(4,136), torch.rand(4,4)
    counts = torch.tensor([[0.], [300.], [1000.], [100000.]])
    packed = torch.cat([tnf, torch.randn(4,59), counts], dim=1)
    inputs = []
    handle = model.fc[0].register_forward_pre_hook(
        lambda module, args: inputs.append(args[0].detach())
    )
    fused, cov_out = model(packed, coverage)
    handle.remove()
    assert fused.shape == (4, 8)
    torch.testing.assert_close(cov_out, cov(coverage))
    expected = torch.cat([
        tnf,
        torch.nn.functional.normalize(cov_out),
        encoder(packed[:, -60:-1], counts),
    ], dim=1)
    torch.testing.assert_close(inputs[0], expected)
    fused.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.parameters())
    assert encoder.encoder[0].weight.grad.abs().sum() > 0
