import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
from typing import Optional
from .taxonomy_gate import bounded_taxonomy_residual
from ..protein_batch import unpack_features

class ProteinConcatFusion(nn.Module):
    def __init__(
        self,
        canonical_dim,
        protein_dim,
        output_dim,
        hidden_dim,
    ):
        super().__init__()
        self.canonical_norm = nn.LayerNorm(canonical_dim)
        self.protein_norm = nn.LayerNorm(protein_dim) # K, we've done normalizations and this is still the case. 

        self.joint_mlp = nn.Sequential(
            nn.Linear(canonical_dim + protein_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, canonical, protein, has_proteins):
        canonical = self.canonical_norm(canonical)
        protein = self.protein_norm(protein)

        # Mask after normalization: LayerNorm has trainable bias.
        protein = protein.masked_fill(
            ~has_proteins[:, None], 0.0
        )

        return self.joint_mlp(
            torch.cat([canonical, protein], dim=-1)
        )

# Shared COMEBin-style block builder (kept behavior-identical).
def _bn_drop_lin(
    n_in: int,
    n_out: int,
    bn: bool = True,
    p: float = 0.0,
    actn: Optional[nn.Module] = None,
):
    "Sequence of batchnorm (if `bn`), dropout (with `p`) and linear (`n_in`,`n_out`) layers followed by `actn`."
    layers = [nn.BatchNorm1d(n_in)] if bn else []
    if p != 0:
        layers.append(nn.Dropout(p))
    layers.append(nn.Linear(n_in, n_out))
    if actn is not None:
        layers.append(actn)
    return layers

def _build_embedding_stack(
    in_sz,
    out_sz,
    emb_szs,
    ps,
    use_bn=True,
    actn=nn.ReLU(),
):
    n_embs = len(emb_szs) - 1
    if ps == 0:
        ps = np.zeros(n_embs)

    # input layer
    layers = [nn.Linear(in_sz, emb_szs[0]), actn]

    # hidden layers
    for i in range(n_embs):
        layers += _bn_drop_lin(
            n_in=emb_szs[i],
            n_out=emb_szs[i + 1],
            bn=use_bn,
            p=ps[i],
            actn=actn,
        )

    # output layer
    layers.append(nn.Linear(emb_szs[-1], out_sz))
    return nn.Sequential(*layers)

class EmbeddingNet(nn.Module):
    def __init__(self, in_sz, out_sz, emb_szs, ps, use_bn=True, actn=nn.ReLU()):
        super(EmbeddingNet, self).__init__()
        self.in_sz = in_sz
        self.out_sz = out_sz
        self.n_embs = len(emb_szs) - 1
        self.fc = _build_embedding_stack(
            in_sz=self.in_sz,
            out_sz=self.out_sz,
            emb_szs=emb_szs,
            ps=ps,
            use_bn=use_bn,
            actn=actn,
        )

    def bn_drop_lin(
        self,
        n_in: int,
        n_out: int,
        bn: bool = True,
        p: float = 0.0,
        actn: nn.Module = None,
    ):
        return _bn_drop_lin(n_in=n_in, n_out=n_out, bn=bn, p=p, actn=actn)

    def forward(self, x):
        output = self.fc(x)
        return output


class RankTaxonomyEncoder(nn.Module):
    """Encode rank-specific categorical IDs and their missing-value masks."""

    def __init__(self, vocab_sizes, out_sz=128, embedding_dim=16, dropout=0.2):
        super().__init__()
        if not vocab_sizes or any(size < 1 for size in vocab_sizes):
            raise ValueError("Taxonomy vocabulary sizes must be positive.")
        self.n_ranks = len(vocab_sizes)
        self.embeddings = nn.ModuleList(
            [nn.Embedding(size, embedding_dim, padding_idx=0) for size in vocab_sizes]
        )
        self.projection = nn.Sequential(
            nn.Linear(self.n_ranks * embedding_dim + self.n_ranks, 256),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, out_sz),
        )

    def forward(self, features):
        expected = self.n_ranks * 2
        if features.ndim != 2 or features.shape[1] != expected:
            raise ValueError(
                f"Expected taxonomy tensor [B, {expected}], got {tuple(features.shape)}"
            )
        taxon_ids = features[:, : self.n_ranks].long()
        masks = features[:, self.n_ranks :].float().clamp(0.0, 1.0)
        encoded = []
        for rank, embedding in enumerate(self.embeddings):
            ids = taxon_ids[:, rank]
            encoded.append(embedding(ids) * masks[:, rank : rank + 1])
        return self.projection(torch.cat([*encoded, masks], dim=1))


class SimCLRNet(nn.Module):
    def __init__(
        self,
        in_sz,
        out_sz,
        emb_szs,
        ps,
        use_bn=True,
        actn=nn.ReLU(),
        pretrained_model=None,
        cov_model=None,
        tax_model=None,
        covmodel_notl2normalize=False,
        get_taxout=False,
        alpha_tax: float = 0.05,
        protein_encoder=None,
        fusion: Optional[str] = "residual",
        codon_encoder=None,
    ):
        super(SimCLRNet, self).__init__()
        self.protein_encoder = protein_encoder
        self.codon_encoder = codon_encoder
        self.pretrained_model = pretrained_model
        self.cov_model = cov_model
        self.tax_model = tax_model
        self.in_sz = in_sz
        self.out_sz = out_sz
        self.n_embs = len(emb_szs) - 1
        self.covmodel_notl2normalize = covmodel_notl2normalize


        if not 0.0 <= alpha_tax <= 0.2:
            raise ValueError("alpha_tax must be between 0 and 0.2.")
        self.alpha_tax = alpha_tax
        
        if fusion not in {"residual", "concat"}:
            raise ValueError(
                f"Unsupported protein fusion mode: {fusion!r}"
            )

        if fusion == "concat" and protein_encoder is None:
            raise ValueError(
                "Protein concat fusion requires an enabled protein encoder."
            )
        
        self.fusion = fusion
        self.prot_concat_fusion = None
        
        # Keep self.in_sz as the canonical width for unpacking the RSCU trailer.
        codon_dim = codon_encoder.output_dim if codon_encoder is not None else 0
        stack = _build_embedding_stack(
            in_sz=self.in_sz + codon_dim,
            out_sz=self.out_sz,
            emb_szs=emb_szs,
            ps=ps,
            use_bn=use_bn,
            actn=actn,
        )

        self.fc = stack
        if self.fusion == "concat":
            self.fc = stack[:-1] # Exclude the final output layer; handled by ProteinConcatFusion
            self.prot_concat_fusion = ProteinConcatFusion(
                canonical_dim=emb_szs[-1],  # Last hidden layer size
                protein_dim=protein_encoder.projection.out_features,
                output_dim=self.out_sz,
                hidden_dim=emb_szs[-1]
            )
        

    def bn_drop_lin(
        self,
        n_in: int,
        n_out: int,
        bn: bool = True,
        p: float = 0.0,
        actn: nn.Module = None,
    ):
        return _bn_drop_lin(n_in=n_in, n_out=n_out, bn=bn, p=p, actn=actn)

    def forward(self, x, x2=None, x3=None, contig_ids=None, view_ids=None):
        x, protein_ids, view_ids = unpack_features(x, contig_ids, view_ids)
        x2, _, _ = unpack_features(x2)
        if self.codon_encoder is not None:
            expected = self.in_sz - (self.cov_model.out_sz if self.cov_model is not None else 0)
            if x.ndim != 2 or x.shape[1] != expected + 60:
                raise ValueError("Expected canonical composition followed by 59 RSCU values and one count")
            x, codon_features, codon_counts = x[:, :-60], x[:, -60:-1], x[:, -1]
        if self.pretrained_model is not None and self.cov_model is None:
            kmeremb = self.pretrained_model(x)
            x = torch.cat([F.normalize(self.pretrained_model(x)), x2], dim=-1)

        if self.pretrained_model is not None and self.cov_model is not None:
            kmeremb = self.pretrained_model(x)
            if self.covmodel_notl2normalize:
                x = torch.cat(
                    [F.normalize(self.pretrained_model(x)), self.cov_model(x2)], dim=-1
                )
            else:
                x = torch.cat(
                    [
                        F.normalize(self.pretrained_model(x)),
                        F.normalize(self.cov_model(x2)),
                    ],
                    dim=-1,
                )

        
        if self.pretrained_model is None and self.cov_model is not None:
            if self.covmodel_notl2normalize:
                x = torch.cat([x, self.cov_model(x2)], dim=-1)
            else:
                # coverage model feature is normalized by default and concatenated with original features.
                x = torch.cat([x, F.normalize(self.cov_model(x2))], dim=-1)

        if self.tax_model is not None:
            if x3 is None:
                raise ValueError(
                    "Taxonomic features are required when SimCLRNet has a tax_model."
                )

        if self.codon_encoder is not None:
            codon_emb = self.codon_encoder(codon_features, codon_counts)
            x = torch.cat([x, codon_emb], dim=-1)

        output = self.fc(x)

        if self.fusion == "concat":
            protein_emb, has_proteins = (
                self.protein_encoder.pool_with_presence(protein_ids, view_ids)
            )

            output = self.prot_concat_fusion(
                canonical = output, 
                protein = protein_emb,
                has_proteins=has_proteins
            )

        if self.tax_model is not None:
            tax_output = self.tax_model(x3)
            output = bounded_taxonomy_residual(
                output, tax_output, x3, self.alpha_tax
            )
        
        if self.protein_encoder is not None and self.fusion == "residual":
            output = self.protein_encoder.fuse(
                output,
                protein_ids,
                view_ids,
            )

        if self.cov_model is not None:
            if self.pretrained_model is not None:
                return output, self.cov_model(x2), kmeremb
            elif self.pretrained_model is None and self.tax_model is not None:
                return output, self.cov_model(x2), tax_output
            return output, self.cov_model(x2)
        else:
            return output  # F.normalize(output) #output #/ torch.linalg.vector_norm(output, dim=-1, keepdim=True)

