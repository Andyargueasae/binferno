# Codon usage experimental branch

This branch includes feature-level experiments and an opt-in SimCLR RSCU residual mode. The production baseline remains unchanged when codon_gff is unset.

## Inputs and execution

Use the same assembly and headered contig/genome TSV as the AA2 experiment.
Generate contiguous prokaryotic CDS GFF3 using Prodigal in metagenomic mode
with translation table 11, or reuse compatible annotations:

    prodigal -i assembly.fna -o genes.gff -f gff -p meta -g 11

    python -m pytest tests/test_codon.py tests/test_codon_views.py -v

    python -m scripts.benchmark_codon --fasta assembly.fna --gff genes.gff --mapping ground_truth.tsv --out codon_results --pairs 100000 --neighbors 200 --seed 42

Optional --coverage coverage.tsv expects contig IDs in the first column and
nonnegative numeric coverage columns. Coverage is log1p transformed. All
comparisons exclude contigs without valid sense codons; report exclusion rates.

    python -m scripts.benchmark_codon_views --fasta assembly.fna --gff genes.gff --mapping ground_truth.tsv --out codon_views --views 6 --seed 42

## Outputs

* contigs.tsv: row identities, ground truth, lengths, GC, valid codons and genome-disjoint split.
* features.npz and codon_counts.npy: feature matrices and raw counts.
* fusion_metrics.tsv: random pair AUROC/AUPRC, GC-close and length strata, weight selected on calibration genomes.
* pair_distances.npz: calibrated distances, pair row indices and labels.
* graph_metrics.tsv and graph_candidates.npz: held-out HNSW candidate re-ranking metrics and raw candidates.
* benchmark.json: extraction time, feature bytes and process peak RSS (KiB on Linux).
* views.tsv, view_features.npz, view_metrics.tsv: crop coordinates, feature matrices and positive/negative distances.

## Methods and limitations

Raw 61-dimensional sense-codon frequencies and TNF use Hellinger distance;
centered RSCU and other representations use Euclidean distance. RSCU
shrinkage uses a uniform family-wise prior. The five degeneracy statistics
are BMC3C-inspired, with smoothed prefix-specific synonymous families, not
a verified exact reproduction. GC-close is threshold filtering, not strict
matching. The held-out graph reports all weights for exploratory evaluation;
do not select the best held-out weight and report it as independent validation.
Pair-selected weights are not necessarily optimal for graph precision.
The optional coverage baseline uses mean scaled distances, while ANN
candidate retrieval uses concatenated scaled Euclidean vectors; these
geometries differ. Re-ranking cannot recover neighbours absent from the
candidate set. Precision at the entire candidate-set size is invariant to
re-ranking. Random pairs are genome-uniform and can repeat. View crops
follow current SimCLR's length distribution but use a different RNG;
negatives are not length matched. Controlled fragmentation and AA1
controls remain future experiments. GFF is assumed to describe contiguous
CDS under code 11; alternative codes and spliced CDS are unsupported.
Overlapping CDS contribute separately. Timing excludes I/O and gene calling.

## Training preparation

training/codon_features.py aligns codon features and counts to canonical
view IDs. training/models/codon_encoder.py implements a bounded residual.
These components are now wired into SimCLRNet through an explicit 60-column trailer (59 centered regularised RSCU features and one sense-codon count), removed before the canonical backbone. Training, SCG loss and original-view inference share the model forward path.

    binferno --contigs assembly.fna --bam-dir sorted_bams/ --output-dir binferno_rscu/ --training.use-simclr --training.simclr.codon-gff genes.gff --training.simclr.codon-prior 5 --training.simclr.codon-alpha 0.1 --training.simclr.codon-tau 300

Use separate output directories for each ablation. GFF must match the assembly and use contiguous table-11 CDS. The first integration supports bounded residual fusion only, not direct concatenation or Barlow Twins. Run `python -m pytest tests/test_codon.py tests/test_codon_views.py tests/test_codon_simclr_integration.py` before production-scale runs. CLI and full training have not yet been execution-verified. Keep existing TNF, coverage and clustering settings fixed for ablations.


## Automatic gene prediction

Use `--training.simclr.use-rscu` without `--training.simclr.codon-gff` to
generate a table-11 GFF automatically with Pyrodigal. The file is cached
under simclr/annotations, keyed by assembly contents and Pyrodigal version.
Existing external GFF paths remain supported. SCG and ESM-C retain their
separate FAA prediction path; when enabled together, gene prediction can
run twice. No FAA is produced by the RSCU annotation step.

    binferno --contigs assembly.fna --bam-dir sorted_bams/ --output-dir binferno_rscu/ --training.use-simclr --training.simclr.use-rscu --training.simclr.codon-alpha 0.1
