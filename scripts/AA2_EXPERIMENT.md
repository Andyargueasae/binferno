# AA2 frequency experiment

This branch adds standalone feature experiments; it does not change the production
training pipeline. Install Binferno in its existing environment first.

## Inputs

* Assembly FASTA (contig IDs in first header token).
* Predicted protein FAA (protein IDs in first header token).
* Headered tab-separated ground truth with columns contig and genome (one genome per contig; exclude ambiguous/chimeric contigs).
* Headered tab-separated protein mapping with columns protein and contig. Use the actual gene caller mapping; do not guess parent IDs by splitting underscores.

## Run

    python -m scripts.benchmark_aa2 --fasta /home/yuhtong/scratch/andy/CAMI_datasets/marine/gsa_pacbio/simulation_long_read/anonymous_gsa_pooled.fasta \
        --faa /home/yuhtong/scratch/andy/CAMI_datasets/comparisons/simulated_coassemblies/marine_lr_gsa/binferno_esmc.mean.attn/simclr/scg/anonymous_gsa_pooled.fasta.scg.faa \
        --mapping truth.tsv \
        --protein-map protein_map.tsv \
        --out aa2_results \
        --pairs 100000 \
        --seed 42

    python -m pytest tests/test_aa2.py

## Outputs

* contigs.tsv: row order, genome, length, GC and valid dipeptide count.
* features.npz: TNF (existing canonical frequency implementation), AA2 frequency and regularised log2 enrichment.
* pair_metrics.tsv: same/different genome cosine distance and AUROC, for all sampled pairs, pairs within one percentage point GC, and length strata. TNF+AA2 uses equal-weight cosine distances, not a trained model.
* benchmark.json: extraction timings (excluding I/O and gene prediction), dense feature bytes, missing AA2 count, seed and prior strength.

All comparisons use contigs with at least one valid dipeptide. Genome sampling is uniform rather than proportional to genome size; pairs may repeat. GC filtering is a screening control, not exact matching of positive and negative GC distributions. Zero-norm enrichment vectors have cosine similarity defined as zero in this benchmark. Report coverage of excluded contigs and subset sample counts alongside AUROC.

AA2 counts ordered adjacent residues within each protein only; ambiguous residues and stop codons break windows. Enrichment uses smoothed left/right marginals and a configurable independence prior (alpha=400 by default). No claim of GC independence is made.

Next steps: AA1/AA3/AA4 and codon controls, peak RSS and full preprocessing benchmarks, tighter GC and length matching, genome-level bootstrap, functional confounding, coordinate-aware view stability, then parameter-matched SimCLR ablations if justified.
