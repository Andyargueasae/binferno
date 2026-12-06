# Experimental CheckM2 postprocessing

For bacterial/archaeal genomes, all candidate clustering bins are deduplicated
by exact contig membership and scored in one CheckM2 predict invocation.
Existing ranking thresholds and final size filtering are unchanged.
The raw report and candidate-to-clustering mapping are in
cluster_res/checkm2_profile. Identical inputs reuse a validated report.

Install CheckM2 separately to avoid conflicts with Binferno's ML dependencies:

    mamba create -n checkm2 -c conda-forge -c bioconda checkm2=1.1.0
    conda run -n checkm2 checkm2 database --download --path /path/to/db

Use the actual downloaded .dmnd file and the absolute path to the CheckM2 executable:

    binferno ... --postprocessor.checkm2-executable /path/to/envs/checkm2/bin/checkm2 --postprocessor.checkm2-database /path/to/database.dmnd

Alternatively set CHECKM2DB to the .dmnd file. Downloading is explicit, not
performed inside a compute job. Use --postprocessor.no-reuse-checkm2-profile
to force a fresh run.

Plastid mode deliberately retains its original marker-based CheckM backend:
CheckM2 is trained for prokaryotic genomes, not organelles. Existing CheckM
dependencies and plastid flags therefore remain in this experimental branch.
One batch is not a guarantee of faster runtime: divergent candidate bins
still require repeated gene calling and annotation. Benchmark peak disk,
memory, runtime and recovery before merging.
