Binette experimental branch
===========================

This branch uses Binette 1.4.1 / CheckM2 1.1.0 as the default postprocessor
for bacterial and archaeal bins. The standard main branch is unchanged.
Python 3.12 is the target. Binette is a separate Conda environment to keep
CheckM2's scikit-learn 1.6.1 and TensorFlow isolated from the training stack.

Installation from this checkout (Linux):

.. code-block:: bash

    mamba env create -f environment.yml
    mamba env create -f environments/binette.yml
    conda activate binferno
    conda run -n binferno-binette-qa binette --version
    conda run -n binferno-binette-qa checkm2 database --download --path /path/to/db

Use the original pipeline command, replacing CheckM database options with:

.. code-block:: bash

    --postprocessor.binette-conda-env /absolute/path/to/binferno-binette-qa \
    --postprocessor.checkm2-database /path/to/uniref100.KO.1.dmnd

For saved clustering results, add ``--postprocess-only`` to your original command.
All distinct partitions are exported separately; noise label -1 is removed.
The final mapping is validated and bins below minbin_size are filtered.
Raw Binette reports remain in binette-*/results; they may include bins removed
by the final size filter. Each invocation uses a fresh work directory, and
pipeline-level postprocessing cache is bypassed for Binette. No automatic
annotation reuse across runs yet.

For plastid mode or baseline comparisons install ``pip install '.[legacy-checkm]'``
and explicitly select ``--postprocessor.backend checkm`` with the CheckM database.
Do not assume Binette is faster than CheckM: many related partitions can lead
to expensive clique enumeration. Benchmark saved clustering results first.
Cite Binette (https://doi.org/10.21105/joss.06782) and CheckM2.

This branch is experimental and is not intended for publishing to the main
PyPI/Bioconda release channels. The lock must be regenerated for Python 3.12.

----


======================================================
Binferno: Contrastive Barlow-Twins metagenomic binning
======================================================

.. start-badges

|testing badge| |docs badge|

.. |testing badge| image:: https://github.com/Andyargueasae/binferno/actions/workflows/testing.yml/badge.svg
    :target: https://github.com/Andyargueasae/binferno/actions

.. |docs badge| image:: https://github.com/Andyargueasae/binferno/actions/workflows/docs.yml/badge.svg
    :target: https://Andyargueasae.github.io/binferno

.. end-badges

.. image:: https://raw.githubusercontent.com/Andyargueasae/binferno/main/docs/source/_static/images/binferno-banner.jpg
    :alt: Binferno logo


Binferno is a python-based metagenomic binner that handles metagenomic contigs for both prokaryotic genomes and eukaryotic plastid genomes.


Installation
============

Binferno is installable via pip:

.. code-block:: bash

    pip install binferno

Or, you can install it via conda using conda-forge and bioconda channels. Currently only Binferno v0.1.0 is available for conda installation. You can create a new conda environment and install Binferno with the following command:

.. code-block:: bash

    mamba create -y -n binferno-env \
        --override-channels --strict-channel-priority \
        -c conda-forge -c bioconda \
        'python=3.10' 'binferno=0.1.0'

    
To verify installation, run:

.. code-block:: bash

    binferno --help
    

Resuming an interrupted run
============================

Rerun the same command with the same ``--output-dir`` to resume automatically.
Binferno reuses matching SimCLR/Barlow Twins embeddings (including the existing
``codon-*`` and ``esmc-*`` training directories), or loads a completed model to
finish embedding inference. Incomplete embedding tables are regenerated.
Augmentation caches preserve the crop sequences and coordinates needed by
coverage and codon features. Existing FASTAs without coordinate metadata are
checked against regenerated crops before their feature tables are reused.

Completed dimension reduction, clustering, and final output generation are
recorded in ``OUTPUT_DIR/.resume``. Subsequent runs skip these stages when their
inputs and required output files still match. Interrupted postprocessing reuses
completed clustering and the existing CheckM profile cache. A changed clustering
input preserves the previous clustering and final outputs under
``.resume/previous-run-*`` before starting a new run.

To finish only postprocessing from an existing ``cluster_res/cluster_results.pkl``,
add ``--postprocess-only --postprocessor.checkm-database /path/to/checkm_data``
to the original command. This explicitly skips augmentation, training, reduction,
and clustering, even if the current training hash differs from the original run.

Reuse an output directory only for identical input files and training options.
Use a new output directory when changing BAMs, training configuration or features;
legacy embedding/model caches cannot establish that those inputs are unchanged.

Older ``cluster_res/cluster_results.pkl`` files are adopted on the first rerun,
assuming the original inputs and options are unchanged, because older versions
did not record those options. Delete that pickle before rerunning if the old
clustering settings are unknown or have changed. A ``--train-only`` run stops
after embeddings; rerun without that option to continue the pipeline.


Input Data
================

Like most other metagenomic binners, Binferno uses two types of features: sequence composition and coverage. The sequence composition is represented by tetranucleotide frequencies (TNF), while the coverage is represented by the average depth of coverage across the contig.
But we also provide options to improve the binning:

 - **Canonical 7-rank taxonomy**: Binferno can use the taxonomy information of contigs to improve the binning results. The taxonomy information can be obtained from tools like Kraken2 or Kaiju. The taxonomy information should be provided in a tab-delimited file with two columns: contigs and taxonomy predictions.
 - **Relative Synonymous Codon Usage (RSCU)**: Binferno can use RSCU, which measures the observed usage of a codon relative to its expected usage under uniform synonymous codon choice, to create discriminative signals that clusters purer MAGs.  

Optional codon usage
===================================

Regularised relative synonymous codon usage (RSCU) is an opt-in SimCLRNet
feature. Enable it with ``--training.simclr.use-rscu`` in addition to
``--training.use-simclr``. TNF and coverage must both be enabled.
Pyrodigal predicts table-11 CDS automatically, or provide a compatible
GFF3 via ``--training.simclr.codon-gff``. The feature is not supported
by Barlow Twins alone or taxonomy-only embeddings. Use a fresh output
directory when comparing configurations. CheckM remains the postprocessor.

Usage
=====

You can check the versions of Binferno:

.. code-block:: bash

    binferno --version


The simplest command to run Binferno is:

.. code-block:: bash

    binferno --contigs $contig_file --bam-dir $bam_dir_path --output-dir $output_dir \
        --threads $num_threads --postprocessor.checkm-database $CHECKM_DATABASE \
        --training.use-simclr --features.coverage.comebin

Such command will run Binferno with most default parameters: encode contigs by canonical 136-dimension kmer features and coverage mean and standard deviation.
Training takes the better-performing SimCLR contrastive learning method, and the clustering will take Leiden and postprocessing module writes the MAGs to the output directory.

The output bins will be stored in the output directory specified by ``--output-dir``. The final bins will be stored in the subdirectory ``res_bins``.

Computing using GPU and CPU
===========================

Binferno will automatically detect if GPU is available and use it for training, we recommend using GPU as it will speed up the training process significantly. 

For more details, please refer to the documentation: https://andyargueasae.github.io/binferno/Binferno.html.

Credits
========

.. start-credits

Binferno is developed by:

- `PhD candidate Yuhao Tong <https://www.linkedin.com/in/yuhao-tong-2a015825b/>`_
- `A/Prof Heroen Verbruggen <https://hverbruggen.codeberg.page>`_
- `Dr Vanessa R. Marcelino <https://hologenomics.org/people.html>`_
- `Dr Robert Turnbull <https://robturnbull.com>`_

.. end-credits

Contact:
    - Yuhao Tong:
        - Email: tyuhao037@gmail.com
