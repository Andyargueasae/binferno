================================
Binferno command line interface
================================

Binferno is a easy-to-use command line tool that covers the steps from feature extraction to clustering results writing of a metagenomic binning tool. 
Its command line interface (CLI) is wrapped by pydantic and tyro, which is not restricting all arguments to one main script. So that we can make this tool highly modular and easily customize which modules to use in the pipeline.

The full command line is listed as follows:

.. code-block:: text

    Metagenomic binning pipeline. Use --version to print the installed version and exit.

    ╭─ options ────────────────────────────────────────────────────────────────╮╭─ features options ────────────────────────────────────────────────────────╮
    │ -h, --help                                                               ││ --features.use-kmer, --features.no-use-kmer                               │
    │       show this help message and exit                                    ││       Whether to use k-mer features for training. (default: True)         │
    │ --contigs CONTIGS                                                        ││ --features.use-coverage, --features.no-use-coverage                       │
    │       Path to the input contigs in fasta format. (required)              ││       Whether to use coverage features for training. (default: True)      │
    │ --bam-dir BAM_DIR                                                        ││ --features.use-taxonomy, --features.no-use-taxonomy                       │
    │       Path to the input directory of BAM files, must be paired with      ││       Whether to use taxonomy features for training. (default: False)     │
    │       contigs. Used for calculating coverage mean and std. (required)    ││ --features.save-features, --features.no-save-features                     │
    │ --output-dir OUTPUT_DIR                                                  ││       Whether to save the generated features as tsv files in the output   │
    │       Path to the output directory to store all results, including       ││       directory. (default: True)                                          │
    │       intermediate results and final bins. (required)                    │╰───────────────────────────────────────────────────────────────────────────╯
    │ --threads THREADS                                                        │╭─ features.kmer options ───────────────────────────────────────────────────╮
    │       Number of threads to use for parallel processing. (default: 4)     ││ --features.kmer.pseudocount INT                                           │
    │ --train-only TRAIN_ONLY, --no-train-only TRAIN_ONLY                      ││       Pseudocount to add to k-mer counts before normalization. Default is │
    │       True: only run training, False: full process. (default: False)     ││       1. (default: 1)                                                     │
    │ --postprocess-only, --no-postprocess-only                                ││ --features.kmer.kmer-len INT                                              │
    │       Finish postprocessing from                                         ││       Length of k-mers to compute. Default is 4. (default: 4)             │
    │       OUTPUT_DIR/cluster_res/cluster_results.pkl, skipping all earlier   │╰───────────────────────────────────────────────────────────────────────────╯
    │       stages. (default: False)                                           │╭─ features.taxonomy options ───────────────────────────────────────────────╮
    ╰──────────────────────────────────────────────────────────────────────────╯│ Placeholder for future taxonomy feature builder                           │
    ╭─ features.coverage options ──────────────────────────────────────────────╮│ ───────────────────────────────────────────────────────────────────────── │
    │ --features.coverage.rpkm-normalize,                                      ││ --features.taxonomy.taxonomy PATH                                         │
    │ --features.coverage.no-rpkm-normalize                                    ││       Path to a TSV file containing taxonomic classifications for each    │
    │       Whether to apply RPKM normalization for non-SimCLR paths.          ││       contig. Columns: contig_id, taxonomy_string. (default: .)           │
    │       (default: True)                                                    │╰───────────────────────────────────────────────────────────────────────────╯
    │ --features.coverage.comebin, --features.coverage.no-comebin              │╭─ training options ────────────────────────────────────────────────────────╮
    │       Whether to use COMEBin-like normalization for SimCLR. (default:    ││ --training.use-simclr, --training.no-use-simclr                           │
    │       False)                                                             ││       Whether to use SimCLR for training. If False, only Barlow Twins     │
    │ --features.coverage.max-norm-stacked,                                    ││       will be used for training. (default: False)                         │
    │ --features.coverage.no-max-norm-stacked                                  ││ --training.use-barlowtwins, --training.no-use-barlowtwins                 │
    │       Whether to apply max normalization for stacked coverage. (default: ││       Whether to use Barlow Twins for training. If False, only SimCLR     │
    │       False)                                                             ││       will be used for training. (default: False)                         │
    ╰──────────────────────────────────────────────────────────────────────────╯│ --training.concat, --training.no-concat                                   │
    ╭─ training.common options ────────────────────────────────────────────────╮│       Whether to concatenate the embeddings from SimCLR and Barlow Twins. │
    │ --training.common.batch-size INT                                         ││       If False, the embeddings are added and normalized. (default: True)  │
    │       Training batch size. (default: 1024)                               │╰───────────────────────────────────────────────────────────────────────────╯
    │ --training.common.epochs INT                                             │╭─ training.scg options ────────────────────────────────────────────────────╮
    │       Number of training epochs. (default: 300)                          ││ --training.scg.lambda-scg FLOAT                                           │
    │ --training.common.output-dim INT                                         ││       SCG cannot-link loss weight; zero disables SCG detection. (default: │
    │       Embedding dimension. (default: 128)                                ││       0.0)                                                                │
    │ --training.common.contig-length INT                                      ││ --training.scg.cosine-margin FLOAT                                        │
    │       Minimum training contig length. (default: 1000)                    ││       (default: 0.4)                                                      │
    │ --training.common.seed INT                                               ││ --training.scg.scg-batch-size INT                                         │
    │       Random seed for training and augmentation. (default: 42)           ││       (default: 128)                                                      │
    │ --training.common.get-individual-embs,                                   ││ --training.scg.scg-update-freq INT                                        │
    │ --training.common.no-get-individual-embs                                 ││       (default: 2)                                                        │
    │       Save separate modality embeddings. (default: False)                ││ --training.scg.scg-loss-warmup INT                                        │
    ╰──────────────────────────────────────────────────────────────────────────╯│       (default: 10)                                                       │
    ╭─ training.esmc options ──────────────────────────────────────────────────╮│ --training.scg.scg-marker-hmm PATH                                        │
    │ --training.esmc.enabled, --training.esmc.no-enabled                      ││       (default: /data/scratch/projects/punim1293/andy/binferno/binferno/a │
    │       [Deprecated] Include the ESM-C protein modality. This feature is   ││       uxiliary/marker.hmm)                                                │
    │       not recommended anymore, don't use it. (default: False)            ││ --training.scg.scg-max-evalue FLOAT                                       │
    │ --training.esmc.model {esmc_300m,esmc_600m}                              ││       (default: 1e-10)                                                    │
    │       (default: esmc_300m)                                               ││ --training.scg.scg-min-hmm-coverage FLOAT                                 │
    │ --training.esmc.pooling {mean,attention}                                 ││       (default: 0.75)                                                     │
    │       (default: mean)                                                    ││ --training.scg.scg-hard-pairs INT                                         │
    │ --training.esmc.fusion {residual,concat}                                 ││       Maximum hard marker pairs per update (Barlow Twins only). (default: │
    │       Late protein residual or concatenation before a joint MLP.         ││       1024)                                                               │
    │       (default: residual)                                                │╰───────────────────────────────────────────────────────────────────────────╯
    │ --training.esmc.augmentation {shared,coordinate}                         │╭─ training.simclr options ─────────────────────────────────────────────────╮
    │       Pool complete ORFs in each fragment; shared is the baseline.       ││ --training.simclr.simclrnet, --training.simclr.no-simclrnet               │
    │       (default: coordinate)                                              ││       Whether to use SimCLRNet architecture for training. If False, use a │
    │ --training.esmc.num-heads INT                                            ││       simpler MLP architecture. (default: True)                           │
    │       (default: 4)                                                       ││ --training.simclr.proj, --training.simclr.no-proj                         │
    │ --training.esmc.weight FLOAT                                             ││       Whether to use a projection head in the NeuralNetwork architecture. │
    │       Protein residual weight. (default: 0.2)                            ││       (default: False)                                                    │
    │ --training.esmc.batch-size INT                                           ││ --training.simclr.learning-rate FLOAT                                     │
    │       Protein chunks per ESM-C batch. (default: 4)                       ││       Learning rate for training. (default: 0.001)                        │
    │ --training.esmc.max-residues INT                                         ││ --training.simclr.view-num INT                                            │
    │       (default: 1022)                                                    ││       Number of augmented views to generate for each contig. (default: 6) │
    │ --training.esmc.device STR                                               ││ --training.simclr.attention, --training.simclr.no-attention               │
    │       ESM-C inference device; auto, cpu or cuda. (default: auto)         ││       Whether to use attention fusion in the Fusion module instead of     │
    │ --training.esmc.pool-max-padded-tokens INT                               ││       gated fusion. (default: False)                                      │
    │       Max padded tokens for attention pooling; larger values use more    ││ --training.simclr.temperature {None}|FLOAT                                │
    │       GPU memory. (default: 65536)                                       ││       Temperature parameter for the InfoNCE loss. By default, it is set   │
    │ --training.esmc.pool-max-proteins INT                                    ││       based on the N50 of the input contigs. If the N50 is greater than   │
    │       Max proteins per attention pooling batch; larger values use more   ││       10,000, the temperature is set to 0.07; otherwise, it is set to     │
    │       GPU memory. (default: 8192)                                        ││       0.15. (default: None)                                               │
    │ --training.esmc.pool-max-views INT                                       ││ --training.simclr.max-lr-epochs INT                                       │
    │       Max contig/view pairs per attention pooling batch; larger values   ││       Number of epochs to wait before resuming learning rate scheduling   │
    │       use more GPU memory. (default: 512)                                ││       after reaching the maximum learning rate. (default: 10)             │
    ╰──────────────────────────────────────────────────────────────────────────╯│ --training.simclr.hard-weighted-nce,                                      │
    ╭─ training.barlowtwins options ───────────────────────────────────────────╮│ --training.simclr.no-hard-weighted-nce                                    │
    │ --training.barlowtwins.learning-rate FLOAT                               ││       Whether to use the hard weighted InfoNCE loss instead of the        │
    │       Learning rate for training. (default: 0.0025)                      ││       standard InfoNCE loss. This loss gives more weight to hard negative │
    │ --training.barlowtwins.view-num INT                                      ││       samples during training. (default: False)                           │
    │       Number of augmented views to generate for each contig. (default:   ││ --training.simclr.get-covout, --training.simclr.no-get-covout             │
    │       8)                                                                 ││       Whether to save coverage embeddings separately. (default: False)    │
    │ --training.barlowtwins.warmup-epochs INT                                 ││ --training.simclr.auxiliary-loss, --training.simclr.no-auxiliary-loss     │
    │       Number of epochs to linearly increase the learning rate from a     ││       Whether to include an auxiliary loss on the individual view         │
    │       small value to the initial learning rate at the start of training. ││       embeddings in addition to the main InfoNCE loss on the fused        │
    │       (default: 10)                                                      ││       embeddings. This can help encourage the model to learn useful       │
    │ --training.barlowtwins.max-lr-epochs INT                                 ││       representations in each view before fusion. (default: False)        │
    │       Number of epochs to wait before resuming learning rate scheduling  ││ --training.simclr.alpha-tax FLOAT                                         │
    │       after reaching the maximum learning rate. (default: 0)             ││       The weight applied to taxonomic embeddings within the neural        │
    │ --training.barlowtwins.proj-head-dim INT                                 ││       network. (default: 0.1)                                             │
    │       Dimension of the projection head used in the Barlow Twins          ││ --training.simclr.get-taxout, --training.simclr.no-get-taxout             │
    │       architecture. The projection head is a small neural network that   ││       The switch for getting taxonomy embeddings. (default: False)        │
    │       maps the output of the main encoder to a space where the Barlow    ││ --training.simclr.bin-tax-emb, --training.simclr.no-bin-tax-emb           │
    │       Twins loss is applied. A larger proj_head_dim can allow for more   ││       Decide whether to use taxonomy features only to get the resulting   │
    │       complex transformations and potentially better performance, but it ││       bins. (default: False)                                              │
    │       also increases the number of parameters and computational cost of  ││ --training.simclr.hiddim INT                                              │
    │       the model. (default: 2048)                                         ││       The dimension of the hidden layers in the SimCLRNet architecture.   │
    │ --training.barlowtwins.weight-tau FLOAT                                  ││       This is used to project the embeddings into a lower-dimensional     │
    │       Length-precision exponent for the Barlow Twins loss. 0 reproduces  ││       space for contrastive learning. (default: 2048)                     │
    │       the unweighted loss exactly. 0.5 is the recommended operating      ││ --training.simclr.dropout FLOAT                                           │
    │       point; above 0.75 the effective batch size collapses. (default:    ││       Dropout rate for the neural network layers. This is used to prevent │
    │       0.0)                                                               ││       overfitting during training. (default: 0.2)                         │
    │ --training.barlowtwins.weight-clip-percentile FLOAT                      ││ --training.simclr.use-rscu, --training.simclr.no-use-rscu                 │
    │       Percentile cap on raw pair precision before tempering. (default:   ││       Enable regularised RSCU with automatic Pyrodigal GFF generation.    │
    │       99.0)                                                              ││       (default: False)                                                    │
    │ --training.barlowtwins.weight-per-contig-norm,                           ││ --training.simclr.codon-gff {None}|PATH                                   │
    │ --training.barlowtwins.no-weight-per-contig-norm                         ││       Optional precomputed table-11 CDS GFF3; also enables RSCU.          │
    │       Renormalise weights so each contig's pairs keep their unweighted   ││       (default: None)                                                     │
    │       total, so tau acts within contigs only. (default: True)            ││ --training.simclr.codon-prior FLOAT                                       │
    │ --training.barlowtwins.stratified-cap,                                   ││       (default: 5.0)                                                      │
    │ --training.barlowtwins.no-stratified-cap                                 ││ --training.simclr.codon-alpha FLOAT                                       │
    │       Guarantee every contig keeps one positive pair when the pair set   ││       (default: 0.05)                                                     │
    │       exceeds max_positive_pairs. False reproduces the uniform sampler,  ││ --training.simclr.codon-tau FLOAT                                         │
    │       which starved 7,423 of 131,042 contigs on a real run. (default:    ││       (default: 300.0)                                                    │
    │       True)                                                              ││ --training.simclr.codon-hidden-dim INT                                    │
    │ --training.barlowtwins.alpha-tax FLOAT                                   ││       (default: 64)                                                       │
    │       A small weight used to constrain taxonomy embedding fusion.        │╰───────────────────────────────────────────────────────────────────────────╯
    │       (default: 0.1)                                                     │╭─ clustering.leiden options ───────────────────────────────────────────────╮
    │ --training.barlowtwins.lambda-taxonomy FLOAT                             ││ --clustering.leiden.plastid, --clustering.leiden.no-plastid               │
    │       Weight of the masked multi-rank taxonomy prediction loss. Zero     ││       Whether to use plastid-specific seed generation and minimum bin     │
    │       disables the auxiliary loss while retaining taxonomy embedding     ││       size. (default: False)                                              │
    │       fusion. (default: 0.1)                                             ││ --clustering.leiden.longread, --clustering.leiden.no-longread             │
    ╰──────────────────────────────────────────────────────────────────────────╯│       Whether the input data is from long-read sequencing. This will      │
    ╭─ clustering options ─────────────────────────────────────────────────────╮│       impact the downstream binning choices of parameters and thresholds. │
    │ --clustering.plastid, --clustering.no-plastid                            ││       (default: False)                                                    │
    │       Whether to use plastid-specific seed generation and minimum bin    ││ --clustering.leiden.seed INT                                              │
    │       size. (default: False)                                             ││       (default: 42)                                                       │
    │ --clustering.longread, --clustering.no-longread                          ││ --clustering.leiden.contig-len INT                                        │
    │       Whether the input data is from long-read sequencing. This will     ││       Minimum contig length for seed generation. (default: 1000)          │
    │       impact the downstream binning choices of parameters and            ││ --clustering.leiden.cluster-min-length INT                                │
    │       thresholds. (default: False)                                       ││       Minimum contig length for phase-1 clustering. (default: 1000)       │
    │ --clustering.cluster-method {leiden,dbscan}                              ││ --clustering.leiden.CPM, --clustering.leiden.no-CPM                       │
    │       The clustering method to use. DBSCAN is DEPRECATED and will be     ││       Whether to use CPM (Constant Potts Model) for Leiden clustering     │
    │       removed in future versions. Use Leiden instead. (default: leiden)  ││       instead of RBER (Reichardt-Bornholdt) [DEPRECATED]. (default:       │
    ╰──────────────────────────────────────────────────────────────────────────╯│       False)                                                              │
    ╭─ clustering.dbscan options ──────────────────────────────────────────────╮│ --clustering.leiden.taxonomy-edge-factor FLOAT                            │
    │ --clustering.dbscan.plastid, --clustering.dbscan.no-plastid              ││       Genus conflict edge multiplier; 1.0 disables taxonomy refinement.   │
    │       Whether to use plastid-specific seed generation and minimum bin    ││       (default: 1.0)                                                      │
    │       size. (default: False)                                             ││ --clustering.leiden.threads {None}|INT                                    │
    │ --clustering.dbscan.longread, --clustering.dbscan.no-longread            ││       Optional additional cap on Leiden workers; automatic by default.    │
    │       Whether the input data is from long-read sequencing. This will     ││       (default: None)                                                     │
    │       impact the downstream binning choices of parameters and            ││ --clustering.leiden.max-workers INT                                       │
    │       thresholds. (default: False)                                       ││       Maximum concurrent Leiden runs; 0 selects from CPU and RAM budgets. │
    │ --clustering.dbscan.hdbscan, --clustering.dbscan.no-hdbscan              ││       (default: 0)                                                        │
    │       Use HDBSCAN instead of DBSCAN. [DEPRECATED: HDBSCAN is not         ││ --clustering.leiden.worker-memory-gb FLOAT                                │
    │       recommended for binning] (default: False)                          ││       Estimated peak additional GiB per Leiden worker; 0 estimates from   │
    │ --clustering.dbscan.core-bp {None}|INT                                   ││       graph size. (default: 0.0)                                          │
    │       Assembled bp required within eps for a contig to be a core point.  ││ --clustering.leiden.memory-reserve-fraction FLOAT                         │
    │       Portable across assembly sizes; set None to fall back to classic   ││       Fraction of remaining RAM reserved when selecting Leiden workers.   │
    │       contig-count min_samples. (default: 100000)                        ││       (default: 0.25)                                                     │
    │ --clustering.dbscan.min-bin-bp INT                                       ││ --clustering.leiden.sweep-config STR                                      │
    │       Discard candidate bins smaller than this. (default: 100000)        ││       Sweep configuration for Leiden clustering; 'default' or 'mini'.     │
    │ --clustering.dbscan.contig-len INT                                       ││       (default: default)                                                  │
    │       Contigs shorter than this are ignored for clustering. (default:    │╰───────────────────────────────────────────────────────────────────────────╯
    │       1000)                                                              │╭─ reducer options ─────────────────────────────────────────────────────────╮
    │ --clustering.dbscan.marker-hmm {None}|PATH                               ││ --reducer.use-pca, --reducer.no-use-pca                                   │
    │       Path to the .hmm file defining the marker vocabulary. Strongly     ││       Whether to apply PCA for dimension reduction. (default: False)      │
    │       recommended: without it, completeness is normalised by the markers ││ --reducer.use-umap, --reducer.no-use-umap                                 │
    │       that happened to hit this assembly and is not comparable between   ││       Whether to apply UMAP for dimension reduction. (default: False)     │
    │       runs. (default: /data/scratch/projects/punim1293/andy/binferno/bin ││ --reducer.use-pipeline, --reducer.no-use-pipeline                         │
    │       ferno/auxiliary/bacar_marker.hmm)                                  ││       Whether to apply a pipeline of PCA and UMAP for dimension           │
    │ --clustering.dbscan.archaeal-hmm {None}|PATH                             ││       reduction. (default: False)                                         │
    │       Optional second marker set; completeness takes the best domain.    ││ --reducer.default-dim INT                                                 │
    │       (default: None)                                                    ││       Default dimension for dimension reduction. (default: 32)            │
    │ --clustering.dbscan.max-marker-evalue FLOAT                              │╰───────────────────────────────────────────────────────────────────────────╯
    │       (default: 1e-05)                                                   │                                                                             
    │ --clustering.dbscan.recruit, --clustering.dbscan.no-recruit              │                                                                             
    │       Recruit leftover contigs into nearby bins. (default: True)         │                                                                             
    ╰──────────────────────────────────────────────────────────────────────────╯                                                                             
    ╭─ postprocessor options ──────────────────────────────────────────────────╮                                                                             
    │ --postprocessor.checkm-database PATH|STR                                 │                                                                             
    │       Path to CheckM database (default: '')                              │                                                                             
    │ --postprocessor.reuse-checkm-profile,                                    │                                                                             
    │ --postprocessor.no-reuse-checkm-profile                                  │                                                                             
    │       Reuse matching, successfully completed CheckM profiling steps.     │                                                                             
    │       (default: True)                                                    │                                                                             
    │ --postprocessor.write-checkm-quality-reports,                            │                                                                             
    │ --postprocessor.no-write-checkm-quality-reports                          │                                                                             
    │       Write CheckM QA summary reports; disable to run only marker QA     │                                                                             
    │       needed for selection. (default: True)                              │                                                                             
    │ --postprocessor.minbin-size INT                                          │                                                                             
    │       Minimum bin size for filtering contigs before clustering.          │                                                                             
    │       (default: 200000)                                                  │                                                                             
    ╰──────────────────────────────────────────────────────────────────────────╯                                                                             
    ╭─ reducer.umap options ───────────────────────────────────────────────────╮                                                                             
    │ --reducer.umap.n-neighbors INT                                           │                                                                             
    │       The number of neighbors parameter for UMAP. (default: 30)          │                                                                             
    │ --reducer.umap.min-dist FLOAT                                            │                                                                             
    │       The minimum distance parameter for UMAP. (default: 0.1)            │                                                                             
    ╰──────────────────────────────────────────────────────────────────────────╯                                                                             


We have five modules: feature, training, clustering, postprocessor and reducer. Each module has its own set of options, which can be accessed by running ``binferno --help``.

There are three options that are mandatory for binferno: ``contigs``, ``bam-dir`` and ``output-dir``. Other arguments are optional with defaults, users could make their own argument sets to setup a run to optimize the outcome. 

For each run, if the chosen training branch is fixed to one branch, e.g. SimCLR across three runs but with different subsettings, the output directory can be set to one directory. Otherwise we prefer separating different runs. 

Feature building
================
With TNF and coverage the most fundamental feature type, we also have some options for users to play with, such as the TNF epsilon used as a sentinel when normalizing the TNF vectors, and the coverage extraction type.

Taxonomy features is the novel modality we feature here, generated from mmseqs. Please see the ``Inputs and Outputs/输入和输出`` page for more messages. 

Training
==========
We have Barlow-Twins and SimCLR selected for training module. Barlow Twins are with smaller model size and hence with shorter runtime, users can decide to use when you want to analyse large chunk of data in limited time, with the performance relatively lower than SimCLR but still competitive across other binners. 

ESM-C is another novelty we introduce, its embeddings are merged with canonical features with residual connection prefered. It is supported by both SimCLR and Barlow Twins branch. 

Clustering
===========
We prefer leiden clustering over DBSCAN branch, as in previous benchmarkings with all settings tested, the leiden clustering could be more sensitive to the latents generated by contrastive learning models. While DBSCAN/HDBSCAN may perform better in latents generated by generative autoencoders (vae) such as LorBin, VAMB and TaxVAMB. 

With empirical knowledge, to accelerate the clustering process, we picked eight suites of parameters for the leiden clustering sweep and make it the ``mini`` option for the ``--clustering.sweep-config``. It may be a good start to generate HQ MAGs without time taken for running all sweeps. 

Postprocessing
==============
The postprocessing module writes MAGs to the output directory. We offer options for prokaryotic genome binning or eukaryotic plastid genome binning, this is achieved by using different marker sets for quality assessments and setting up the input contigs to cover onl those putative plastid contigs. 

Dimension reduction of output latents
===============

We have three options for dimension reductions: PCA, UMAP and the ``recommended``: pipeline-style reduction using PCA to firstly reduce dimension to 50 and then UMAP that reduces dimension to the selected output dimension (default: 32). Doing so would take a bit of time but reduces the computing consumption in clustering to build the graph and perform partitioning. 