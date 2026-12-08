# Experimental ensemble postprocessing

Default remains CheckM. New backends: membership and membership-galah. Use trusted original cluster_res/cluster_results.pkl and original assembly. Galah >=0.6.4 is required for reciprocal AF. CheckM2 1.1.0 should be in an isolated environment accessed through an executable wrapper. Plastid mode is unsupported for ensemble.

Defaults: 200000 bp, Jaccard 0.95, two candidates per anchor group, ANI 99.9%, reciprocal AF 90%, two per Galah group. Size is a cheap proxy, not quality; selection before QA can discard better bins. Greedy positive C-5T selection enforces disjoint contig sets and at most one selected bin per Galah group. No trimming. Empty protein candidates are excluded; unexplained missing scores fail. Raw reports and FASTAs are retained. Fresh output directories, no cache reuse.

```bash
export REPO=/path/to/ensemble_worktree
export CONTIGS=/path/to/assembly.fa
export CLUSTER_DIR=/path/to/original/cluster_res
export BINFERNO_ENV=/path/to/binferno_env
export OUT_DIR=/path/to/pilot
export GALAH_EXE=/path/to/galah
PILOT=1 sbatch --array=1-2%1 "$REPO/scripts/benchmark_ensemble.slurm"
python "$REPO/scripts/summarize_ensemble.py" "$OUT_DIR"
```

Review stage counts and total bases before running QA. Full benchmark in fresh OUT_DIR:
```bash
export OUT_DIR=/path/to/full_benchmark
export CHECKM_DB=/path/to/checkm_db
export CHECKM2_DB=/path/to/uniref100.KO.1.dmnd
export CHECKM2_EXE=/absolute/path/to/checkm2_wrapper.sh
sbatch --array=0-2%1 "$REPO/scripts/benchmark_ensemble.slurm"
# Three repeats: --array=0-8%1
python "$REPO/scripts/summarize_ensemble.py" "$OUT_DIR" --sample-id sample_0
```

Wrapper must have valid shebang and executable permissions, unset PYTHONPATH/PYTHONHOME, and exec conda run --no-capture-output -p ENV checkm2 "$@". Verify model-compatible dependencies and testrun.

GNU time MaxRSS is not necessarily aggregate process-tree memory. Use sacct -j JOBID --format=JobID,State,ElapsedRaw,MaxRSS,TotalCPU,ExitCode for step accounting. Prepare is outside timed srun. Compare final predictions with AMBER (sample ID must match):
```bash
amber.py -g ground_truth.binning -o amber_ensemble -l CheckM,Membership,Membership-Galah \
 "$OUT_DIR/checkm/rep_1/prediction.binning" \
 "$OUT_DIR/membership/rep_1/prediction.binning" \
 "$OUT_DIR/membership-galah/rep_1/prediction.binning"
```
CheckM2 scores are not ground truth. Compare recovery, purity, completeness, ARI, assigned bases and unassigned fraction. Pilot does not produce final MAGs.
