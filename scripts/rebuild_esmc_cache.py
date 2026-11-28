#!/usr/bin/env python3
"""Rebuild only the frozen, residue-mean ESM-C cache; never retrain SimCLR.

Defaults recover the marine run. Run --dry-run first, or submit the companion
slurms/rebuild_marine_esmc.slurm on a GPU node. The .npz schema and fingerprint
are those of binferno.training.esmc.build_protein_latents.
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
RUN = WORKSPACE / 'CAMI_datasets/comparisons/simulated_coassemblies/marine_lr_gsa/binferno_esmc.mean.attn/simclr'


def view0_names(path):
    """Preserve original augmentation order and strip only the final .0 suffix."""
    names = []
    with Path(path).open() as handle:
        for line in handle:
            if line.startswith('>'):
                header = line[1:].split()[0]
                name, separator, view = header.rpartition('.')
                if separator != '.' or view != '0' or not name:
                    raise ValueError(f'Expected a view-0 FASTA header, got {header!r}')
                names.append(name)
    if not names or len(set(names)) != len(names):
        raise ValueError('View-0 FASTA must contain nonempty, unique contig names')
    return names


def cache_path(faa, output_dir, names, model, max_residues):
    # Keep identical to esmc.py, including the cache schema version and JSON format.
    fingerprint = hashlib.sha256()
    with faa.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            fingerprint.update(block)
    fingerprint.update(json.dumps([2, model, max_residues, names]).encode())
    return output_dir / f'esmc_{fingerprint.hexdigest()}.npz'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contigs', type=Path, default=WORKSPACE / 'CAMI_datasets/marine/gsa_pacbio/simulation_long_read/anonymous_gsa_pooled.fasta')
    parser.add_argument('--output-dir', type=Path, default=RUN / 'scg')
    parser.add_argument('--view0-fasta', type=Path, default=RUN / 'augmentation/augmented_fragments_view0.fasta')
    parser.add_argument('--model', choices=['esmc_300m', 'esmc_600m'], default='esmc_300m')
    parser.add_argument('--max-residues', type=int, default=1022)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--threads', type=int, default=12)
    parser.add_argument('--device', default='cuda', help='cuda, cuda:0, cpu, or auto')
    parser.add_argument('--expected-cache-hash', help='Abort before extraction if inputs differ from this original cache hash')
    parser.add_argument('--dry-run', action='store_true', help='Check inputs and fingerprint without importing ESM-C or writing files')
    args = parser.parse_args(argv)
    if not 1 <= args.max_residues <= 2046 or args.batch_size < 1 or args.threads < 1:
        parser.error('Require 1 <= max-residues <= 2046 and positive batch-size/threads')
    faa = args.output_dir / f'{args.contigs.name}.scg.faa'
    for path in (args.contigs, args.view0_fasta, faa):
        if not path.is_file():
            parser.error(f'Required existing input is missing: {path}')
    names = view0_names(args.view0_fasta)
    destination = cache_path(faa, args.output_dir, names, args.model, args.max_residues)
    if args.expected_cache_hash and destination.stem != f'esmc_{args.expected_cache_hash}':
        parser.error(f'Fingerprint mismatch: {destination.name}; check model, chunk size, FAA and contig order')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    logger = logging.getLogger('rebuild_esmc')
    logger.info('Contigs: %d; model: %s; max residues: %d; batch size: %d', len(names), args.model, args.max_residues, args.batch_size)
    logger.info('Existing ORFs: %s', faa)
    logger.info('Cache: %s (%s)', destination, 'reuse' if destination.exists() else 'rebuild')
    if args.dry_run:
        return destination

    # Ensure this checkout supplies the implementation, even without editable install.
    sys.path.insert(0, str(REPO))
    import numpy as np
    import torch
    from binferno.training.esmc import ESMCConfig, build_protein_latents

    config = ESMCConfig(enabled=True, model=args.model, max_residues=args.max_residues,
                        batch_size=args.batch_size, device=args.device)
    if not destination.exists() and args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Submit the companion SLURM job, or explicitly use --device cpu')
    torch.set_num_threads(args.threads)
    table = build_protein_latents(args.contigs, names, args.output_dir, args.threads, config, logger)
    if not destination.is_file():
        raise RuntimeError('Expected cache was not written; esmc.py fingerprint implementation may have changed')
    if (table.proteins.ndim != 2 or len(table.offsets) != len(names) + 1
            or table.offsets[0] != 0 or table.offsets[-1] != len(table.proteins)
            or np.any(np.diff(table.offsets) < 0)):
        raise RuntimeError('Invalid restored protein table')
    logger.info('Done: %d proteins, %d/%d contigs with ORFs, dimension %d',
                len(table.proteins), np.count_nonzero(np.diff(table.offsets)), len(names), table.proteins.shape[1])
    return destination


if __name__ == '__main__':
    main()
