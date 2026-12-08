# Publish Binferno with conda

This is the 0.1.2 candidate recipe. CI builds the current checkout via `source: {path: ..}`. Before submitting to Bioconda, replace this source with an immutable release commit archive and its independently computed SHA256. Keep version 0.1.2 and build number 0 for the initial release.

All runtime dependencies are declared as conda dependencies. `bio-corgi` is no
longer required by current main. PyPI names are mapped to conda names:
`torch` -> `pytorch`, `igraph` -> `python-igraph`, and
`matplotlib` -> `matplotlib-base`. FragGeneScan and HMMER are installed too.
The recipe restricts scikit-learn to `>=1.7.2,<1.8`: the source currently imports
private sklearn helpers which no longer exist in newer releases. This intentionally
narrows the broader upstream metadata rather than allowing a broken installation.
ESM-C's SDK/weights and user-selected reference databases remain optional,
separate downloads. The initial validation platform is Linux x86_64.
`noarch: python` describes Binferno's package, not every dependency's availability.

## Build and test

Create the tooling environment and run the full build from the repository root:

```bash
conda create -n binferno-build --strict-channel-priority --override-channels \
  -c conda-forge -c bioconda python=3.11 conda-build
conda activate binferno-build
python -c "from conda_build import api; api.build('recipe', anaconda_upload=False, channel_urls=['conda-forge', 'bioconda'], override_channels=True)"
```

The candidate build uses the current checkout, installs without pip
dependency downloads, and tests the installed package outside the source tree.
Tests cover CLI/imports, bundled marker files, external executables, and the
existing pytest suite. CUDA-only and long-running tests retain their normal skip
conditions. No model weights are downloaded. This is not a full biological
benchmark or GPU validation.

The Conda packaging workflow performs this full build automatically, in addition
to Python sdist/wheel checks and recipe/metadata parity checks. It uploads the
result as `binferno-conda-package` in the workflow's artifacts. It never uploads
to Anaconda.org automatically. Successful rendering alone is not a build test.

## Publish through Bioconda (recommended)

1. Review and merge the packaging PR after the full conda CI build passes.
2. After merging, download the exact release commit archive, compute `sha256sum`, and replace the local source in `meta.yaml` with its URL and hash. Build the wheel and run `python scripts/check_conda_packaging.py dist/*.whl` (without `--candidate`) to enforce publication-source checks. Copy that immutable recipe into `recipes/binferno/meta.yaml` in your Bioconda fork. Never submit the local-path candidate recipe.
3. Run Bioconda lint/build checks and open a pull request in that repository.
   Bioconda review, merge and upload make the package publicly installable.

No Anaconda.org token is needed for a Bioconda recipe contribution. Adding this
recipe to Binferno's repository does not itself publish a package.

After acceptance/upload, users can run:

```bash
conda create -n binferno --strict-channel-priority --override-channels \
  -c conda-forge -c bioconda binferno
conda activate binferno
binferno --help
```

Do not advertise that command as available before the package appears in Bioconda.
A tagged source release is preferable for future versions; recompute the hash for
its exact archive rather than substituting a tag URL under an existing checksum.

## Optional personal Anaconda.org channel

The same built artifact can be uploaded to an account you control. Install
`anaconda-client` in a separate upload environment, authenticate using your own
credentials, then upload the exact tested package:

```bash
anaconda upload --user YOUR_CHANNEL /path/to/binferno-0.1.2-*.conda
```

Users then include `-c YOUR_CHANNEL` as well as conda-forge and Bioconda. An
Anaconda.org account/channel and authentication are required only for this path.
Never commit upload tokens. No upload has been configured or performed here.

References:
- https://bioconda.github.io/contributor/guidelines.html
- https://bioconda.github.io/contributor/workflow.html
