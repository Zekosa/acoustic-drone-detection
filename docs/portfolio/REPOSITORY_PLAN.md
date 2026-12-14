# Repository release plan

## Preserve before refactor
1. Create a private backup including the full repository and local results. Keep the existing `.git` history; do not overwrite or delete results.
2. Review untracked source and secrets; recover requirements files in UTF-8 separately. Stage reviewed source with an explicit allowlist; never stage data/results blindly. Commit a private research snapshot before changes.
3. Run `python -m pytest -q` in the original environment; retain output. The current two dedicated test files check elementary signal duration, levels, RMS and time axis; they are not a complete detector regression suite.

## Proposed target layout (not yet implemented)
```text
acoustic-drone-dsp/
  README.md
  pyproject.toml               # after dependency and packaging audit
  requirements/                # actual tested environment, optional neural dependencies
  src/acoustic_dsp/            # only after extracting stable, tested functions
  experiments/                 # reproducible entry points, preserve historical paths until tested
  tests/                       # unit + synthetic + score parity tests
  configs/                     # frozen definitions and manifest references
  docs/                        # report, methodology, data/license registry
  benchmarks/                  # selected aggregate results, protocol labels and provenance
  figures/                     # selected cleared figures
  research_archive/            # exploratory implementations, no raw data or model binaries
  data/                        # local only, gitignored
  results/                     # local only, gitignored
```
The original scripts currently use root-relative paths and cross-imports; moving them wholesale would risk breaking reproduction. Keep their paths in the snapshot; extract reusable functions incrementally and check frozen-score parity before moving entry points.

## Release gates
- Data and pretrained weights: verify licenses, source URLs, version/revision and attribution; distribute download instructions rather than raw recordings/weights until terms are confirmed. The ITU dataset note records CC BY 4.0, but this is not an independent legal verification.
- Environment: compare real requirements-lock.txt and requirements.txt with audit package list; recover encoding without changing dependencies.
- Evidence: keep historical fixed, locally calibrated, causal replay, pooled and held-domain protocol tables separate. Publish only selected aggregate metrics and cleared figures.
- Reproducibility: clean checkout, synthetic fixture, model-independent unit tests, original frozen decision parity, then a small real-data smoke run if permitted. No full retraining needed for documentation.
- Report: mathematical definitions and derivations from verified code, engineering decisions, comparative evidence, negative results, uncertainty, limitations and future work.
- Publication: human review of attribution, secrets, generated files, large files and all claims. No public push performed by this workbench.
