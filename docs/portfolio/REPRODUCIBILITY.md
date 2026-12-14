# Reproducibility guide

Acoustic Drone Detection Under Domain Shift — research release preparation, 14 December 2026.

## 1. Verified reference environment

The recorded environment is Windows, Python 3.14.0, CPU PyTorch 2.15.0+cpu, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1, scikit-learn 1.9.1, Transformers 5.27.1 and pytest 9.2.0. The complete installed-package inventory is `requirements-final.txt` at commit `88d708b`. The original `requirements.txt` and `requirements-lock.txt` are historical snapshots.

The original research implementation is preserved at commit `600ce68`. Release documentation is maintained on `portfolio-release`.

The final local environment passed `python -m pip check` and all seven existing numerical unit tests. A fresh installation and complete clean-checkout reproduction have not yet been verified. In particular, the `+cpu` PyTorch build may require a separate package index. Do not treat `requirements-final.txt` as a tested cross-platform installation recipe or replace an existing working environment with it.

## 2. Basic verification (no research data required)

From the repository root, using the established environment:

```powershell
python --version
python -m pip check
python -m pytest tests/ -v
```

Expected reference: seven passing tests covering signal duration, sinusoidal RMS, silence, constant signals, amplitude and time-axis consistency. These are unit checks, not a validation of all detector performance.

## 3. Synthetic campaign checks

The following entry points expose explicit synthetic self-test modes. Run from the repository root with the research dependencies installed. These checks are optional for ordinary readers; they do not require the complete datasets or pretrained checkpoints.

```powershell
python evaluate_final_acoustic_dsp_study.py --self-test
python evaluate_cnn_feature_discovery.py --selftest
python evaluate_domain_invariant_acoustic_features.py --selftest
python evaluate_ultimate_acoustic_transfer.py --selftest
```

The last check uses mock pretrained embeddings, not actual AST/CLAP inference. These commands exercise numerical and integration paths; they do not reproduce the archived real-data benchmark. The entry points and flags were inspected in the audited source code. The complete set has not been rerun as part of this packaging step.

## 4. Data and archived evidence

| Dataset | Evaluation windows | Groups |
|---|---:|---:|
| ITU | 824 | 13 |
| Svanstrom | 890 | 89 |
| DDL (positive only) | 200 | 36 |
| SEU | 224 | 83 |
| UaVirBASE | 716 | 132 |
| Total | 2,854 | 353 |

See `docs/dataset.md` for the original ITU source, revision, partitions and preparation scripts. Its early development protocol is historical: all five evaluation datasets subsequently influenced later exploratory research decisions. The counts above refer to the archived evaluation benchmark, not all available training or consecutive recordings.

Local data, derived waveforms, pretrained weights and experimental caches are deliberately excluded from Git. Later scripts expect earlier experiments' manifests, features, scores and hash records; they cannot be executed on a fresh checkout with only the published aggregate CSV tables. For example, the CNN loader verifies the adaptive-study feature inventory and the frozen UaVirBASE manifest and PCM cache before reading audio. The final DSP campaign also expects the local `data/external/uavirbase/Microphone_array.zip` for consecutive-recording analysis.

Preserve `data/`, `results/`, and the local portfolio workbench separately from Git. Dataset and model redistribution permissions, complete acquisition instructions and a clean-room artifact restoration procedure are pending review. Do not upload audio, model checkpoints or unrestricted copies of cached data merely to make a run convenient.

## 5. Inspect the results without training

- `benchmarks/dataset_inventory.csv`: archived benchmark composition.
- `benchmarks/headline_metrics.csv`: selected report results.
- `benchmarks/benchmark_long.csv`: consolidated metrics with protocol and source references.
- `figures/`: selected research plots.
- `docs/portfolio/REPORT_OUTLINE.md`: planned technical report.

Original aggregate source tables and the evidence registry remain in the private `acoustic_portfolio_workbench/` until reviewed for publication. The release still needs a self-contained, publishable evidence chain. AUC, PD and PFA must be compared within the applicable evaluation protocol. DDL supports positive-class detection estimates, not binary AUC or false alarm estimates.

## 6. Optional real-data campaign entry points (reference only)

These are historical research entry points, not instructions to execute them now. Use the existing verified local repository and restore all prerequisites first. Keep original results untouched; prefer a separate output directory where supported. The final DSP script refuses to run if its fixed output folder already exists.

```powershell
python evaluate_cnn_feature_discovery.py --out results/reproduction_cnn
python evaluate_domain_invariant_acoustic_features.py --out results/reproduction_domain
python evaluate_ultimate_acoustic_transfer.py --out results/reproduction_transfer --hours 6
```

The ultimate campaign may download public AST and CLAP checkpoints and requires their compatible local dependencies. The previous run completed the main frozen-embedding campaign; four optional AST fine-tuning stages timed out. A six-hour budget is not a promise of complete fine-tuning. The optional external validation manifest was not supplied in that run. Do not assume newly downloaded checkpoints, other hardware or different dependencies reproduce bit-identical results.

## 7. Release gates still open

- Verify redistribution rights and dataset/model attribution.
- Document full acquisition and derived-artifact dependency order.
- Make selected evidence and its provenance self-contained for public readers.
- Test a clean installation and synthetic entry points on a fresh checkout.
- Verify full real-data reproduction separately if the required artifacts and resources are available.
- Keep the limits of exploratory held-domain evaluation explicit; no blind sixth-domain or deployment certification is claimed.
