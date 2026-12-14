# Acoustic Drone Detection Under Domain Shift

**Physics-based DSP, adaptive spectral estimation, CNN-guided feature discovery and pretrained acoustic models**

Independent engineering research by Mohamad Abou Nasa | December 2026

How well does an acoustic drone detector transfer to an unfamiliar recording environment? This project investigates that question through classical signal processing, statistical detection, machine learning and pretrained audio representations. Rather than optimizing a single classifier, it examines **why detectors fail, how calibration affects their operating points, and which signal representations remain useful under domain shift**.

> Research portfolio, not a deployment-ready detector. The experiments were conducted on public-source datasets using an AI-assisted research and software-development workflow, with local execution and verification. Full clean-checkout reproduction and blind external validation remain open.

## Start here

| Resource | Description |
|---|---|
| [Executive summary (PDF)](docs/portfolio/Acoustic_Drone_Detection_Executive_Summary.pdf) | Concise overview for engineering managers and R&D teams |
| [Technical report (PDF)](docs/portfolio/Acoustic_Drone_Detection_Technical_Report.pdf) | 70 pages, 15 chapters: theory, implementations, experiments and limitations |
| [Technical presentation (PPTX)](docs/portfolio/Acoustic_Drone_Detection_Technical_Presentation.pptx) | Research methodology and principal findings |
| [Headline benchmark](benchmarks/headline_metrics.csv) | Selected numerical results |
| [Consolidated benchmark](benchmarks/benchmark_long.csv) | Metrics with evaluation protocols and source references |
| [Reproducibility guide](docs/portfolio/REPRODUCIBILITY.md) | Verified environment, tests and experimental entry points |
| [Third-party sources](docs/portfolio/THIRD_PARTY_SOURCES.md) | Attribution and redistribution boundaries |

## Research scope

Five benchmark datasets; **2,854 archived one-second evaluation windows** across 353 dataset-specific groups. This count excludes the separate ITU training/validation corpus and additional consecutive-recording experiments.

| Dataset | Drone windows | Background / interference windows | Groups |
|---|---:|---:|---:|
| ITU | 674 | 150 | 13 |
| Svanstrom | 300 | 590 | 89 |
| DDL (positive only) | 200 | 0 | 36 |
| SEU | 112 | 112 | 83 |
| UaVirBASE | 512 | 204 | 132 |
| **Total** | **1,798** | **1,056** | **353** |

The research progresses through classical DSP (spectral power, harmonic structure, autocorrelation), supervised ML and CNNs; external transfer and failure analysis; background-informed and causal adaptive calibration; structured spectral estimation; CNN-guided DSP feature discovery; domain-adversarial learning; and frozen AST/CLAP representations with hybrid fusion.

## Principal findings

- **Representation and calibration are separate problems.** The original V1 detector achieves AUC 0.977 on UaVirBASE but produces 89.71% false positives at its frozen threshold.
- **Classical DSP remains competitive.** Harmonic and spectral representations provide interpretable reference scores, even after testing more complex neural models.
- **Adaptation has limits.** Representative negative data can improve calibration, while causal background adaptation can absorb persistent sources.
- **Learned feature discovery is useful but mixed.** CNNs identify candidate DSP features; their benefit over conventional selection varies by domain.
- **Pretraining improves some transfer failures, not all.** AST and CLAP embeddings retain substantial recording-domain information.

## Selected numerical results

Historical fixed-score discrimination on the four binary benchmark datasets:

| Reference | ITU AUC | Svanstrom AUC | SEU AUC | UaVirBASE AUC |
|---|---:|---:|---:|---:|
| Frozen V1 | 0.993 | 0.739 | 0.557 | 0.977 |
| Frozen harmonic | 0.980 | 0.848 | 0.552 | 0.848 |
| Local spectral estimator | 0.906 | 0.735 | 0.448 | 0.920 |

These are historical fixed-score results, not a symmetric leave-one-domain-out training comparison. V1 was developed on ITU. At its frozen threshold, window-level PFA changes from 0.67% on ITU to 89.71% on UaVirBASE.

A pooled pretrained neural-DSP ensemble reaches mean AUC 0.937 across the four binary domains on held-out recording groups. Performance is much weaker when the entire target domain is excluded from training and calibration. **No evaluated complete architecture meets the joint research targets** of mean AUC >= 0.85, worst-domain AUC >= 0.75, PD >= 80% and PFA <= 5% in every binary domain.

See the [consolidated benchmark](benchmarks/benchmark_long.csv) and [technical report](docs/portfolio/Acoustic_Drone_Detection_Technical_Report.pdf) for protocol-specific results and the distinction between historical, pooled, locally calibrated and held-domain evaluation.

## Selected research figures

### Classical DSP benchmark

![Classical DSP benchmark](figures/01_dsp_benchmark.png)

Fixed representations compared across archived domains; discrimination does not by itself establish a transferable operating threshold.

### Adaptive background calibration

![Adaptive calibration](figures/02_adaptive_calibration.png)

Background-informed calibration with recording-group separation. This is not equivalent to fully autonomous detection.

### Joint source and background estimation

![Source estimation](figures/03_source_estimation.png)

Synthetic spectral-power decomposition tests the structured-source estimation model. It does not demonstrate unique waveform recovery or drone identification.

### CNN cross-domain generalization

![CNN generalization](figures/04_cnn_generalization.png)

Comparison of raw, gain-normalized, augmented and domain-adversarial learning.

### Pretrained acoustic models

![Pretrained benchmark](figures/05_pretrained_benchmark.png)

Cross-domain transfer using pretrained audio representations and hybrid architectures.

### Acoustic representation and domain dependence

![Domain dependence](figures/06_domain_dependence.png)

Within-class dataset-identification probes reveal domain information retained in acoustic embeddings.

## Repository guide

| Location | Purpose |
|---|---|
| `*.py` (repository root) | Historical research scripts and experiment entry points; preserved in place to maintain dependencies |
| `tests/` | Basic numerical unit tests |
| `benchmarks/` | Consolidated aggregate metrics and dataset counts |
| `figures/` | Selected research plots |
| `docs/portfolio/` | Reports, editable report chapters, presentation and reproduction documentation |
| `requirements-final.txt` | Recorded reference package versions, not a validated cross-platform lockfile |

Raw audio, local experiment outputs, neural embedding caches and model checkpoints are not included. Obtain third-party resources from the original publishers under their applicable terms.

## Verification and reproducibility

Reference environment: Windows, Python 3.14.0, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, CPU PyTorch 2.15.0+cpu and Transformers 5.27.1.

The existing local environment passed the following checks, including **7/7 numerical unit tests**:

```powershell
python --version
python -m pip check
python -m pytest tests/ -v
```

Run these checks only after preparing a compatible environment. They do not reproduce the archived detector benchmark. Later research scripts require earlier local artifacts and dataset preparation; a complete clean-checkout reproduction is not yet verified. See the [reproducibility guide](docs/portfolio/REPRODUCIBILITY.md) before running experiments.

## Limitations

All five datasets influenced later development decisions; there is no blind sixth-domain evaluation. Groups are not necessarily independent recording sessions. DDL is positive-only and cannot support binary AUC or PFA. Window-level PFA is not an event-level deployment false alarm rate. Structured-source extraction does not establish drone identity or recover a unique background waveform. Desktop timing is not embedded certification. Four optional AST fine-tuning stages timed out, so conclusions about backbone fine-tuning remain limited. Potential overlap with the original pretraining corpora has not been ruled out.

## Attribution and release status

This independent research is not affiliated with dataset creators or model publishers. Consult the [third-party sources and publication boundaries](docs/portfolio/THIRD_PARTY_SOURCES.md) for attribution and outstanding permissions checks. The project is a research-release candidate; public redistribution and code licensing remain subject to the owner's final review. No permission to redistribute upstream recordings or pretrained weights is implied.

## Scientific Publication and Citation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25208237.svg)](https://doi.org/10.5281/zenodo.25208237)

The scientific preprint and supplementary technical report are openly available through Zenodo.

### Cite this research

M. Abou Nasa, "Acoustic Drone Detection Under Domain Shift: A Comparative Study of Physics-Based DSP, Adaptive Estimation, and Learned Acoustic Representations," Zenodo, Dec. 2026. doi: 10.5281/zenodo.25208237.

https://doi.org/10.5281/zenodo.25208237

Publication status: Independent scientific preprint, not peer-reviewed.

