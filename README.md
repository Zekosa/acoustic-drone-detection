# Acoustic Drone Detection Under Domain Shift

*Physics-based DSP, adaptive spectral estimation, CNN-guided feature discovery and pretrained acoustic models*

An experimental engineering project investigating the gap between in-domain acoustic detection and generalization to unfamiliar recording conditions. Rather than optimizing a single classifier, the study compares signal representations, calibration strategies and learned models under recording-group-aware evaluation.

## Scope
- Five benchmark datasets; 2,854 archived one-second evaluation windows and 353 dataset-specific groups. DDL is positive-only. The ITU training/validation corpus is separate from this count.
- Historical frozen classical DSP, supervised ML and CNN baselines; external transfer and domain-specific failure analysis.
- Background-informed and causal adaptive calibration; structured spectral power estimation and residual analysis.
- CNN-guided DSP feature hypotheses, normalization and domain-adversarial learning; frozen AST and CLAP representations and hybrid fusion.

## Selected results

| Reference | ITU AUC | Svanstrom AUC | SEU AUC | UaVirBASE AUC |
|---|---:|---:|---:|---:|
| Frozen V1 | 0.993 | 0.739 | 0.557 | 0.977 |
| Frozen harmonic | 0.980 | 0.848 | 0.552 | 0.848 |
| Local spectral estimator | 0.906 | 0.735 | 0.448 | 0.920 |

These are archived benchmark results from historical fixed scores, not symmetric leave-domain-out training. V1 was developed on ITU. Its false alarm rate rises from 0.67% on ITU to 89.71% on UaVirBASE at the frozen threshold, illustrating the difference between good ranking and a usable operating point.

A pooled pretrained neural–DSP ensemble reaches mean AUC 0.937 across the four binary benchmarks, while the same architecture family achieves much weaker discrimination when an entire target domain is excluded. No evaluated complete architecture meets the joint target of mean AUC ≥0.85, worst-domain AUC ≥0.75, PD ≥80% and PFA ≤5% in every binary domain.

## What the experiments establish
- Classical DSP remains a strong, interpretable reference under domain shift.
- Calibration with representative negative data can recover usable operating points, but autonomous adaptation risks absorbing persistent sources.
- Neural feature discovery can suggest useful physical features; the benefit over conventional selection is mixed.
- Pretraining improves certain transfer failures but preserves substantial domain information.
- Structured-source extraction does not establish drone identity or recover a unique background waveform.

## Limitations
All five datasets influenced development of later architectures; no blind sixth-domain evaluation. Window-level PFA is not an event-level deployment false alarm rate. Groups are not necessarily independent recording sessions. DDL does not support binary AUC or false alarm estimation. Real-time results are desktop measurements, not embedded certification. Four optional AST fine-tuning stages timed out.

## Reproduction status
The full experimental repository is being archived and documented. Exact requirements, data preparation instructions, numerical smoke tests, model provenance and artifact redistribution review must be completed before the public release. Do not interpret this draft as a deployment-ready detector.

## Selected Research Results

### 1. Classical DSP Benchmark
![DSP Benchmark](figures/01_dsp_benchmark.png)

### 2. Adaptive Background Calibration
![Adaptive Calibration](figures/02_adaptive_calibration.png)

### 3. Joint Source and Background Estimation
![Source Estimation](figures/03_source_estimation.png)

### 4. CNN Cross-Domain Generalization
![CNN Generalization](figures/04_cnn_generalization.png)

### 5. Pretrained Acoustic Models
![Pretrained Benchmark](figures/05_pretrained_benchmark.png)

### 6. Acoustic Representation and Domain Dependence
![Domain Dependence](figures/06_domain_dependence.png)

