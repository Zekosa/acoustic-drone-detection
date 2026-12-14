# Technical report — proposed evidence-led structure

1. Executive summary: objectives, contributions and unsolved generalization.
2. Acoustic propagation and physical signal model; harmonic and broadband energy, interference, source/background identifiability.
3. Dataset provenance, class definitions, grouping, preprocessing, archive selections and leakage controls.
4. Detection theory: PD/PFA, ROC/AUC, threshold selection, calibration, uncertainty and window versus event definitions.
5. Classical DSP pipeline: spectral transforms, harmonic/ACF/temporal features, V1 and frozen reference selection.
6. Classical supervised learning and scratch CNN comparisons; ITU results and original external transfer.
7. Failure analysis: gain/channel response, replay, helicopter, score distributions and threshold mismatch.
8. Task-aware processing and adaptive background calibration; causal replay versus natural sequences.
9. Structured-source PSD estimation, residual features, synthetic controls and matched-recording audit.
10. CNN-guided feature discovery, attribution limits, conventional DSP control and frequency-band findings.
11. Domain-invariant learning, two-seed results, class-conditional domain probe and perturbation tests.
12. Pretrained AST/CLAP, hybrid probes, source-only architecture selection, timed-out tuning and evidence of domain dependence.
13. Consolidated benchmark separated by protocol; paired group uncertainty, timing and trade-offs.
14. Reproducibility and software verification, source/model/data provenance, open limitations.
15. Conclusions and future independent validation.

Use `evidence_registry.csv` to trace core numerical claims. The campaign inventory identifies earlier studies for a second pass through their source and exact experimental definitions. This is an outline, not the finished report.
