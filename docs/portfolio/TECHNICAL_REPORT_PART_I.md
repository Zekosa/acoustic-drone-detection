# Acoustic Drone Detection Under Domain Shift

*An experimental investigation of physics-based DSP, adaptive estimation, CNN-guided feature discovery and pretrained acoustic models*

**Technical report — Part I: Problem formulation, physical foundations and evaluation methodology**  
Research release draft | 14 December 2026  
Reference implementation: `600ce68`; release branch: `portfolio-release`.

This part contains Chapters 1–4 of the planned report. The mathematical models are explanatory engineering foundations; they are not claims that the recordings satisfy every modeling assumption. Numerical results are drawn from the archived experiments. Dataset and model redistribution permissions, full fresh-install reproduction, and publication review remain open.

## Contents

1. Executive summary and research questions
2. Acoustic propagation and physical signal model
3. Dataset composition, preprocessing and provenance
4. Statistical detection and evaluation methodology

---

## 1. Executive summary and research questions

### 1.1 Motivation

Acoustic detection is a passive sensing problem: infer whether a source of interest is present using the pressure waveform captured by a microphone. A rotating propulsion system can produce periodic spectral structure, broadband radiation, and time-dependent acoustic characteristics. Those signatures coexist with environmental sounds, recording-channel effects and interfering sources. A detector that learns distinctive signatures in one collection may instead have learned the microphone, recording level or environment associated with its labels.

The central engineering question of this project is therefore not simply whether a classifier can distinguish drone and non-drone clips. It is whether the evidence used for that decision remains discriminative in unfamiliar recording conditions, and whether a decision threshold developed elsewhere remains usable. The study treats representation transfer and threshold transfer as separate problems.

### 1.2 Research scope

The archived benchmark contains 2,854 one-second windows from five datasets, comprising 1,798 drone windows and 1,056 negative windows. The 353 grouping identifiers represent dataset-specific recording or interval groupings, not 353 independently sampled field trials. Four datasets support binary evaluation; the DDL subset contains drone examples only. Additional training/validation data and selected consecutive recordings are not included in these counts.

The experimental programme progresses from spectral analysis and conventional detection to supervised learning, external transfer, source-aware and adaptive processing, structured spectral estimation, neural feature attribution, domain-adversarial training, and transfer learning with Audio Spectrogram Transformer (AST) and Contrastive Language–Audio Pretraining (CLAP). It retains negative findings and fixed historical baselines to expose the assumptions behind the observed performance.

### 1.3 Questions and evidence criteria

| Research question | Evidence required |
|---|---|
| Do physically interpretable acoustic features discriminate the classes? | Feature distributions, ROC curves, frozen-threshold metrics and external transfer |
| Does good discrimination imply reliable detection? | Joint detection and false-alarm probabilities at an unchanged operating threshold |
| Can adaptive calibration reduce threshold mismatch? | Group-separated calibration and causal, label-free sequence tests, with warm-up accounting |
| Can structured-source estimation isolate useful acoustic evidence? | Synthetic truth controls, nonnegative power accounting and real-recording diagnostics |
| Can learned models suggest better DSP features? | Source-calibration-only feature selection, matched conventional control and held-domain evaluation |
| Does reducing domain information improve transfer? | Within-class domain probes, perturbation tests, paired model comparisons and seed sensitivity |
| Does large-scale pretraining resolve domain shift? | Frozen pretrained representations, matched source-trained probes, hybrid models and excluded-domain evaluation |

### 1.4 Headline findings

The historical V1 DSP score is a useful illustration of the project's main problem. Its discrimination is strong on both ITU and UaVirBASE, but its fixed operating threshold behaves very differently across them.

| Domain | V1 ROC-AUC | V1 detection probability | V1 false alarm probability |
|---|---:|---:|---:|
| ITU | 0.9926 | 89.76% | 0.67% |
| Svanstrom | 0.7390 | 95.33% | 91.53% |
| SEU | 0.5572 | 36.61% | 37.50% |
| UaVirBASE | 0.9766 | 100.00% | 89.71% |
| DDL (positive only) | N/A | 59.50% | N/A |

*Table 1.1. Historical archived V1 results; ITU is its development domain. Fixed score threshold, not a symmetric leave-domain-out training comparison. Source: `final_dsp_features`, protocol `archive`, method `V1` in the consolidated benchmark.*

![Archived DSP discrimination](../../figures/01_dsp_benchmark.png)

*Figure 1.1. Archived discrimination of selected physical representations. The figure concerns ranking performance; it does not establish a transferable decision threshold.*

The final pretrained neural–DSP ensemble attained mean ROC-AUC 0.9366 across the four binary domains in pooled recording-group-held-out evaluation, but approximately 0.5955 when the entire target domain was excluded. The latter is not a failure of group separation: it is evidence that familiar-domain and unseen-domain evaluation answer different questions. A frozen pretrained AST representation with a source-trained PCA-based classifier reached mean held-domain AUC 0.6892, compared with approximately 0.5805 for the earlier domain-adversarial CNN. Different architectures and training procedures prevent attributing the entire difference to pretraining alone.

No fully evaluated architecture satisfied all research targets jointly: mean binary-domain AUC at least 0.85, worst-domain AUC at least 0.75, detection probability at least 80% and false alarm probability at most 5% in every binary domain, without target-domain threshold calibration. These are exploratory research objectives, not deployment requirements. The work does not claim a universally reliable detector.

### 1.5 Contributions and boundaries

The main contribution is an evidence-led comparison of physical, statistical and learned acoustic representations under domain shift. The experiments distinguish strong discrimination from transferable calibration, examine adaptation under persistent signals, test structured spectral source estimates against synthetic controls, and translate neural feature sensitivity into interpretable DSP hypotheses. A recurring lesson is that increased model complexity does not necessarily remove recording-domain information.

The five datasets have all influenced subsequent research decisions. Although later held-domain experiments exclude the target domain within their individual training and calibration partitions, those experiments are development-exposed at the project level. A genuinely blind sixth-domain test was not performed. Four optional AST fine-tuning stages timed out; conclusions about pretrained models chiefly concern frozen embeddings and lightweight classifiers. No live field deployment, embedded certification or multi-microphone localization is claimed.

---

## 2. Acoustic propagation and physical signal model

### 2.1 From acoustic pressure to sampled waveform

Let $s_j(t)$ denote the acoustic source waveform of source $j$, and let $h_j(t)$ describe the propagation and microphone response associated with that source. An idealized locally time-invariant observation model is

$$
y(t)=\sum_j (h_j*s_j)(t)+v(t),
$$

where $*$ denotes convolution and $v(t)$ represents residual environmental and electronic noise. A digitizer samples and quantizes the received signal, producing an array $x[n]$. A more detailed model could include time-varying propagation, automatic gain control, saturation and nonlinear microphone behavior. The convolution model is only an approximation over a short observation interval.

In free-field far-field propagation from an ideal point source, pressure amplitude is approximately proportional to $1/r$ and intensity to $1/r^2$. Changing range from $r_1$ to $r_2$ therefore changes ideal pressure level by

$$
\Delta L_p=-20\log_{10}(r_2/r_1)\quad\text{dB}.
$$

Doubling range gives approximately −6.02 dB. Actual rotor noise is directional, the environment can be reflective, and the microphone transfer function can change the observed spectrum. The project does not estimate distance from this simplified law or infer calibrated sound pressure from uncalibrated digital levels.

### 2.2 Periodic rotor-related acoustic structure

A conceptual rotating-source representation is

$$
s(t)=\sum_{k=1}^{K} A_k(t)\cos(2\pi k f_0t+\phi_k(t))+u(t),
$$

where $f_0$ is a candidate fundamental, $A_k(t)$ and $\phi_k(t)$ represent amplitude and phase variation, and $u(t)$ is a broadband component. For an ideal rotor with $B$ blades rotating at $R$ revolutions per minute, its blade-passing frequency is $f_{\mathrm{BPF}}=BR/60$. For example, two blades at 6,000 RPM yield 200 Hz. Multiple rotors can have different speeds, and measured acoustic peaks may be harmonics, subharmonics, modulation products or unrelated environmental tones. Consequently, an inferred harmonic-comb fundamental is not automatically a measured blade-passing frequency or rotor speed.

Harmonic processing attempts to detect the repeated spectral spacing rather than depend entirely on the strength of one frequency bin. Its limitation is physical non-uniqueness: helicopters and other periodic machinery can produce harmonic structures too. Broadband evidence can complement periodicity, but broadband power is also affected by environmental noise and recording gain.

### 2.3 Sampling, digital level and power

The common archived waveform representation uses a one-second mono interval at 22,050 samples/s. The Nyquist frequency is 11,025 Hz. Sampling a physical signal without adequate anti-alias filtering allows content above Nyquist to fold into the digital band. Resampling and channel selection are therefore part of the measurement pipeline, not neutral bookkeeping.

For $N$ real digital samples normalized to full-scale amplitude 1,

$$
x_{\mathrm{RMS}}=\sqrt{\frac{1}{N}\sum_{n=0}^{N-1}x[n]^2},\qquad
L_{\mathrm{dBFS}}=20\log_{10}(x_{\mathrm{RMS}}).
$$

A unit-amplitude sinusoid has RMS $1/\sqrt{2}$, or approximately −3.01 dBFS under this amplitude reference. A zero-amplitude signal has zero RMS and an ideal logarithmic level of negative infinity; implementations may use numerical floors. A change in digital gain $g$ changes RMS by $|g|$ and power by $g^2$, so both amplitude-based and power-based logarithmic levels shift by $20\log_{10}|g|$. These relationships motivate the project's gain stress tests and normalization experiments.

An uncalibrated waveform expressed in dBFS does not establish absolute sound pressure level in dB SPL. Absolute band power can still be statistically useful, but a transferable detector cannot assume the same recording gain or microphone sensitivity everywhere.

### 2.4 Spectral representation and frequency resolution

For frame $m$, window $w[n]$, frame length $L$, hop $H$ and FFT length $N_F$, the short-time Fourier transform is

$$
X[m,k]=\sum_{n=0}^{L-1}x[n+mH]w[n]\exp(-j2\pi kn/N_F).
$$

The frequency-bin spacing is $\Delta f=f_s/N_F$. It is distinct from effective spectral resolution, which also depends on the observation length and window main-lobe width. Zero-padding alone produces denser frequency samples, not additional independent resolving power.

| FFT length | Bin spacing at 22,050 Hz | Example use in the study |
|---:|---:|---|
| 1,024 | 21.53 Hz | Initial CNN spectral maps |
| 2,048 | 10.77 Hz | Local and joint Welch PSD estimation |
| 4,096 | 5.38 Hz | Fine low-frequency feature investigation |

For the joint spectral estimator, the implementation uses Hann-windowed Welch PSD estimation with 2,048 samples per segment and 1,536 samples overlap. For real data, a correctly scaled one-sided density integrates approximately to the corresponding windowed and averaged mean-square power. In general, a band-energy feature can be defined as

$$
E_{[a,b)}=\sum_{k:a\le f_k<b}\widehat P[k]\Delta f.
$$

Absolute logarithmic band energy uses $10\log_{10}(E+\epsilon)$; a relative band feature instead uses $E/(E_{\mathrm{ref}}+\epsilon)$. With common linear gain and negligible numerical floors, the relative feature cancels gain. It does not cancel frequency-dependent channel changes, source-to-background ratio variation, clipping or other distortions. The exact feature definitions vary between experiments; later chapters will distinguish each implemented feature from these general formulas.

### 2.5 Time-domain periodicity

The sample autocorrelation of a mean-removed frame can be expressed in normalized form as

$$
\rho[\ell]=\frac{\sum_{n=0}^{N-1-\ell}\tilde x[n]\tilde x[n+\ell]}{\sum_{n=0}^{N-1}\tilde x[n]^2},\qquad \tilde x[n]=x[n]-\bar x.
$$

This is one possible finite-record normalization; the exact implementation and lag constraints determine its behavior. A periodically repeating waveform can exhibit a correlation peak near lag $\ell_0=f_s/f_0$, suggesting $f_0\approx f_s/\ell_0$. With multiple periodic components, dominant harmonics or noise, the detected lag need not correspond to the same fundamental inferred from a spectral comb. Agreement between two estimators is a hypothesis to test, not a guarantee of source identity.

### 2.6 Background and structured source: an identifiability limitation

For a simplified mixture $x=s+b$, the complex spectrum is $X=S+B$. Its power is

$$
|X|^2=|S|^2+|B|^2+2\operatorname{Re}(SB^*).
$$

The cross term can vanish in expectation under suitable uncorrelated-source assumptions, permitting an approximate additive power model. It need not vanish for an individual window. Even in the additive case, one measured spectrum cannot uniquely determine two unknown spectra without additional assumptions.

The project's structured spectral estimator addresses a narrower problem: construct a local background-like reference, detect harmonic excess and assign nonnegative power to a structured component. Its residual is observed power minus the estimated component. Conservation of power follows from the construction and is not proof of correct physical separation. Broadband drone energy can remain in the residual, while a non-drone periodic interferer can be assigned to the structured component. The later synthetic and real-data estimation chapters investigate precisely these ambiguities.

---

## 3. Dataset composition, preprocessing and provenance

### 3.1 Original development dataset

The recorded primary dataset is ITU ARIS Lab Acoustic Drone Dataset version 1.0.0, repository `imm61/itu-aris-lab-acoustic-drone-dataset`, recorded revision `c17df31a416412b245f371f127716de3db679c0f`. The original dataset documentation records DOI `10.5281/zenodo.22682339` and CC BY 4.0; these are repository-recorded metadata, not an independent current license audit. The original waveform encoding is mono 16-bit PCM, 22,050 Hz, one second. Metadata reports 50% segment overlap.

| Partition | Drone | Background | Total | Groups |
|---|---:|---:|---:|---:|
| Training | 3,144 | 700 | 3,844 | 30 |
| Validation | 673 | 150 | 823 | 12 |
| Test | 674 | 150 | 824 | 13 |
| Total | 4,491 | 1,000 | 5,491 | 55 |

*Table 3.1. Recorded original ITU corpus and published partitions; source: `docs/dataset.md` in the audited repository.*

The initial dataset verification recorded zero group intersections across partitions, zero overlapping drone intervals across partitions, no duplicate manifest filenames, and ten downloaded clips passing audio-format and checksum checks. These early checks do not prove all clips were independently recorded. The documentation identifies a common recording session, moderate annotation agreement, class imbalance and incomplete independent verification of background temporal separation. Thus the original ITU test is a within-collection test, not a test of independent recording sessions or a new microphone.

### 3.2 Archived five-dataset benchmark

| Dataset | Drone | Negative | Groups | Total |
|---|---:|---:|---:|---:|
| ITU | 674 | 150 | 13 | 824 |
| Svanstrom | 300 | 590 | 89 | 890 |
| DDL | 200 | 0 | 36 | 200 |
| SEU | 112 | 112 | 83 | 224 |
| UaVirBASE | 512 | 204 | 132 | 716 |
| **Total** | **1,798** | **1,056** | **353** | **2,854** |

*Table 3.2. Archived evaluation inventory, not the complete upstream datasets. Source: `benchmarks/dataset_inventory.csv`.*

Negative labels are operational definitions, not a single homogeneous acoustic class. Svanstrom includes helicopter and ordinary background examples; SEU includes controlled replay and real background negatives, with quiet and urban outdoor drone positives. The DDL subset is positive-only. The UaVirBASE archived selection contains 128 positive recording groups and four negative recording groups. Thus 204 background windows from UaVirBASE are not equivalent to 204 independent background recording conditions. The use of a replay as a negative is appropriate for the defined live-source-versus-interference task, but single-channel acoustic evidence alone may be fundamentally ambiguous if a replay faithfully reproduces the signal of interest.

The common one-second mono analysis representation does not imply identical upstream recording formats or measurement geometry. The UaVirBASE consecutive-recording experiments use a separately selected subset and channel 0, with individual complete one-second blocks converted to the common representation. Those sequences and constructed episodes are reported separately from the 2,854 archived windows. Dataset acquisition URLs, selection manifests, source checksums and licensing need a dedicated provenance appendix before public redistribution.

### 3.3 Group separation and leakage control

Overlapping windows from the same recording can share almost identical spectral content. Randomly assigning them to different partitions allows a classifier to exploit source- or recording-specific information and can produce optimistic results. Partitioning by the provided group identifiers reduces this problem.

For sets of group keys $G_{\mathrm{train}}$, $G_{\mathrm{cal}}$ and $G_{\mathrm{eval}}$, the intended disjointness constraint is

$$
G_{\mathrm{train}}\cap G_{\mathrm{cal}}=G_{\mathrm{train}}\cap G_{\mathrm{eval}}=G_{\mathrm{cal}}\cap G_{\mathrm{eval}}=\varnothing.
$$

Keys are qualified by dataset in later pooled experiments. Group definitions are dataset-specific, and satisfying these set intersections does not prove complete upstream recording independence. Feature extraction, fitted scaling, feature selection and threshold calibration must also respect their stated training/calibration partitions. The final campaigns verify recorded partitions and preserve their split manifests. They cannot retrospectively make the five development-exposed collections blind to the overall research process.

---

## 4. Statistical detection and evaluation methodology

### 4.1 Hypotheses, scores and decisions

The binary task defines $H_0$ as an observation labelled background or interference and $H_1$ as an observation labelled drone. A detector maps an observation $x$ to a scalar score $z=g(x)$. For the decision rules examined here, a higher score means more evidence for $H_1$:

$$
\widehat H=\begin{cases}H_1,&z>\tau,\\H_0,&z\le\tau.\end{cases}
$$

In a classical likelihood-ratio detector with fully known class-conditional probability densities, the statistic $p(x|H_1)/p(x|H_0)$ is compared against a threshold. The Neyman–Pearson formulation chooses a test to maximize detection probability subject to a specified false alarm constraint. Our empirical spectral margins and learned classifier scores are not generally exact likelihood ratios. The Neyman–Pearson objective motivates their evaluation rather than proving their optimality.

### 4.2 Detection and false alarm probabilities

With TP, FN, FP and TN denoting window counts, the empirical operating-point estimates are

$$
\widehat P_D=\frac{TP}{TP+FN},\qquad \widehat P_{FA}=\frac{FP}{FP+TN},\qquad
\mathrm{BA}=\tfrac12(\widehat P_D+1-\widehat P_{FA}).
$$

Balanced accuracy weights the two class-conditional rates equally, while ordinary accuracy depends on class prevalence. Precision, if reported, also depends on prevalence. At a hypothetical prevalence $\pi=P(H_1)$, precision is $\pi P_D/[\pi P_D+(1-\pi)P_{FA}]$ when the denominator is nonzero. A detector may therefore produce mostly false alerts when real events are rare even if its window-level false alarm rate appears small.

The archived ITU V1 example has 605 detections among 674 positive windows and one false positive among 150 negative windows. Its PD is 89.76%, PFA is 0.67% and balanced accuracy is about 94.55%. On UaVirBASE, the same fixed decision produces 512 detections among 512 positives and 183 false positives among 204 negatives. The unchanged threshold yields 100% PD, 89.71% PFA and approximately 55.15% balanced accuracy. These are empirical window-level rates, not event-level alert probabilities.

### 4.3 ROC and AUC

Varying $\tau$ traces a receiver operating characteristic (ROC) in the plane $(P_{FA},P_D)$. The area under the curve measures ranking. With independent draws $Z_1$ and $Z_0$ from the positive and negative score distributions, its population interpretation is

$$
\mathrm{AUC}=P(Z_1>Z_0)+\tfrac12P(Z_1=Z_0).
$$

The implemented empirical rank statistic uses average ranks for ties. If $R_1$ denotes the sum of ranks of positive scores among $n_1+n_0$ windows, then

$$
\widehat{\mathrm{AUC}}=\frac{R_1-n_1(n_1+1)/2}{n_1n_0}.
$$

AUC is invariant to a strictly increasing transformation of all scores within a comparison set. The decision threshold must transform as well to preserve the same operating point. Thus AUC may remain excellent even as a fixed numerical threshold fails due to a score offset or scaling change. AUC below 0.5 can reveal reversed ranking on a particular domain; flipping the score after observing target labels is an oracle diagnostic, not valid blind transfer.

For positive-only DDL, $n_0=0$ and PFA, balanced accuracy and binary AUC are undefined. Those values must remain missing rather than zero. When evaluation includes multiple independently fitted folds, later CNN/pretrained studies compute AUC per binary fold and average with positive-negative pair counts as weights, avoiding invalid cross-model score ranking. Across the four binary domains, the macro AUC is the arithmetic mean of their domain AUCs; it is not an AUC computed from pooled scores across all domains.

### 4.4 Source-calibrated operating thresholds

Several later campaigns use a nominal 5% false alarm calibration constraint on negative samples. Let $a_{(1)}\le\cdots\le a_{(m)}$ be sorted negative scores from a calibration stratum. With strict exceedance decisions, a threshold

$$
\tau_{\alpha}=a_{(m-\lfloor\alpha m\rfloor)}
$$

ensures that no more than $\lfloor\alpha m\rfloor$ of those calibration observations strictly exceed it (ties may reduce this number). For $m=10$ and $\alpha=0.05$, the threshold is the maximum; for $m=30$, the second highest score. The final CNN and pretrained calibration procedure takes the maximum of these thresholds across source-domain negative strata. It is conservative on those calibration observations but cannot guarantee the target-domain false alarm rate. Group dependence further limits the effective sample size.

Other studies use different protocols, including the original frozen zero-margin threshold, labelled other-group background calibration and causal rolling estimates. Their metrics must retain the corresponding protocol labels. The retrospective PD at 5% PFA sometimes reported in feature diagnostics is computed with evaluation negatives; it describes achievable ranking at an oracle threshold, not a deployed calibration result.

![Adaptive calibration evidence](../../figures/02_adaptive_calibration.png)

*Figure 4.1. Selected V1 calibration comparison. Labelled target-domain background calibration and frozen historical thresholds address different information assumptions.*

### 4.5 Protocols and permitted conclusions

| Protocol | Information available | Valid interpretation |
|---|---|---|
| Historical frozen | Previously fixed feature/model and threshold | Transfer of that particular historical reference; training lineage may differ |
| Pooled group-held-out | Other groups from represented domains | Generalization to held groups within represented collections |
| Leave-domain-out | Other domains only for fitting and calibration | Transfer to excluded collection within the exploratory project |
| Other-group local calibration | Labelled negatives from other target groups | Benefit of representative local calibration; not zero-shot transfer |
| Causal autonomous receiver | Current/past scores only, with stated warm-up | Sequential adaptation under the specified episode construction |
| Retrospective target oracle | Target labels or target negatives | Descriptive discrimination or calibration headroom, not prospective performance |

A synthetic mixture tests known mathematical controls; it cannot establish field performance. A stitched recording transition is useful for controlled stress tests but is not a naturally observed source arrival. Selected consecutive recordings must be reported with their subset and coverage; warm-up abstentions must not disappear from the evaluation narrative.

### 4.6 Uncertainty and engineering decision criteria

Windows belonging to the same recording group can be correlated. A simple binomial interval assuming independent windows can therefore be overconfident. In later paired bootstrap comparisons, recording groups are resampled with replacement, and the difference in AUC between two methods is recomputed using the same sampled groups for both methods. Replicates without both classes cannot yield binary AUC. The resulting percentile intervals describe conditional uncertainty under the chosen group-resampling model; they do not capture all uncertainty from model retraining, dataset selection, environmental change or multiple exploratory comparisons. Particularly small numbers of negative groups deserve caution.

Operational metrics require additional definitions. A one-second window PFA of 5% could correspond in expectation to 180 flagged windows per hour under non-overlapping continuous negative observations with constant marginal PFA. It does not establish 180 independent alert events: adjacent decisions may be correlated and event logic may merge or suppress detections. Latency includes both acquisition and computation; desktop processing times are not embedded measurements. The final engineering conclusion must therefore combine discrimination, operating-point behavior, coverage, uncertainty, computation and explicit limits on deployment claims.

---

## Evidence and implementation index for Part I

The numerical claims in this draft can be traced through the following repository and private workbench records. The private evidence chain still needs publication review before a public release.

| ID | Record | Use in Part I |
|---|---|---|
| E1 | `docs/dataset.md` (audited original) | ITU partition counts, waveform properties, recorded provenance and limitations |
| E2 | `benchmarks/dataset_inventory.csv` | Five-domain archived window and group counts |
| E3 | `benchmarks/headline_metrics.csv`; `benchmarks/benchmark_long.csv` (`final_dsp_features`, `archive`, `V1`) | Frozen DSP operating points, AUC and counts |
| E4 | Same consolidated tables (`pretrained_transfer`, `neural_ensemble_DSP`, `ast_raw_pca`; `domain_invariant`, `CNN`, `arm=conditional_adversarial`) | Pooled versus excluded-domain comparison and descriptive neural comparison |
| E5 | Private `acoustic_portfolio_workbench/evidence_registry.csv` and `evidence/` | Original aggregate table provenance and SHA-256 values |
| E6 | `evaluate_joint_acoustic_estimation.py` | Welch PSD constants, local floor and structured power model |
| E7 | `evaluate_cnn_feature_discovery.py` (`auc`, `threshold`, `metrics`) | Empirical rank statistic, strict threshold and source-stratum calibration |
| E8 | `evaluate_ultimate_acoustic_transfer.py` (`metric`, `bootstrap_delta`, `score_cal`) | Fold-weighted AUC, paired group resampling and source-calibrated selection |
| E9 | `docs/portfolio/REPRODUCIBILITY.md` | Verified environment and outstanding reproducibility limitations |

**End of Part I.** Part II will derive and document the actual classical DSP pipeline, the frozen detector definitions, supervised classifiers and original external transfer results. Later parts will address adaptive and joint estimation, neural feature discovery, domain robustness, pretrained models, consolidated benchmarks and engineering conclusions.
