# Acoustic Drone Detection Under Domain Shift

**Technical report — Part II: Classical DSP, supervised learning and failure analysis**  
Mohamad Abou Nasa — research portfolio, December 2026  
Status: evidence-led technical draft; continuation of Part I.

## Contents

- 5. Classical DSP pipeline and frozen detector construction
- 6. Classical supervised learning and convolutional neural networks
- 7. External transfer and root-cause analysis
- Evidence and implementation index

This part reconstructs the progression from simple signal measurements to the original frozen comparison and its external evaluation. Equations explain the implemented algorithm families; they are not substitutes for the exact saved model configurations. The numerical results are taken from the archived aggregate tables. Later investigations of adaptation, joint estimation and learned representations are reserved for Part III. All performance percentages refer to one-second windows unless explicitly stated otherwise.

---

## 5. Classical DSP pipeline and frozen detector construction

### 5.1 Processing architecture and engineering motivation

The initial problem was not to select a classifier immediately but to determine which properties of a measured acoustic waveform carry useful evidence. The receiver therefore evolved through a sequence of measurement, feature construction, decision and validation steps:

```text
PCM waveform and verified metadata
    -> sample-rate / length / integrity checks
    -> frame-based spectrum and periodicity measurements
    -> candidate feature bank
    -> training-derived normalization and detector score
    -> calibration threshold
    -> binary decision and group-aware evaluation
```

A central distinction is between **signal representation** and **decision policy**. A feature might order drone and background examples correctly yet require a different threshold after a receiver or environment changes. Conversely, lowering a threshold can improve detection probability while increasing false alarms without improving the representation. Both issues appeared in the external experiments.

The original ITU waveforms contain 22,050 samples per one-second window, signed 16-bit mono PCM. For integer sample $q[n]$, the normalized amplitude is $x[n]=q[n]/32768$. The corresponding digital levels are referenced to full scale, not a calibrated sound-pressure level. The archive checks and grouping rules in Part I precede feature extraction; this prevents numerical comparisons from silently mixing different audio identities.

### 5.2 Initial power and spectral features

The first implementation (`extract_features.py`) processed a balanced training subset of 200 examples (100 drone and 100 background). The RMS measurement is

$$P_x=\frac{1}{N}\sum_{n=0}^{N-1}x[n]^2,\qquad L_{\mathrm{RMS}}=20\log_{10}\max(\sqrt{P_x},\epsilon).$$

The initial floor was $\epsilon=10^{-6}$. The script also used a Hann-windowed periodogram with density scaling and no detrending. For a window $w[n]$ and DFT $X_w[k]$, the two-sided density convention is

$$\widehat S[k]=\frac{|X_w[k]|^2}{f_s\sum_n w[n]^2}.$$

A real-signal one-sided PSD doubles the interior positive-frequency bins, but not DC or the Nyquist bin when present. This yields squared normalized amplitude per hertz. Integrating a density over frequency estimates power; averaging it within a band instead measures mean spectral density. These quantities must not be interchanged without accounting for bandwidth.

The first target band was 5.5–6.5 kHz and the reference consisted of 4.5–5.5 kHz and 6.5–7.5 kHz. Let $\mathcal B$ and $\mathcal R$ denote their frequency-bin sets:

$$A=10\log_{10}\max\left(\frac{1}{|\mathcal B|}\sum_{k\in\mathcal B}\widehat S[k],10^{-30}\right),$$

$$R=10\log_{10}\frac{\max(\operatorname{mean}_{k\in\mathcal B}\widehat S[k],10^{-30})}{\max(\operatorname{mean}_{k\in\mathcal R}\widehat S[k],10^{-30})}.$$

For ideal multiplication $x'[n]=gx[n]$, the RMS level and absolute spectral level both shift by $20\log_{10}|g|$. The relative feature $R$ cancels this common factor if neither floor nor clipping is active. It does not cancel frequency-dependent receiver response or a change in signal-to-background ratio.

The early fixed-threshold results demonstrate why a single energy feature was insufficient.

| Initial detector | TP | FP | PD (%) | PFA (%) |
|---|---:|---:|---:|---:|
| RMS only | 47 | 51 | 47 | 51 |
| Absolute PSD only | 49 | 32 | 49 | 32 |
| Relative PSD only | 5 | 3 | 5 | 3 |
| Absolute AND relative | 5 | 2 | 5 | 2 |
| Absolute OR relative | 49 | 33 | 49 | 33 |

Source: `results/baseline_fixed_metrics.csv`. These are early development results on the 200-window subset, not frozen test performance or evidence of an optimally selected threshold. Low false alarms from the relative detector came at the cost of almost no detection. The absolute feature gave more detections but was sensitive to nuisance level variation. The result motivated analysis of spectral structure and persistence rather than abandoning spectral information.

### 5.3 Frame-level spectral and temporal statistics

A whole-window spectrum collapses variation over time. To preserve some of this information, `extract_temporal_features.py` used 1,024-sample Hann frames, 768-sample overlap and 256-sample hop. At 22,050 Hz these correspond to 46.44 ms frames, 11.61 ms frame spacing and 21.53 Hz FFT-bin spacing. Without padding, the number of frames is

$$M=1+\left\lfloor\frac{22050-1024}{256}\right\rfloor=83.$$

The resulting PSD has 513 one-sided frequency bins by 83 frames. Denote the mean target-band PSD of frame $m$ by $p_m$, and $\ell_m=10\log_{10}\max(p_m,\epsilon_p)$. The initial temporal representation used

$$L_{\mathrm{mean}}=10\log_{10}\operatorname{mean}_m p_m,\quad L_{\mathrm{median}}=10\log_{10}\operatorname{median}_m p_m,$$

$$L_{\mathrm{max}}=10\log_{10}\max_m p_m,\quad D=L_{\mathrm{max}}-L_{\mathrm{median}},$$

$$\Pi_\tau=\frac{1}{M}\sum_m\mathbf1[\ell_m\ge\tau],\quad V=\operatorname{std}_m\ell_m.$$

The initial persistence cutoff was -120 dB in the script's PSD convention. The mean is influenced by short, high-energy events; the median is more representative of persistent content when fewer than half of the frames are transient outliers. Persistence measures occupancy above a level, not periodicity itself. None of these statistics guarantees source identity: a persistent motor or loud background may also give high occupancy.

`optimize_temporal_features.py` subsequently explored frame sizes 256–4,096, overlaps 0%, 50% and 75%, and the 5.5–6.5, 4.5–6.5, 1.75–2 and 1.5–2.5 kHz bands. Candidate aggregations included percentiles, trimmed means, variability, hard persistence and soft persistence. A soft threshold replaces the indicator by a logistic transition, reducing sensitivity to small level changes at the cutoff. The trade-off is that many correlated candidates increase the opportunity for development-set selection bias. Group-aware selection and later independent partitions are necessary to constrain that risk.

### 5.4 Harmonic evidence

A periodic waveform with fundamental frequency $f_0$ often produces energy near $hf_0$ for integer harmonic order $h$. The receiver need not know the exact emitted frequency in advance; it can test candidate spacings against the observed spectrum. A local spectral contrast representation is

$$C[k,m]=10\log_{10}\max(P[k,m],\epsilon)-10\log_{10}\max(B[k,m],\epsilon),$$

where $B$ is a local reference estimate. A comb score for a proposed spacing is

$$H(f_0,m)=\frac1K\sum_{h=1}^K\max_{|k-k_h|\le d}C[k,m],\qquad k_h=\operatorname{round}(hf_0/\Delta f).$$

The tolerance $d$ accommodates finite FFT resolution and modest displacement of spectral peaks. A median or lower-quantile aggregation across time favors repeated structure. For example,

$$s_H=\max_{f_0\in\mathcal F}\operatorname{quantile}_{m,0.25}H(f_0,m).$$

This expresses the logic of a persistent comb measurement; actual candidates differ in contrast reference, harmonic count, search range, tolerance and aggregation. `optimize_harmonic_features.py` compared 2,048-, 4,096- and 8,192-sample frames, 80/160 Hz reference widths, zero to two bins of tolerance, four/six/eight harmonic means, weighted and robust alternatives, and median/lower-quartile aggregation. One named feature later used by classical ML was `mean8 p25 N2048 W160 T0 170-350`.

The engineering choices have coupled consequences. More harmonics may reduce the influence of a single narrowband interferer but weak or missing higher harmonics can dilute the score. Longer FFTs resolve closely spaced components but assume the signal is more stationary within a frame. A wide spacing range accommodates different sources but also increases the maximum obtained from chance matches. Frequency continuity can be valuable but may fail when multiple motors or competing periodic sources are present. A detected comb spacing is not a validated rotor-speed estimate; harmonic/subharmonic ambiguities and unknown blade count prevent that interpretation.

The later physics diagnostic (`evaluate_physics_features.py`) explicitly compared local and global spectral floors and a continuity-constrained ridge. For the latter, a dynamic program maximizes accumulated contrast minus a frequency jump cost. The score for a candidate ridge $i_m$ is

$$J=\sum_m H(i_m,m)-\lambda\sum_{m>0}|f(i_m)-f(i_{m-1})|.$$

The implemented diagnostic uses a 0.12 dB/Hz transition penalty and a bounded 24 Hz/frame jump. These are engineering priors, not measured physical bounds. This diagnostic is not the historical frozen harmonic classifier and must not be substituted for it in benchmark tables.

### 5.5 Autocorrelation and complementary periodicity

Spectral combs reveal approximately equally spaced frequencies. Autocorrelation probes repeated patterns in time. A normalized, mean-removed estimate is

$$\rho[\ell]=\frac{\sum_{n=0}^{N-1-\ell}\tilde x[n]\tilde x[n+\ell]}{\sum_{n=0}^{N-1}\tilde x[n]^2},\qquad\tilde x[n]=x[n]-\bar x.$$

This is the zero-lag-normalized form, not the lag-dependent unbiased covariance estimator. The numerator can be computed through a zero-padded FFT or direct correlation. A candidate periodicity at lag $\ell$ corresponds to $f_0\approx f_s/\ell$. At 22,050 Hz, an 80–350 Hz search corresponds approximately to lags 63–275 samples. Repeated peaks near multiples of a candidate lag can add evidence beyond the largest single correlation value.

`optimize_autocorrelation_features.py` explored waveform and envelope channels, fourth-order bandpass filter designs, frame sizes of 1,024/2,048/4,096 and three spacing ranges: 80–350, 80–170 and 170–350 Hz. It compared quantiles, persistence, stability and repeated-peak measures. The waveform and envelope are not interchangeable: the former carries fine periodic structure, whereas the latter can reveal amplitude modulation. A feature appearing in later logistic training was `wave 80-1500 N2048 170-350 persist30`.

Normalization reduces ideal common-gain dependence, but ACF still depends on the mixture of source and noise. For zero-mean uncorrelated source $s$ and background $b$, the expected autocorrelation of $x=s+b$ is $R_x=R_s+R_b$. Its normalized form is a weighted mixture of normalized correlations with weights determined by component power. Hence a periodic source can be hidden by high background power, and a periodic interferer can produce a strong response in the absence of a drone. Agreement between the spectral and time-domain periodicity estimates is a useful diagnostic but not a sufficient source-identification condition.

### 5.6 Feature fusion and nested development

The principal families are ACF (A), harmonic (H) and temporal/spectral level (T). Before fusion, candidate scores have to be expressed in comparable numerical units. The final DSP development script `optimize_final_dsp_fusion.py` uses training medians and interquartile ranges:

$$z_j=\frac{x_j-\operatorname{median}_{\mathrm{train}} x_j}{\operatorname{IQR}_{\mathrm{train}}x_j}.$$

For a degenerate IQR it falls back to training standard deviation and finally to unit scale. Scaling is fitted inside each relevant training fold. Candidate rules included weighted sums, maximum and minimum fusion, and a hybrid combining a weighted periodicity score with a shifted temporal score:

$$s_{AH}=w_Az_A+w_Hz_H,\quad s_{OR}=\max(z_A,z_H),\quad s_{AND}=\min(z_A,z_H),$$

$$s_{AHT,\mathrm{hybrid}}=\max(w_Az_A+w_Hz_H,z_T+c).$$

These are continuous score rules. They should not be confused with the Boolean OR/AND of independently thresholded component detectors. In the latter case each component has its own operating point; the joint false alarm probability depends on their error correlation.

The nested development study used the 3,844 ITU training windows (3,144 drone, 700 negative) in 30 groups. An outer held group fold was not permitted to select its inner rule. Inside each outer training set, four group-separated inner folds selected candidate configurations and calibration limits. The selection prioritized feasible pooled PFA at or below 5%, then PD, macro PD and simpler rules as tie-break criteria. Thresholds used the empirical negative score order statistic and strict greater-than decisions as described in Part I.

| Development detector | PD (%) | PFA (%) | Macro PD (%) | Worst positive-group PD (%) |
|---|---:|---:|---:|---:|
| ACF | 88.04 | 4.57 | 82.03 | 0.00 |
| Harmonic | 81.11 | 4.00 | 79.10 | 2.90 |
| Temporal | 65.04 | 3.86 | 47.65 | 0.00 |
| AH weighted | 94.43 | 5.29 | 94.98 | 81.21 |
| AH OR score | 94.08 | 4.43 | 95.71 | 76.57 |
| AH AND score | 86.29 | 4.14 | 80.66 | 0.00 |
| AHT weighted | 94.78 | 4.14 | 95.36 | 78.89 |
| AHT hybrid | 94.75 | 4.57 | 95.56 | 80.74 |
| Overall (V1 development reference) | 95.07 | 4.29 | 95.58 | 80.74 |
| ACF + H naive Boolean OR | 96.37 | 8.14 | 97.10 | 87.24 |
| ACF + H naive Boolean AND | 72.77 | 0.43 | 64.03 | 0.00 |

Source: `results/dsp_reference_v1/final_dsp_fusion/nested_summary.csv`. The rules can vary between outer folds. These are development estimates after substantial feature engineering, not a new independent test. The most important improvement is not simply average PD: the selected overall policy avoids the complete misses seen in the worst positive group for several single-feature policies. The naive OR demonstrates a real cost of increasing sensitivity without joint calibration.

### 5.7 Freezing the detector and conditional recovery

The original `freeze_dsp_reference.py` preserves the development record, selected input hashes and source snapshot. It records 2,989 detections and 30 false positives from the training-development benchmark. A later stage, `freeze_dsp_candidates.py`, converts fitted feature configurations into frozen full-training parameters for subsequent validation. For detector family $j$ its standardized decision margin is

$$m_j=\frac{s_j(\mathbf x;\theta_j)-\tau_j}{\sigma_{j,\mathrm{neg}}},$$

where the center, scale, score rule and threshold are saved from training and the positive denominator is derived from training negative-score variation. The sign of $m_j$ is preserved relative to the original threshold. The script checks serialization, full-training parameter parity and that changing held-out values cannot affect fitting.

The principal frozen V1 decision is $m_{Overall}>0$. Candidate extensions use additional evidence to recover negative decisions or veto weak positive decisions. If $r$ and $v$ are the respective recovery and rejection masks, then

$$\widehat y=\big((m_{Overall}>0)\lor r\big)\land\neg v.$$

In `optimize_conditional_fusion.py`, recovery and veto masks are disjoint by construction. Examples include a negative decision close to the boundary combined with positive harmonic evidence, or a weak positive without corroborating periodic evidence. Those are examples from the gate search, not assertions about which gate was finally selected. The frozen variants are V1, Recovery4, Both4_primary and Both5_exploratory. The exact numerical gate definitions and fitted constants reside in the local freeze artifacts; they were not exported in full by the portfolio audit. No constants are reconstructed by guessing.

On the ITU test, V1 detects 605/674 positive windows with 1/150 false alarms; Recovery4 detects 610/674 with 2/150 false alarms. The incremental improvement is small and must be weighed against the increased false alarm count. The later external transfer results illustrate why extra recovery logic calibrated on one domain can be detrimental elsewhere.

---

## 6. Classical supervised learning and convolutional neural networks

### 6.1 From handcrafted rules to learned decision functions

A learned classifier can combine the same physical features using a fitted decision surface rather than a small predefined family of fusion rules. This preserves a connection to DSP while allowing the relative importance of features to be learned. It also introduces additional assumptions about the representativeness of training data. The project compared logistic regression, support vector machines, random forests and gradient boosting before investigating neural spectrogram models.

### 6.2 Logistic regression

For standardized input $\mathbf z$, the logistic score and its sigmoid are

$$s=\mathbf w^T\mathbf z+b,\qquad p=\sigma(s)=\frac1{1+e^{-s}}.$$

`train_logistic_fusion.py` implements regularized weighted binary cross-entropy directly, rather than delegating all fitting to a classifier library. With $a_i$ the observation weight and $y_i\in\{0,1\}$,

$$J(\mathbf w,b)=\sum_i a_i[\log(1+e^{s_i})-y_i s_i]+\frac\lambda2\|\mathbf w\|_2^2.$$

$$\nabla_{\mathbf w}J=\sum_i a_i(\sigma(s_i)-y_i)\mathbf z_i+\lambda\mathbf w,\qquad \partial_b J=\sum_i a_i(\sigma(s_i)-y_i).$$

The implementation uses a numerically stable log-add-exp form, L-BFGS-B optimization, training mean and standard deviation, and equal total class weight (0.5 per class). Its initial regularization was 0.01 and calibration limit 0.04. It stores coefficients and scaler values in a portable representation. The initial feature vector combines mid-band persistence, harmonic mean, high-band median density, relative mid-band information and waveform ACF. Subsequent experiments investigated alternative feature subsets, monotonic constraints, polynomial terms, expert models and expanded multiband measurements. The final `Original6` name denotes a later six-feature policy, not the initial five-column script.

Although the sigmoid returns a number between zero and one, the balanced training weights and domain shift mean this quantity should not be interpreted as a calibrated field probability of drone presence. The classification cutoff is fitted separately. A linear model remains useful for understanding the signs and magnitudes of feature contributions, although correlated predictors make coefficient interpretation conditional on the rest of the model.

### 6.3 Support vector machine

The soft-margin SVM constructs a score by maximizing margin while allowing penalized training violations. With labels $t_i\in\{-1,1\}$, the linear primal objective is

$$\min_{\mathbf w,b,\xi}\frac12\|\mathbf w\|^2+C\sum_i\xi_i,\qquad t_i(\mathbf w^T\mathbf z_i+b)\ge1-\xi_i,\ \xi_i\ge0.$$

A kernel SVM uses the expansion

$$s(\mathbf z)=\sum_{i\in SV}\alpha_it_iK(\mathbf z_i,\mathbf z)+b,\qquad K_{RBF}(\mathbf u,\mathbf v)=e^{-\gamma\|\mathbf u-\mathbf v\|^2}.$$

`train_svm_fusion.py` uses scikit-learn SVC, tests linear and RBF kernels, and compares weighting and regularization settings. The portable score implementation supports numerical verification against the library estimator. The final ITU `rbf_pool4` policy has six input features and 148 support vectors. Nonlinear geometry can improve discrimination in feature space but also increase inference complexity and sensitivity to shifted feature scales. A score threshold is calibrated separately rather than treating the SVM margin as a probability.

### 6.4 Tree ensembles

A decision tree partitions feature space with comparisons such as $z_j<c$. A forest averages the class scores from multiple trees, typically trained with bootstrap samples and feature subsampling:

$$s_{RF}(\mathbf z)=\frac1T\sum_{t=1}^T p_t(\mathbf z).$$

The random forest experiments include single-tree controls, shallow forests, class/group weighting and threshold policies. The out-of-bag (OOB) calibration variant uses predictions from trees for which a training example was not in the bootstrap sample. OOB exclusion of an individual window does not guarantee exclusion of its recording group. Therefore OOB is a fitting/calibration strategy; group-disjoint evaluation remains the meaningful validation standard.

Gradient boosting instead builds an additive score by sequentially fitting corrections to the current model:

$$F_M(\mathbf z)=F_0(\mathbf z)+\eta\sum_{m=1}^M h_m(\mathbf z).$$

For binary log loss, negative gradients are related to $y_i-\sigma(F(\mathbf z_i))$. The actual `train_gradient_boosting.py` uses `GradientBoostingClassifier(loss='log_loss',...)` with a minimum leaf size of eight and candidate depths, learning rates, tree counts and weightings. Its component model scores are thresholded into margins and aggregated by lower median, with grouped fold evaluation. The exported final robust policy contains 29 features and 5,136 tree nodes in the benchmark inventory. Tree count and node count are architecture descriptors, not measured latency. The trees can represent conditional combinations that a linear model cannot, at the risk of fitting environment-dependent patterns.

### 6.5 Original convolutional neural network and log-Mel representation

The initial CNN learned directly from time-frequency representations, without handcrafted feature inputs. `train_cnn_baseline.py` uses a 1,024-point periodic Hann FFT, 256-sample hop, 128 HTK-scale triangular Mel filters and 83 frames. The HTK mapping is

$$m(f)=2595\log_{10}(1+f/700).$$

The feature for Mel bin $b$ and time frame $t$ is

$$M[b,t]=10\log_{10}\max\left(\Delta f\sum_k W_{bk}P[k,t],10^{-12}\right).$$

The original filters are not area-normalized. This produces a 128 by 83 image with a -120 dB floor. A scalar mean and standard deviation fitted on the training input normalize each representation before CNN evaluation.

The baseline network contains convolution blocks with channels 1→8→16→32, batch normalization, ReLU and max pooling. Adaptive average pooling to 4 by 2 spatial cells yields 256 values; a dense head maps these to 32 hidden values and one logit, with dropout. The initial training uses AdamW (learning rate 0.001), weighted binary cross-entropy, batch size 32 and 12 epochs. Five rotations use three fitting folds, one threshold-calibration fold and one held fold. No test audio enters that training loop. Its pooled training-development result is 98.95% PD and 7.14% PFA, with worst positive-group PD of 51.52% and worst negative-group PFA of 54%. The high overall detection number alone obscures the group failure.

For convolution, a learned feature map can be expressed as

$$u_j[b,t]=\operatorname{ReLU}\left(\sum_i\sum_{r,s}K_{ji}[r,s]x_i[b-r,t-s]+c_j\right),$$

with the appropriate padding and indexing convention. Kernels can detect local spectral and temporal patterns. Pooling increases tolerance to local translations while reducing spatial detail. Neither operation guarantees invariance to microphones, backgrounds or acoustic classes absent from training.

### 6.6 Architecture development and the ITU adaptation

The architecture study explored frequency/time kernel sizes, network depth, FFT sizes, training variants and seeds. The Depth4 variant adds a fourth 32-channel convolution block and uses a 7 by 3 first kernel and 0.4 head dropout. A separate ITU-inspired reference uses 16 kHz audio, 2,048 FFT points, 512 hop, 128 Slaney-normalized Mel filters, per-example peak-referenced log power clipped to an 80 dB range, followed by min-max scaling. Its four convolution blocks use 32, 64, 128 and 256 channels and global adaptive pooling.

`benchmark_itu_cnn.py` records the architecture source as Muhaci roglu & Akgul, SIU 2026, DOI `10.1109/SIU71813.2026.11636719`, and the repository `imm-hub/acoustic-drone-dcl`. This report relies on the implementation's recorded reference; it does not independently verify the publication's full method, training data or reported metrics. Our implementation is an adaptation to the project's group-disjoint data protocol, not a reproduction of their published result.

A matched 2×2 experiment (`compare_cnn_itu_matched.py`) separates the effects of frontend and network architecture. It trains all four combinations using the same 12-epoch weighted objective and group splits.

| Architecture | Frontend | Nominal calibration limit | PD (%) | PFA (%) | Mean pAUC |
|---|---|---:|---:|---:|---:|
| Depth4 | Depth | 2% | 98.95 | 1.57 | 0.9968 |
| Depth4 | ITU | 2% | 99.36 | 2.29 | 0.9885 |
| ITU | Depth | 2% | 92.94 | 1.86 | 0.9777 |
| ITU | ITU | 2% | 98.60 | 3.14 | 0.9880 |

Source: `results/ml_cnn_itu_matched/metrics.csv`. These are group-held training-development results; pAUC is the archived partial-AUC metric, not full AUC. The mixed configuration illustrates that the frontend can affect performance independently of network size. The project later freezes `Hybrid_cal2`, which uses the Depth4 architecture with the ITU frontend and a five-network strict majority. Despite its name, this historical hybrid is **not DSP–neural feature fusion**. The later pretrained hybrid methods in Part III have a different meaning.

For five component scores $s_i$ and calibrated thresholds $\tau_i$, the majority decision is

$$\widehat y=\mathbf1\left[\sum_{i=1}^{5}\mathbf1[s_i>\tau_i]\ge3\right].$$

The vote combines separately fitted component models; their errors are not independent. An ensemble can reduce some training variation, but it does not eliminate a shortcut shared by all members.

### 6.7 Frozen ITU test comparison

The post-test comparative benchmark records 35 historical policies without additional fitting or selection in that benchmark script. Selected rows below use the same test inventory: 674 positives and 150 negatives. They are illustrative family representatives, not a new winning-model selection from test labels.

| Model | PD (%) | PFA (%) | AUC | TP / FP |
|---|---:|---:|---:|---:|
| V1 | 89.76 | 0.67 | 0.9926 | 605 / 1 |
| Recovery4 | 90.50 | 1.33 | 0.9951 | 610 / 2 |
| Original6 (logistic) | 97.03 | 3.33 | 0.9965 | 654 / 5 |
| rbf_pool4 (SVM) | 97.63 | 2.00 | 0.9960 | 658 / 3 |
| RF_oob_pool | 95.70 | 2.00 | 0.9976 | 645 / 3 |
| GB_final_robust | 98.22 | 1.33 | 0.9972 | 662 / 2 |
| Depth4_cal2 | 100.00 | 1.33 | 0.9997 | 674 / 2 |
| ITU_argmax | 99.11 | 1.33 | 0.9995 | 668 / 2 |
| Hybrid_cal2 | 100.00 | 0.67 | 0.99996 | 674 / 1 |

Source: `results/all_frozen_test_benchmark/test_metrics.csv`. The test comparison confirms excellent within-collection discrimination. However, the project history includes post-test research extensions: this benchmark does not create a new untouched dataset, and the historical lineage must remain explicit. No claim is made that selecting the best row retrospectively establishes performance on future recordings. The archived table also records group performance, model parameters and architecture complexity.

The five-network Depth4 and Hybrid policies have 118,325 parameters each, compared with 1,946,570 for the ITU reference ensemble. The archived desktop CPU latency experiment (39 clips, 117 measurements per method, four threads) reports median total processing times of 10.03 ms, 10.06 ms and 19.68 ms, respectively. These include the shared frontend and voting computation, not the time to acquire one second of audio or guarantee real-time operation on a target embedded platform.

The critical question arising from these nearly perfect test results was whether the methods had learned a transferable source representation or primarily a distinction specific to ITU.

---

## 7. External transfer and root-cause analysis

### 7.1 Frozen transfer protocol and evaluation definitions

The external campaigns applied the archived detector structures, coefficients and thresholds without fitting on the target recordings. The same stored identities and preprocessing definitions were used in subsequent score-parity checks. Transfer means evaluating a particular historical policy in a different collection, not retraining that policy under a new leave-domain-out split.

Svanstrom contains 300 drone windows, 290 ordinary background windows and 300 helicopter windows. Its original external table reports ordinary background as `PFA` and `AUC`, and separately reports `PFA_helicopter`, `PFA_all_negative` and `AUC_all_negative`. In all cross-domain comparisons below, the combined 590-negative task is used. DDL contains 200 positive windows only; its PFA and binary AUC are undefined.

| Historical policy | Svanstrom PD / PFA (%) | SEU PD / PFA (%) | DDL PD (%) | UaVirBASE PD / PFA (%) |
|---|---:|---:|---:|---:|
| V1 | 95.33 / 91.53 | 36.61 / 37.50 | 59.50 | 100.00 / 89.71 |
| Original6 | 65.33 / 30.68 | 8.93 / 16.96 | 38.50 | 41.60 / 3.43 |
| rbf_pool4 | 76.33 / 67.63 | 9.82 / 21.43 | 27.50 | 99.02 / 80.88 |
| GB_final_robust | 86.67 / 79.66 | 35.71 / 33.93 | 46.50 | 99.61 / 97.06 |
| Depth4_cal2 | 94.00 / 87.29 | 16.07 / 44.64 | 56.50 | 100.00 / 100.00 |
| ITU_argmax | 61.00 / 27.12 | 54.46 / 52.68 | 64.00 | 69.14 / 76.96 |
| Hybrid_cal2 | 81.67 / 62.03 | 58.93 / 66.07 | 87.50 | 64.06 / 88.73 |

Sources: `external_svanstrom_zero_shot/external_metrics.csv`, `external_seu_binary_zero_shot/binary_metrics.csv`, `external_ddl_positive_zero_shot/detection_metrics.csv` (source_class = all), `fifth_uavirbase_frozen/metrics.csv`, under `results/`. DDL detection is not a binary detector success metric: an always-positive system would attain 100% on this subset. The dramatic loss of operating-point quality is not confined to a particular classifier family.

AUC clarifies how much of the failure is ranking and how much is threshold transfer. V1 retains AUC 0.9766 on UaVirBASE while producing 183 false positives in 204 negative windows. In contrast, Depth4_cal2 obtains AUC 0.3104 and labels every window positive. The former retains strong ranking information at an unsuitable threshold; the latter also has a substantially reversed ordering. Recalibration alone cannot repair a reversed score ordering if the original score direction is retained.

![Frozen DSP discrimination comparison](../../figures/01_dsp_benchmark.png)

*Figure 7.1. Final archived DSP representation comparison. This figure originates in the later final DSP study and is included here to connect the original transfer problem to its diagnostic analysis. It is not a new independent evaluation.*

### 7.2 Receiver variation and gain

A useful first-order model of the recorded spectrum is

$$P_{rec}(f)\approx |G(f)|^2[P_s(f)+P_b(f)]+P_e(f),$$

where $G$ is the combined acoustic/electrical response and $P_e$ is receiver-added noise. This assumes negligible cross terms in the expected power; it need not hold exactly in a short measurement. A common digital gain changes absolute power scores by a known amount. A frequency-selective response modifies relative spectral shape; gain normalization cannot remove it in general. Clipping is nonlinear and can create artificial harmonic content. Resampling and channel selection can also alter the measured representation.

The Svanstrom receiver sensitivity study evaluated mono, left and right channel variants and, for the ITU frontend and historical Hybrid, direct 16 kHz resampling variants. The archived protocol explicitly notes that direct resampling versus the baseline cascaded path combines resampler, boundary and requantization effects. It is therefore a sensitivity study, not a controlled identification of a single hardware cause. The baseline decision parity was checked before perturbation. Artificial digital gain or filter transformations are useful controls, but they are not independent microphone measurements or new acoustic environments.

### 7.3 Interference: the limits of acoustic class definitions

The negative class is a union of several different phenomena, not a single statistical distribution. In Svanstrom, V1 flags 242/290 ordinary background windows and 298/300 helicopter windows. Combining these yields 540/590 false positives. ITU_argmax flags 107/290 background and 53/300 helicopter windows, but detects only 183/300 drone windows. A lower helicopter false alarm rate is valuable only in combination with sufficient detection and ordinary-background rejection.

SEU separates 56 quiet outdoor drone windows, 56 urban outdoor drone windows, 56 real-background windows and 56 controlled-replay windows. The V1 policy yields 10.71% false positives for ordinary background and 64.29% for replay. Its AUC is 0.7655 for the field-only contrast but 0.5572 when replay is included. The frozen harmonic policy produces no observed ordinary-background false positives and 14.29% replay false positives, but only 17.86% overall detection. These are distinct objectives: rejecting ordinary environmental sounds, rejecting other periodic machinery, and rejecting replay of a drone-like sound. Mono audio may not contain enough information to separate acoustically similar live and replay observations in every condition. A generalization claim must state the negative mixture and class policy.

### 7.4 V1 input dependence and controlled neutralization

The V1 feature diagnosis used reconstructed archived inputs and verified score parity. One prominent association in UaVirBASE involved absolute median density in 4.5–6.5 kHz, with the feature identifier `median 4500-6500 N1024 O75`. Instead of treating correlation as proof of mechanism, the subsequent adaptive study neutralized selected frozen input groups by replacing them with training-background reference values and recomputed the unchanged detector.

| Domain | Original V1 AUC | High-band neutralized | Harmonic neutralized | ACF neutralized |
|---|---:|---:|---:|---:|
| ITU | 0.9926 | 0.9869 | 0.9779 | 0.9869 |
| Svanstrom | 0.7390 | 0.7899 | 0.6887 | 0.7481 |
| SEU | 0.5572 | 0.5121 | 0.5187 | 0.6335 |
| UaVirBASE | 0.9766 | 0.8376 | 0.9758 | 0.9810 |

Source: `results/adaptive_acoustic_dsp/v1_ablation.csv`. In UaVirBASE, neutralizing high-band inputs reduces AUC by about 0.139. In Svanstrom, the same intervention improves AUC by about 0.051. Neutralizing ACF improves SEU discrimination by about 0.076. Mid-band and temporal interventions do not change the original V1 scores in this particular diagnostic. This highlights why the feature-family names alone are not sufficient to describe the actual fitted overall score.

An input neutralization is a deterministic intervention on the fitted model, not an experiment that removes a physical component from the environment. It may create feature combinations outside the natural distribution and is not equivalent to retraining without those inputs. The results nevertheless establish that different domains benefit from different components of the same frozen policy. They do not prove which microphone, propagation or source mechanism produced the associated input values.

### 7.5 Separating discrimination and threshold mismatch

For a fixed score $s$ define the retrospective target ROC envelope at false alarm limit $\alpha$ as

$$D^*(\alpha)=\max_{\tau:\widehat P_{FA}(\tau)\le\alpha}\widehat P_D(\tau).$$

The target labels are used to compute this descriptive upper envelope. It is not an achievable source-calibrated operating point by itself. For V1 at 5% PFA, the archived diagnostic gives the following contrast:

| Domain | Frozen PD (%) | Frozen PFA (%) | Retrospective PD at PFA ≤5% (%) |
|---|---:|---:|---:|
| ITU | 89.76 | 0.67 | 97.92 |
| Svanstrom | 95.33 | 91.53 | 50.33 |
| SEU | 36.61 | 37.50 | 1.79 |
| UaVirBASE | 100.00 | 89.71 | 87.11 |

The high UaVirBASE ROC envelope motivates investigating background calibration. The poor SEU envelope indicates that merely transferring or adapting a threshold is insufficient for V1; the representation must also change. The two failure modes require different engineering responses. In addition, the UaVirBASE negatives come from only four recordings, so 204 negative windows must not be regarded as 204 independent background environments.

### 7.6 Engineering conclusion and transition to advanced receiver research

The original sequence of experiments shows that classical fusion, supervised learning and scratch CNNs can all discriminate strongly within ITU. It also shows that almost perfect in-collection classification is not evidence of deployment robustness. Fixed thresholds transfer poorly, some learned scores reverse their rankings, and structured acoustic interferers defeat otherwise plausible physical features.

This motivated three lines of subsequent research: (1) improve calibration and explicitly study persistent-source contamination in adaptive processing; (2) model structured source and background power jointly rather than treating every observed increase as background; and (3) investigate learned representations as sources of physically interpretable feature hypotheses rather than assuming a more complex classifier will generalize automatically. These are hypotheses informed by the results, not promises of successful remediation. Part III evaluates them using the original evidence and separates label-assisted calibration, causal processing, synthetic mixtures and held-domain learning.

---

## Evidence and implementation index for Part II

The paths below are local repository evidence references. They identify original aggregate outputs, even where `results/` is intentionally excluded from public Git. The private audit export supplies the tables used here; the consolidated workbench preserves a subset of aggregate evidence. Full model coefficients, audio, predictions and checkpoints remain local and should not be reconstructed from rounded metrics.

| ID | Source | Contribution |
|---|---|---|
| E10 | `extract_features.py`; `extract_temporal_features.py`; `results/baseline_fixed_metrics.csv` | Early power and temporal measurements, baseline results |
| E11 | `optimize_temporal_features.py`; `optimize_harmonic_features.py`; `optimize_autocorrelation_features.py` | Feature families and numerical search definitions |
| E12 | `optimize_final_dsp_fusion.py`; `results/dsp_reference_v1/final_dsp_fusion/nested_summary.csv` | Nested DSP development, group metrics, fusion results |
| E13 | `freeze_dsp_reference.py`; `freeze_dsp_candidates.py`; `optimize_conditional_fusion.py` | Versioned detector construction, calibration margins and recovery gates |
| E14 | `train_logistic_fusion.py`; `train_svm_fusion.py`; `train_random_forest_fusion.py`; `train_gradient_boosting.py` | Classical ML objectives and implementations |
| E15 | `train_cnn_baseline.py`; `optimize_cnn_architecture.py`; `benchmark_itu_cnn.py`; `compare_cnn_itu_matched.py`; `finalize_hybrid_cnn_validation.py` | Frontends, architecture controls, ensemble logic |
| E16 | `results/ml_cnn_baseline/metrics.csv`; `results/ml_cnn_itu_matched/metrics.csv` | Scratch CNN and matched training-development results |
| E17 | `results/all_frozen_test_benchmark/test_metrics.csv`, `protocol.json`, `cnn_latency_summary.csv` | Historical ITU frozen benchmark and CPU measurement |
| E18 | `results/external_svanstrom_zero_shot/external_metrics.csv`; `results/external_seu_binary_zero_shot/binary_metrics.csv`; `results/external_ddl_positive_zero_shot/detection_metrics.csv`; `results/fifth_uavirbase_frozen/metrics.csv` | Frozen external transfer, interference and class-specific denominators |
| E19 | `results/external_svanstrom_receiver_sensitivity/protocol.json`; `diagnose_v1_transfer.py`; `evaluate_adaptive_acoustic_dsp.py`; `results/adaptive_acoustic_dsp/v1_ablation.csv` | Receiver controls, score reconstruction, input neutralization and ROC headroom |
| E20 | `evaluate_physics_features.py` | Later comb whitening, ridge and ACF diagnostic definitions |

**End of Part II.** The source code and aggregate tables support the reported algorithm families and numerical comparisons. Exact final frozen configurations were not included in the exported audit evidence, so this chapter references the local freeze artifacts rather than assigning unverified weights. Publication references, licensing and a clean-checkout reproduction remain release gates. No new training or tuning was performed to prepare this chapter.
