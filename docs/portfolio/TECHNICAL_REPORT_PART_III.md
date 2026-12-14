# Acoustic Drone Detection Under Domain Shift

**Technical report — Part III: Advanced receiver research and learned representations**  
Mohamad Abou Nasa — research portfolio, December 2026  
Status: evidence-led technical draft; continuation of Parts I and II.

## Contents

- 8. Task-aware processing and adaptive background calibration
- 9. Joint structured-source and background spectral estimation
- 10. CNN-guided discovery of interpretable acoustic features
- 11. Domain-robust learning and class-conditional adversarial training
- 12. Pretrained acoustic representations and DSP–neural fusion
- Evidence and implementation index

This part documents the transition from a fixed detector to a systematic investigation of environmental mismatch. The principal research question is whether the information used for classification, and the decision rule operating on that information, remain useful when the acoustic environment changes. The studies are presented in the order of the engineering questions that motivated them. No new model fitting or threshold optimization was undertaken to prepare this report. Unless specified otherwise, rates refer to one-second windows; they do not represent event-level or continuous-surveillance performance.

---

## 8. Task-aware processing and adaptive background calibration

### 8.1 Specialization by negative acoustic condition

The failure analysis in Chapter 7 established that the negative class is heterogeneous. Ordinary environmental noise, helicopters and controlled drone-audio replay can produce different types of false alarm. One possible response is to replace a single binary decision with several specialized discrimination objectives. The task-aware study reused the earlier fold-specific feature models rather than fitting a new arbitrary architecture. It operated on the initial four-domain archive of 2,138 windows, before UaVirBASE was added. The original source models were verified against their archived held-out decisions.

Let $s_j(x)$ be a specialist score, $t_j$ its calibration threshold and $a_j$ the interquartile range of its fit scores, with a small positive numerical floor. Define the standardized specialist margin by

$$m_j(x)=\frac{s_j(x)-t_j}{a_j}.$$

Where multiple source-domain experts implement the same task, the task margin is the median of their standardized scores. Background experts use harmonic information; the Svanstrom helicopter expert uses a fusion representation, and the SEU replay expert uses spectral-temporal information. These are learned discrimination branches, not physical measurements of the presence of a helicopter or loudspeaker. In a strict multi-task veto, the final score is

$$s_{\mathrm{strict}}(x)=\min_{j\in\mathcal T}m_j(x).$$

A negative margin from any active branch can therefore reject an otherwise promising candidate. A softer alternative implemented in the study is

$$s_{\mathrm{soft}}(x)=m_{\mathrm{bg}}(x)-0.5\sum_{j\in\mathcal T\setminus\{\mathrm{bg}\}}\operatorname{clip}(-m_j(x),0,2).$$

The soft alternative penalizes contradictory evidence but does not award positive evidence merely because an interference specialist passes a sample. Both scores are subsequently calibrated using the available source negative strata. When a specialist is unavailable under domain exclusion, the branch is omitted rather than constructed from target examples. Consequently, the set of active tasks changes across held-domain trials; such trials do not establish that an unseen interference type can be reliably rejected.

The strict veto has an intuitive logical interpretation, but its costs are asymmetric: if one specialist is poorly transferable, even a correct decision by every other specialist can be overridden. Separate threshold calibration after fusion also means that adding a branch does not necessarily reduce false alarms at the final operating point, because the threshold itself may change. The study distinguishes separately calibrated ablation counts from same-zero-point veto counts to isolate these effects.

The later frozen UaVirBASE evaluation included task-aware policies among a broader detector bank. For example, the frozen `task_all_specialists_vote3` scored AUC 0.8645, with PD 22.07% and no observed false positive; `task_soft_veto` scored AUC 0.8370, with PD 16.60% and no observed false positive. This establishes a limited conservative operating behavior on that archive, not superiority over the historical harmonic score (PD 22.66%, PFA 0%, AUC 0.8478). The four negative recordings sharply limit what can be inferred from zero false positives. The specialized replay objective was useful within its represented conditions but did not solve the complete mixed-negative task. A separate operating threshold remains necessary.

### 8.2 Empirical background calibration

A fixed score can retain good discrimination yet produce a poor operating point after a change of receiver gain, ambient noise or recording distribution. This was especially visible on UaVirBASE, where V1 had AUC approximately 0.977 while flagging nearly 90% of negative windows. A natural first investigation was to leave the fitted representation unchanged and estimate a decision threshold using labeled background data from other recording groups in the same domain.

For $n$ reference negative scores, ordered from smallest to largest, and desired empirical false alarm fraction $\alpha$, the implemented strict-exceedance threshold is

$$\tau_\alpha=s_{(n-\lfloor\alpha n\rfloor)},\qquad \widehat y=\mathbf 1\{s>\tau_\alpha\}.$$

The notation is one-based. Ties are handled conservatively by the strict inequality. At $\alpha=0.05$, the threshold permits at most $\lfloor0.05n\rfloor$ exceedances in the reference sample. If several negative strata are represented, the final threshold is their maximum. This guarantees the empirical constraint on that calibration sample only. It is not a guarantee of population PFA, even if the calibration windows are independent; here, correlated windows and finite recording groups introduce additional uncertainty.

In the label-assisted adaptation study, each evaluation fold was calibrated on other groups in the same domain. Ordinary-background calibration excludes helicopters and controlled replay from the threshold reference; all-negative calibration includes them. Comparing these policies reveals whether a threshold adequate for ordinary ambient sound remains useful once structured interference is considered.

### 8.3 Normalized spectral evidence and PCEN

A second hypothesis was that absolute high-frequency energy could be made more transferable by a suitable normalization. The study used a Hann-window STFT with 1,024 samples per frame, 768 overlapping samples, no boundary extension and no padding at 22,050 Hz. Let $P_{k,t}=|X_{k,t}|^2$ denote its linear power representation. For the high-frequency band $\mathcal B=[4500,6500]$ Hz, define

$$E_{\mathcal B,t}=\sum_{k\in\mathcal B}P_{k,t},\qquad E_t=\sum_kP_{k,t}.$$

The absolute and relative features are respectively

$$s_{\mathrm{abs}}=\operatorname{median}_t\{10\log_{10}(E_{\mathcal B,t}+\epsilon)\},\qquad s_{\mathrm{rel}}=\operatorname{median}_t\frac{E_{\mathcal B,t}}{E_t+\epsilon}.$$

A digital gain $g$ multiplies power by $g^2$, hence the absolute feature shifts approximately by $20\log_{10}|g|$. The relative feature is invariant under ideal uniform scaling when the numerical floor is negligible. Neither is necessarily invariant to frequency-selective propagation, clipping or noise added before gain.

Per-channel energy normalization (PCEN) was tested as an additional representation. The implementation uses linear-frequency STFT power, with a first-order temporal smoother:

$$M_{k,t}=(1-b)M_{k,t-1}+bP_{k,t},\quad b=1-\exp[-H/(f_s\tau)],$$

$$Q_{k,t}=\left(\frac{P_{k,t}}{(\epsilon+M_{k,t})^a}+\delta\right)^r-\delta^r.$$

Here $H=256$, $\tau=0.2$ s, $a=0.98$, $\delta=2$, $r=0.5$, and the PCEN numerical floor is $10^{-12}$. The smoother starts from the first observed frame; frames earlier than 0.2 s are omitted for the new spectral features to make their time support comparable. PCEN is computed separately per one-second clip. It therefore is not an implementation of long-running noise estimation on a continuous microphone stream.

To combine unlike feature units, the calibration ordinary-background median $\mu_j$ and robust scale $\sigma_j$ define

$$z_j=\operatorname{clip}\left(\frac{s_j-\mu_j}{\sigma_j},-20,20\right),\qquad s_{\mathrm{fusion}}=\frac{z_1+z_2}{2},$$

where $\sigma_j$ is the maximum of IQR/1.349, 0.1 times standard deviation and $10^{-9}$. The factor 1.349 maps the interquartile range of a Gaussian to its standard deviation; it is a scaling convention, not a Gaussian assumption about background tails. The harmonic score is combined with absolute high-frequency evidence, relative high-frequency energy or PCEN. No target evaluation windows are used in each local fold's calibration, but other labeled groups from the target domain are required.

### 8.4 Label-assisted calibration results

| Domain | V1 original PD / PFA (%) | V1 local all-negative PD / PFA (%) | Harmonic + calibrated high-band PD / PFA (%) |
|---|---:|---:|---:|
| ITU | 89.76 / 0.67 | 97.92 / 6.67 | 95.99 / 6.00 |
| Svanstrom | 95.33 / 91.53 | 47.67 / 4.24 | 56.67 / 4.07 |
| SEU | 36.61 / 37.50 | 0.89 / 1.79 | 11.61 / 0.89 |
| UaVirBASE | 100.00 / 89.71 | 84.96 / 5.39 | 86.52 / 5.39 |

Source: `results/adaptive_acoustic_dsp/metrics.csv`, `original_zero` and `all_negatives` arms. The historical threshold and calibrated score are evaluated over the same archive, but the calibrated threshold requires known local negative groups. In UaVirBASE, V1 false positives decrease from 183 to 11 and 435 of 512 drone windows are detected. This is substantial evidence that threshold mismatch explains a large part of that detector's failure. By contrast, SEU V1 detects only one of 112 drone windows after all-negative calibration: the representation itself provides little useful separation at a conservative operating point.

Relative high-band fusion gives Svanstrom AUC 0.9247 with PD 58.00% and PFA 3.39%; the equivalent UaVirBASE result is AUC 0.9154, PD 70.70% and PFA 6.37%. Harmonic–PCEN fusion does not consistently improve the comparison: on UaVirBASE, AUC falls to 0.8589 and PFA rises to 9.80%. Removing absolute level can remove useful source evidence as well as nuisance gain. The appropriate conclusion is conditional: normalization is a tool for controlling particular nuisance variables, not a guarantee of domain invariance.

![Local background calibration](../../figures/02_adaptive_calibration.png)

*Figure 8.1. Label-assisted calibration of the V1 score. The result uses other recording groups from the evaluated domain; it is not an autonomous receiver and must not be interpreted as zero-shot deployment.*

### 8.5 Causal adaptive threshold receiver

The labeled calibration assumption motivated a second experiment using only a chronological score sequence. The receiver has no access to the true class, recording identifier or future scores. After a common ten-window warm-up, a history of up to 30 accepted scores is maintained. At time $t$ the threshold is computed from the preceding history $\mathcal H_{t-1}$, the decision is made, and only then can the history be updated.

$$\tau_t=Q_{0.95}^{\mathrm{emp}}(\mathcal H_{t-1}),\qquad d_t=\mathbf 1\{s_t>\tau_t\}.$$

The empirical quantile here denotes the exact order statistic of Section 8.2, not a linearly interpolated percentile. With ten reference samples it equals their maximum; with 30 it equals their second-highest value. Four policies were tested:

| Policy | Update logic |
|---|---|
| Frozen | Threshold zero in the original standardized margin; no updates |
| Rolling | Add every observed score to the bounded history |
| Gated | Add a score only if it does not trigger a detection |
| Gated with timeout | Same gate; force one update after 20 consecutive detections and reset the counter |

The common warm-up is excluded from all performance denominators, including the frozen method. Coverage must be reported because a receiver that abstains at startup has not necessarily detected or rejected those windows. The rolling policy can absorb a persistent source into its reference distribution. With a fixed history, the gated policy cannot directly increase the threshold by inserting a value that does not exceed it, although eviction and subsequent history changes alter the distribution. It can therefore remain over-sensitive after an increase in background level. Forced updates are a heuristic compromise and cannot identify the cause of the elevated score.

The synthetic identifiability control uses the exact same score trace for two different semantic situations: a persistent drone and a persistent background step. A deterministic receiver observing only this scalar trace must issue identical decisions in both situations. The desired decisions are opposite. Therefore no threshold-history rule can simultaneously guarantee retention of the first case and rejection of the second without additional distinguishing observations or assumptions. This is a structural identifiability argument, not a failure of a particular hyperparameter search.

### 8.6 Archived blocks versus real consecutive recordings

Two archive scenarios use each window once in constructed recording-group blocks, with either background or drone at startup. They are replay simulations, not a continuous field chronology. A second investigation extracted complete consecutive one-second windows from 20 original UaVirBASE recordings (16 drone, four background) using the existing audio archive, with sample-level feature parity checks against archived windows where the timestamps coincide. Each source file has a single label. Additional episodes join a background prefix, a complete drone recording and a background suffix; separate episodes join two background recordings. The joins are artificial, and the four background recordings are reused across episodes, so these are dependent tests.

| V1 receiver policy | Natural single recording PD / PFA (%) | Stitched background–drone–background PD / PFA (%) |
|---|---:|---:|
| Frozen | 100.00 / 89.63 | 100.00 / 94.44 |
| Rolling | 8.33 / 9.84 | 20.31 / 2.22 |
| Gated | 22.50 / 45.21 | 100.00 / 25.00 |
| Gated with timeout | 22.50 / 45.21 | 96.09 / 3.89 |

Source: `results/autonomous_acoustic_receiver/metrics.csv`. Natural coverage is 856/1,056 (81.06%); stitched coverage is 1,360/1,520 (89.47%). The favorable stitched timeout result is 615/640 detected positives and 28/720 false positives. On the background-to-background switch control, however, that policy produces 42/200 false positives (21%). Its natural cold-start behavior is also poor. The strong stitched result is therefore evidence about one particular episode construction, not a validated deployment detector. In the archived block experiments, gated timeout on V1 gives PD/PFA about 64.09/12.14% on ITU, 71.00/41.90% on Svanstrom, 53.57/45.10% on SEU and 71.29/37.63% on UaVirBASE.

The engineering result is that adaptation requires source-aware information beyond a scalar threshold. The next investigation explicitly models structured acoustic excess and the spectral floor.

---

## 9. Joint structured-source and background spectral estimation

### 9.1 Observation model and identifiability

Consider a short-time acoustic observation $x[n]=s[n]+b[n]$. In the frequency domain $X=S+B$, and the expected spectral power is

$$\mathbb E|X|^2=\mathbb E|S|^2+\mathbb E|B|^2+2\operatorname{Re}\mathbb E[SB^*].$$

The last term vanishes under a suitable uncorrelated-source assumption. Even then, observing one total power value per frequency does not uniquely identify two unknown component powers. Any decomposition into nonnegative values summing to the observed power is algebraically admissible. A physically motivated constraint is needed. The implemented estimator uses locally concentrated harmonic excess as that constraint, not a claim that all drone acoustics are harmonic or that all harmonic sounds are drones.

Three estimators were compared: a current-window local spectral reference; a joint temporal reference protecting candidate source bins; and the same joint reference without protection. The last comparison isolates the proposed anti-contamination mechanism. The parameters are fixed descriptive engineering choices, not coefficients optimized on an unseen independent evaluation set.

### 9.2 Frequency-local floor and harmonic hypothesis

Each one-second waveform produces a Welch density spectrum $p_t[k]$ with a 2,048-sample Hann window, 1,536-sample overlap and constant detrending. At 22,050 Hz the bin spacing is $\Delta f\approx10.77$ Hz. The local floor $\ell_t[k]$ is the 35th percentile of the 13-bin neighborhood, floored at $10^{-24}$. It follows smooth broadband changes while leaving isolated narrow peaks above the floor; it is not a measured noise-only spectrum.

For a proposed harmonic spacing $f_0$, the search evaluates eight harmonic orders $h=1,\ldots,8$, with $f_0=80,85,\ldots,500$ Hz. The peak contrast around harmonic $h$ is

$$c_h(f_0)=\max_{k\in\{k_h-1,k_h,k_h+1\}}10\log_{10}\frac{p_t[k]+\epsilon}{r_t[k]+\epsilon},\qquad k_h=\operatorname{round}(hf_0/\Delta f).$$

Here $r_t$ is the chosen reference. Let $c_{[5]}$ denote the fifth-largest contrast among the eight. The comb margin is

$$m(f_0)=\min\{\operatorname{median}_h c_h(f_0)-5,\ c_{[5]}(f_0)-4\},\quad m_t=\max_{f_0}m(f_0).$$

A positive margin requires both sufficient median contrast and several supported lines. For the selected spacing, a mask $A_t[k]$ includes five bins around each peak having at least 4 dB contrast. The candidate spacing is a descriptor of the inferred comb; it is not necessarily the physical rotor speed. Harmonic multiples, subharmonics and acoustic interference can produce ambiguous candidate spacings.

### 9.3 Source extraction, residual and protected temporal state

For the local estimator $r_t=\ell_t$. For the joint estimator, a state $u_{t-1}$ summarizes the past spectral reference. It is scaled toward the current off-peak level using the median log-ratio of the current local floor and the old state over 80–9,000 Hz outside the local candidate mask. The scale change is clipped to a factor between 0.01 and 100. The scaled prediction $v_t$ is constrained by the current local floor before blending:

$$r_t[k]=\sqrt{\ell_t[k]\operatorname{clip}(v_t[k],0.25\ell_t[k],4\ell_t[k])}.$$

This limits the impact of an obsolete history. At initialization, the local floor supplies the reference. Given the selected mask, the structured source power estimate and residual are

$$\widehat S_t[k]=\mathbf 1\{m_t>0\}A_t[k]\max(p_t[k]-r_t[k],0),\qquad \widehat B_t[k]=p_t[k]-\widehat S_t[k].$$

The residual is nonnegative and total power is conserved by construction. Integrated estimated source power is $\Delta f\sum_k\widehat S_t[k]$, and its fraction of total observed power is a candidate feature. Power conservation validates the algebra but not the correctness of component assignment. Drone broadband radiation can remain in the residual, and unrelated narrowband interference can be assigned to the structured source.

The historical state updates using a frequency-smoothed target that substitutes the reference at bins protected by either the current or local positive harmonic hypothesis:

$$u_t=0.85r_t+0.15\mathcal L\{A_t^{\mathrm{protect}}r_t+(1-A_t^{\mathrm{protect}})p_t\},$$

where $\mathcal L$ is the same local percentile operator. The no-protection arm sets the protection mask to zero. The local arm has no dependence on previous spectra. All methods operate causally at the end of each observation window. No waveform reconstruction, phase estimation or independent-source separation is claimed.

### 9.4 Synthetic power-domain controls

Controlled mixtures were generated directly in the power domain so that the component power arrays are known. They test an assumption of additive spectral powers and a structured signal family, not a realistic room acoustic simulator or proof of recovery on real waveforms. The normalized absolute power estimation error for a known component $S$ can be expressed as

$$e_S=\frac{\sum_k|\widehat S[k]-S[k]|}{\sum_k S[k]},$$

with the error evaluated for valid nonzero source cases in the synthetic campaign. The background error is analogous. The joint estimator yielded the following source-arrival results:

| Nominal SNR (dB) | PD (%) | Source NMAE | Background NMAE |
|---:|---:|---:|---:|
| -15 | 0 | 1.0000 | 0.0205 |
| -5 | 100 | 0.1547 | 0.0207 |
| +5 | 100 | 0.0552 | 0.0473 |
| +15 | 100 | 0.0279 | 0.3040 |

Source: `results/joint_acoustic_estimation/synthetic_metrics.csv`, `source_arrival`, `joint`. At low SNR the detector does not extract the source. At high SNR source error decreases, but even a small relative source error can be large relative to the remaining background power. Detection and background-estimation accuracy therefore need not improve together. Background-level step tests give zero false positives under the chosen synthetic controls. In contrast, a harmonic interferer gives 55.56% false positives at -5, +5 and +15 dB (25 active interference windows among 45 evaluated windows). The detector responds to the imposed acoustic structure regardless of its semantic class. This is an intentional ambiguity test.

![Synthetic PSD decomposition](../../figures/03_source_estimation.png)

*Figure 9.1. Synthetic spectral power decomposition. Component truth is available for this artificial control; residuals on real recordings have no independently measured background ground truth.*

### 9.5 Real-data comparison and the matched-subset audit

The local estimator provides a particularly important control: if the joint method does not beat the current-window-only score, the additional state is not justified by the measured objective. On the archived background-start blocks the local and joint AUC values are:

| Domain | Local AUC | Joint AUC | Joint PD / PFA (%) |
|---|---:|---:|---:|
| ITU | 0.9123 | 0.9058 | 86.50 / 24.29 |
| Svanstrom | 0.7371 | 0.7102 | 57.67 / 26.95 |
| SEU | 0.4273 | 0.3916 | 34.82 / 56.86 |
| UaVirBASE | 0.9205 | 0.8660 | 35.74 / 1.55 |

The local method has better AUC in all four comparisons. On the natural consecutive UaVirBASE subset, the local detector has PD 82.50%, PFA 0% and AUC 0.9966; the joint method has PD 84.17%, PFA 1.33% and AUC 0.9891. Source-bin protection did not yield a convincing improvement over the no-protection control. The joint estimator demonstrates a causal component model, but its extra state has not improved the overall discrimination benchmark.

The large difference between local PD on the UaVirBASE full archive and consecutive recordings warranted an additional audit. The same fixed local margin is compared across increasingly matched subsets:

| Subset | Positive windows | PD (%) |
|---|---:|---:|
| Full archive | 512 | 30.08 |
| Archive, selected 16 drone groups | 64 | 79.69 |
| Archive, exactly matched eligible timestamps | 48 | 77.08 |
| Natural consecutive windows after warm-up | 480 | 82.50 |
| Archive, remaining 112 drone groups | 448 | 22.99 |

Source: `results/final_acoustic_dsp_study/subset_audit.csv`. The full archive includes 128 drone groups; the 16 selected recordings represent a particular subset, not a random sample of all conditions. The sharp rise already occurs within archived windows from those groups. Because the local score has no state, chronology cannot explain that rise in its own score. Recording selection explains much of the apparent gain. The remaining 112 groups have no negative examples in their isolated subset, so no standalone PFA or AUC can be assigned to that row. This is a useful safeguard against overly optimistic interpretation of a favorable field subset.

### 9.6 Residual feature analysis and calibration transfer

The final DSP campaign assessed whether removing structured power provides new discrimination information. Consider a high-band relative feature before and after the extraction:

$$q_{\mathrm{raw}}=\frac{\sum_{k\in\mathcal B}p[k]}{\sum_kp[k]+\epsilon},\qquad q_{\mathrm{res}}=\frac{\sum_{k\in\mathcal B}\widehat B[k]}{\sum_k\widehat B[k]+\epsilon}.$$

The 4.5–6.5 kHz band lies above the maximum comb frequency (eight times 500 Hz, plus search and mask width). Its absolute power therefore remains unchanged by the implemented extraction. The relative feature changes predominantly through its denominator. It must not be described as a newly observed high-frequency component or as verified noise removal.

| Domain | Raw relative AUC | Residual relative AUC | Paired group-bootstrap change (95% interval) |
|---|---:|---:|---:|
| ITU | 0.6094 | 0.6467 | +0.0373 [0.0178, 0.0725] |
| Svanstrom | 0.7947 | 0.8115 | +0.0168 [0.0030, 0.0327] |
| SEU | 0.4588 | 0.4556 | -0.0032 [-0.0065, -0.0003] |
| UaVirBASE | 0.8518 | 0.8523 | approximately +0.0005 |

Source: `representation_metrics.csv` and `paired_group_bootstrap.csv` from the final DSP study. Intervals resample recording groups jointly for both scores and are conditional on fixed algorithms. On ITU, some bootstrap draws lack one class and are excluded; the valid count is 387 of 400. These are exploratory intervals, not a familywise significance test.

Fusing the local margin with absolute high-band evidence and calibrating on other local groups yields PD 76.71% (ITU), 35.33% (Svanstrom), 5.36% (SEU) and 86.13% (UaVirBASE), at PFA 6.67%, 3.05%, 2.68% and 4.90% respectively. When calibration excludes the target domain, PD becomes 10.24%, 54.67%, 1.79% and 8.98%, with different PFA values. The large changes emphasize that an interpretable representation and a transferable threshold are different achievements. The measured median desktop cost of the local PSD-plus-component processing is approximately 2.00 ms per one-second window; acquisition time and embedded implementation remain separate issues (Chapter 13).

---

## 10. CNN-guided discovery of interpretable acoustic features

### 10.1 Research objective and matched control

Rather than treating a CNN solely as a final classifier, the next hypothesis was that its learned spectral sensitivities could guide construction of useful scalar DSP features. A critical design requirement is a matched conventional feature-selection control. If a CNN nominates a frequency region and an engineer then selects the best scalar feature using the target dataset, apparent success could simply reflect target-driven search. Here, CNN attribution ranks candidate bands using calibration data only; the guided DSP search is restricted to the nominated bands, while the control can select from the complete candidate bank using the same calibration objective. Both resulting scores are evaluated unchanged on the held recordings.

The complete archive contains 2,854 windows and 353 recording groups. Three pooled rotations use one fold for fitting, one for calibration and one for evaluation. Five leave-domain-out partitions use the two nonzero folds from all source domains for fitting, source fold zero for calibration, and the entire target domain for evaluation. DDL contributes positives only; its own evaluation supplies PD but no binary AUC or PFA. The held target is excluded from training, threshold calibration and candidate selection. Nevertheless, all five domains are development-exposed from the broader project, so these are not fully blind independent tests.

### 10.2 Spectrogram frontend and neural architecture

The scratch CNN uses a 1,024-point Hann STFT with hop 256, without boundary padding. Adjacent time frames are averaged in power; the linear frontend also averages adjacent frequency bins into 256 rows. The alternate frontend uses 96 area-normalized triangular Mel filters. The log-power map is clipped to a fixed range:

$$u(P)=\operatorname{clip}\left(\frac{10\log_{10}(\max(P,10^{-12}))+60}{60},-1,1\right).$$

Three convolutional layers with 12, 24 and 32 output channels use ReLU activations. Global average and maximum pooling of the final 32 feature maps are concatenated into a 64-dimensional embedding $e$. A linear head produces a binary logit $s=w^Te+b$. The model is trained for eight epochs using AdamW (learning rate 0.002, weight decay 0.0001). The sampler assigns equal mass to each class, equal mass to represented domains within a class, and equal mass to groups within each domain/class. For a window in a class with $D_y$ represented domains, a domain containing $G_{yd}$ groups of that class and a group containing $n_{ydg}$ such windows,

$$w_i=\frac{1}{2D_yG_{yd}n_{ydg}}.$$

This weighting prevents long recordings and the majority class from dominating the expected training sample. It cannot remove domain-specific cues present in the input. Sixteen networks are fitted across two frontends and eight partitions, each with a single fixed seed for this campaign.

### 10.3 Attribution, candidate construction and selection

A frequency occlusion replaces rows belonging to a chosen band with the corresponding training-derived median reference. Temporal quarter occlusion, deterministic frame permutation and approximate +/-12 dB gain interventions provide complementary controls. The attribution measure for a band $B$ is the difference between original and intervened AUC:

$$I_B=\operatorname{AUC}(s(x))-\operatorname{AUC}(s(T_Bx)).$$

This measures the effect of a specific replacement intervention on a trained network. It is not a causal measurement of the acoustic source. Occlusion bands have different widths, and replacement can create unnatural feature combinations. Grad-CAM maps were also generated on a fixed selection of distinct groups, using the gradient of the class-oriented score with respect to the last convolutional activations. In standard notation, with activation $A^k$ and target score $s_y$,

$$\alpha_k=\frac{1}{HW}\sum_{i,j}\frac{\partial s_y}{\partial A^k_{ij}},\qquad L=\operatorname{ReLU}\left(\sum_k\alpha_k A^k\right).$$

The maps are upsampled for visualization. They identify score-sensitive locations in the network, not physical source power or verified regions of a drone's spectrum.

The scalar bank contains four features per band: median absolute log energy, median relative energy, mean positive local spectral contrast summarized by its median across time, and temporal standard deviation of log energy. Nine bands from 0 to the Nyquist boundary yield 36 candidates. RMS and spectral flatness are additional descriptive concepts. The guided procedure nominates the top two bands by calibration macro AUC drop, and chooses the signed candidate maximizing calibration macro AUC inside them. Conventional selection uses all 36 candidates. Testing both signs is important: an observed band can be negatively associated with the class under a particular training environment. A sign reversal selected on calibration is legitimate within that protocol; one chosen after seeing the target labels is not.

The same background robust scaling as Section 8.3 permits a fixed equal-weight fusion of the chosen candidate and historical harmonic score. Source threshold selection uses the maximum empirical 95% threshold across calibration negative domain/stratum pairs. No target thresholds are optimized.

### 10.4 Transfer results and feature discoveries

| Excluded domain | Linear CNN AUC | Conventional DSP | CNN-guided DSP | Guided DSP + harmonic |
|---|---:|---:|---:|---:|
| ITU | 0.0919 | 0.5374 | 0.1614 | 0.9052 |
| Svanstrom | 0.4790 | 0.5387 | 0.6814 | 0.7831 |
| SEU | 0.3332 | 0.4494 | 0.7132 | 0.5979 |
| UaVirBASE | 0.7771 | 0.8165 | 0.5361 | 0.8569 |

Source: CNN discovery `summary_metrics.csv`, linear leave-domain-out. For SEU, the guidance nominates absolute energy in 80–300 Hz, achieving AUC 0.7132 versus 0.4494 for the conventional candidate. The paired group-bootstrap difference is +0.264 with interval approximately [0.034, 0.496]. Yet the source-calibrated operating point yields zero detections and zero false alarms. The discovery improves ranking, not the transferred operating threshold. On ITU and UaVirBASE the guided feature performs worse than the conventional selection. CNN attribution therefore provides hypotheses, not a universally superior selection rule.

For Svanstrom, a guided 6.5–9 kHz absolute-energy feature combined with the historical harmonic score gives PD 52.67% and PFA 1.02%, compared with 37.67% and 0.68% for recalibrated harmonic alone. The fusion detects 158 of 300 positives and yields six false positives among 590 negatives, with no observed helicopter false positive in this evaluation. Its AUC 0.7831 is lower than harmonic alone (0.8482). The improvement is at these particular operating points, not uniform improvement over the ROC curve.

Across the 16 model configurations, 80–300 Hz appears in 13 of the 32 top-two band nominations. The 0–80 Hz and 6.5–9 kHz regions each appear six times. The 4.5–6.5 kHz region, previously important to V1 on UaVirBASE, is not nominated among the top two. The differences imply that the models exploit different evidence, not that any of these bands is uniquely characteristic of all drones. Low frequencies also contain wind, traffic, machinery and recording artifacts.

### 10.5 Domain information and temporal sensitivity

A multinomial domain-identification probe is trained on calibration embeddings within each acoustic class and evaluated on distinct groups. This controls the most obvious class-composition shortcut; DDL contributes only to the positive-class domain task. Balanced accuracy is about 80.6% (linear) and 82.9% (Mel) among drone recordings, versus a 20% five-domain chance reference. Background balanced accuracies are about 85.6% and 89.5%, versus a 25% four-domain reference. High domain identifiability means the representation retains recording-domain information; it does not by itself prove the classifier uses that information causally.

Pooled AUC drops of about 0.120 and 0.122 under 80–300 Hz occlusion indicate model sensitivity to low-frequency information. A +12 dB input perturbation reduces mean AUC by about 0.185 and 0.215, respectively. Temporal shuffling changes mean AUC by only about 0.006 and -0.001. The latter is consistent with the global-pooling architecture relying heavily on spectral statistics rather than fine temporal order; it does not establish that temporal evolution is generally irrelevant to acoustic detection. In particular, short one-second windows and aggressive pooling constrain what temporal dynamics the network can observe.

This motivates testing nuisance suppression directly, rather than merely increasing network width or training duration.

---

## 11. Domain-robust learning and class-conditional adversarial training

### 11.1 Controlled architecture comparison

Four matched arms reuse the linear-frequency CNN and the same eight group-separated partitions. They use two training seeds, eight epochs each, yielding 64 training runs and 512 recorded epochs. The arms are raw input, centered log-power input, centered input with simulated channel perturbations, and the same perturbations plus class-conditional domain-adversarial learning. A fixed architecture and matched partitioning reduce confounding; two seeds are a sensitivity check, not a complete estimate of training variability.

For the centered input,

$$\widetilde u_{k,t}=u_{k,t}-\frac{1}{KT}\sum_{j,v}u_{j,v}.$$

Uniform log-power offsets cancel exactly only before clipping or flooring effects. The implementation centers an already clipped map, so negative gain that drives bins into the floor can still destroy information. The augmentation is a smooth digital proxy for gain and frequency-response variation: random gain within +/-12 dB, tilt coefficient within +/-6 dB and sinusoidal ripple amplitude within +/-4 dB, followed by clipping and centering. It does not simulate microphone saturation, nonlinear transduction, true acoustic propagation or all relevant interference sources.

### 11.2 Gradient reversal and conditional domain prediction

Let $\theta_f$ parameterize the shared feature extractor, $\theta_c$ the acoustic class head and $\theta_{d,y}$ a domain head specific to acoustic class $y$. The binary class loss is standard cross entropy. Domain cross entropy is computed separately for represented classes and averaged over active terms. Conceptually, the shared extractor seeks to minimize

$$L_f=L_{\mathrm{class}}-\lambda L_{\mathrm{domain}},\qquad \lambda=0.2,$$

while the domain heads minimize $L_{\mathrm{domain}}$. A gradient reversal operator implements the different objectives in one backpropagation pass: its forward output is the embedding unchanged and its backward gradient toward the encoder is multiplied by $-\lambda$. Thus the class head preserves class discrimination, the domain head learns to identify source domains, and the feature extractor receives a competing signal to make that identification more difficult. Separate heads avoid asking a background embedding to predict a domain that has no background training examples. This matters because DDL contributes positive-only data.

This optimization does not imply statistical independence of class and domain representations. A weak adversarial head, an unsuitable trade-off weight, insufficient training or genuine class/domain correlation can prevent invariance. The downstream domain probe is a separate diagnostic and may recover information unavailable to the training adversary. No adversarial weight search was performed against the target domains.

### 11.3 Two-seed held-domain comparison

| Domain | Raw | Normalized | Normalized + augmentation | Conditional adversarial |
|---|---:|---:|---:|---:|
| ITU | 0.1883 | 0.1948 | 0.2183 | 0.2620 |
| Svanstrom | 0.5556 | 0.5268 | 0.5441 | 0.5795 |
| SEU | 0.3806 | 0.6081 | 0.6307 | 0.6502 |
| UaVirBASE | 0.7302 | 0.8780 | 0.8220 | 0.8302 |
| Equal-domain mean | 0.4637 | 0.5519 | 0.5538 | 0.5805 |

Source: `seed_summary.csv`, CNN method, leave-domain-out, binary domains. Gain normalization produces a substantial improvement on SEU and UaVirBASE. The adversarial arm increases overall mean AUC by 0.1168 relative to raw input, but ITU remains below chance and Svanstrom remains only moderately discriminative. SEU improvements versus raw are +0.298 and +0.242 for the two adversarial seeds. The corresponding conditional group-bootstrap intervals exclude zero; the differences between adversarial and augmented arms have intervals including zero for both seeds. The data support the benefit of normalization and perturbation training more strongly than a specific additional adversarial effect.

![CNN transfer comparison](../../figures/04_cnn_generalization.png)

*Figure 11.1. Matched CNN input and training modifications. Two-seed results improve some held-domain discrimination without establishing domain invariance.*

The transferred adversarial operating point is still inadequate: on ITU PD 0.22%, PFA 0%; on Svanstrom PD 7.00%, PFA 10.59%; on SEU PD 55.80%, PFA 35.71%; on UaVirBASE PD 3.22%, PFA 0%. These are means of separate seed-level evaluations rather than the decisions of a single deployed ensemble. On SEU, the average replay false-positive rate is 54.46%, despite improvement over the raw model. No operational success follows from the AUC increase alone.

### 11.4 Did the representation become domain invariant?

| Arm | Drone-domain probe BA (%) | Background-domain probe BA (%) |
|---|---:|---:|
| Raw | 82.45 | 88.42 |
| Normalized | 71.99 | 82.32 |
| Normalized + augmentation | 69.60 | 80.41 |
| Conditional adversarial | 74.06 | 83.58 |
| Balanced chance reference | 20.00 | 25.00 |

The channel-augmented model gives the lowest identification accuracy, not the adversarial one. All remain well above chance. A useful distinction is therefore observed between a training objective intended to suppress a nuisance and evidence that suppression has actually occurred. Positive digital-gain stress changes are essentially eliminated by centering in the reported pooled AUC diagnostic; negative gain still incurs some loss due to flooring, reduced by augmentation. For negative 12 dB stress, mean AUC reduction is 0.122 (raw), 0.048 (normalized), 0.020 (augmented) and 0.016 (adversarial). The numerical result supports robustness to these specific interventions, not to arbitrary changes of microphone or environment.

### 11.5 Fine-frequency investigation and return to DSP

The original low-band nomination motivated a higher-resolution STFT with 4,096 samples, hop 1,024 and bin spacing 5.38 Hz. Three nonoverlapping subbands (80–150, 150–220 and 220–300 Hz) each provide the same four feature types, extending the candidate bank from 36 to 48. The finer spectral grid also increases the duration of a frame, so it trades temporal resolution for frequency resolution; it is not simply a free increase in information. The full-band feature uses the earlier frontend and is not an exactly bandwidth-only ablation of the new STFT.

| Absolute energy band | ITU AUC | Svanstrom AUC | SEU AUC | UaVirBASE AUC |
|---|---:|---:|---:|---:|
| 80–150 Hz | 0.7381 | 0.3803 | 0.7046 | 0.5072 |
| 150–220 Hz | 0.9921 | 0.4165 | 0.7100 | 0.5778 |
| 220–300 Hz | 0.9727 | 0.3021 | 0.6853 | 0.6419 |
| 80–300 Hz | 0.8667 | 0.3802 | 0.7132 | 0.5361 |

These fixed positive-direction diagnostic AUCs use target labels for measurement, not for selecting an operational threshold. In ITU the 150–220 Hz region alone gives near-perfect ranking, while on Svanstrom it ranks poorly in the same direction. SEU's narrower bands do not exceed the broad low-band diagnostic. The band association is real in the evaluated data but cannot be identified as a universally valid physical source signature.

Mean held-domain AUC of conventional scalar DSP selection is 0.5855, versus 0.4693, 0.5652, 0.5496 and 0.5404 for guidance from the raw, normalized, augmented and adversarial arms. The corresponding guided-plus-harmonic results are roughly 0.775–0.788, versus 0.792 for conventional-plus-harmonic. Thus the more elaborate nuisance suppression does not establish a general advantage for DSP discovery. This negative result motivates using acoustic knowledge learned from a much larger external corpus rather than continuing to optimize small scratch CNNs against the same datasets.

---

## 12. Pretrained acoustic representations and DSP–neural fusion

### 12.1 Motivation and pretrained model selection

The final campaign tests transfer learning with two general-purpose acoustic models: Audio Spectrogram Transformer (AST) and Contrastive Language–Audio Pretraining (CLAP). In conceptual terms, AST models relationships among spectrogram patch representations using self-attention, whereas CLAP learns an acoustic representation aligned with a language representation. These different training objectives provide a useful contrast with the small binary CNN. The project uses the pretrained audio embedding only, not a language prompt as the final classifier.

For a transformer layer, scaled dot-product attention has the form

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(QK^T/\sqrt{d_k})V.$$

The attention mechanism allows interactions among token positions rather than using only local convolutions; this is a general architectural explanation, not evidence that the final AST detector exploits a particular physical temporal relation. CLAP's contrastive pretraining encourages matched audio and text representations to have higher similarity than mismatched pairs. Both pretrained representations may nevertheless encode microphone response, noise and corpus-specific recording context. Broad pretraining is a hypothesis for transfer, not proof of invariance.

The exact pretrained artifact identities are preserved in the overnight review ZIP:

| Model | Repository | Recorded revision |
|---|---|---|
| AST | `MIT/ast-finetuned-audioset-10-10-0.4593` | `f826b80d28226b62986cc218e5cec390b1096902` |
| CLAP | `laion/clap-htsat-unfused` | `79b58ed25fc00386262a2bea4b19fd21dc4310a0` |

The script downloads Safetensors checkpoints and configuration only, disables remote code execution, records hashes and checks missing/mismatched model parameters. The revision records contain checkpoint SHA256 values; checkpoint bytes are not included in the review bundle and have not been independently rehashed during report drafting. Licensing and redistribution are separate release gates. The model repositories and their provenance records are primary implementation identifiers; they do not establish absence of overlap between pretraining corpora and the project recordings.

### 12.2 Input views and cached embedding extraction

Three main waveform views are processed: original waveform, global RMS-normalized waveform, and normalized waveform with simulated channel and colored-noise perturbation. For the normalized view, mean is removed and the RMS $r_x$ is measured:

$$x_{\mathrm{norm}}=\min(100,0.05/\max(r_x,10^{-10}))(x-\bar x).$$

The gain cap prevents arbitrary amplification of very weak signals; 0.05 is a digital amplitude target, not a physical sound-pressure calibration. No clipping is performed in this transform. Augmentation applies smooth FFT-domain tilt and ripple to the waveform and adds colored noise at a sampled nominal SNR between 8 and 25 dB. The perturbation is deterministic per window under the fixed seed. This yields an approximate nuisance control, not a complete acoustic channel model. It is applied to source fitting examples for augmentation training; clean evaluation and explicit stress views remain distinguishable.

Each waveform is resampled to the pretrained feature extractor's declared sampling rate using polyphase resampling. The original sampling rate is 22,050 Hz, so resampling to a higher rate cannot recover missing high-frequency information. One-second windows are shorter than the usual contexts of these models; the pretrained processor handles the input length, with CLAP configured to repeat-pad and use its documented truncation option. Padding or repetition can introduce artificial structure, and the results are conditional on this frontend. AST uses its pooled output and CLAP its projected audio embedding. Expensive embeddings are cached for reuse by lightweight downstream probes.

The additional DSP representation contains 55 features: the expanded 48-band candidate statistics, RMS, spectral flatness, the local structured-source score, estimated source fraction, residual high-relative energy, estimated spacing and supported harmonic count. Historical V1, harmonic and high-frequency margins remain separate reference scores. This distinction prevents a hybrid from silently inheriting historical development information while being described as a purely matched source-trained learner.

### 12.3 Probe models, dimensionality reduction and fusion

For a frozen pretrained embedding $e(x)$, source-fit standardization supplies per-coordinate means and scales. A logistic probe uses

$$s(x)=w^T\operatorname{standardize}(e(x))+b.$$

The regularized logistic implementation uses $C=0.1$ and the same class/domain/group balancing weights as the scratch study. A PCA arm reduces standardized embeddings to at most 32 components using source-fit data only. PCA selects directions of large source variance, not necessarily discriminative or domain-invariant directions. It can remove redundant variation but can also preserve nuisance variation. A nonlinear adapter uses a 64-unit linear layer, layer normalization, ReLU, dropout 0.15 and a binary output; it trains for eight epochs with AdamW. These adapters learn a decision mapping without updating the frozen backbone.

A DSP-only standardized linear probe is the matched conventional learning control. Early fusion concatenates neural and DSP representations before fitting the decision model. Late fusion combines separately fitted scores after background robust normalization, as in Section 8.3. Neural and neural–DSP ensemble arms combine selected representations with fixed score combination rules. A separate fusion with the historical harmonic margin is labeled explicitly as a historical-reference hybrid. Comparing these arms asks whether complementary evidence is present and whether the method of combination matters. It does not presume all forms of fusion will improve classification.

The half-group fit control retains a deterministic subset of source groups per domain/class. It tests the contribution of the represented source group count, not the value of genuinely new environments. Increasing samples from the same few domains need not improve transfer. For automatic source-only architecture selection, each candidate is scored using calibration macro AUC and worst represented source-domain PD at the conservative threshold. The principal selector prioritizes the worst source PD, breaking ties by macro AUC; the alternative prioritizes macro AUC. The selected architecture and threshold are then evaluated without target-driven reselection. The retrospective best held-domain method is reported for scientific comparison, not as the output of a blind deployable selector.

### 12.4 Overnight campaign completion and fine-tuning limitation

The campaign took approximately 5 h 25 min of wall time. Both pretrained models completed raw, normalized and augmented feature extraction. All five frequency occlusions and both gain-stress views were generated for each model, and the final lightweight analysis completed. A missing dependency was installed successfully after the initial dependency check failed. The four AST last-block tuning stages for binary target domains each timed out after 1,500 s; the DDL stage completed. For DDL, the tuned AST yields PD 2.0% (4/200), and its DSP hybrid yields PD 17.5% (35/200). PFA and AUC are unavailable because DDL has no negative windows. These isolated positive-only results cannot establish whether fine-tuning improves binary generalization. There is no completed matched four-binary-domain fine-tuning benchmark.

The proposed sixth independent dataset was not evaluated; a verified independent local manifest was not supplied. All five existing domains have influenced research decisions. The campaign therefore establishes a held-domain development comparison rather than blind external validation. The 69-file review manifest verified the included aggregate artifacts, not the full underlying checkpoint or embedding caches.

### 12.5 Held-domain discrimination and pooled performance

| Method | Mean binary-domain AUC | Worst-domain AUC | Worst-domain PD (%) | Maximum domain PFA (%) |
|---|---:|---:|---:|---:|
| Scratch CNN, two-seed raw | 0.4637 | 0.1883 | — | — |
| Conditional adversarial CNN, two-seed | 0.5805 | 0.2620 | — | — |
| CLAP raw nonlinear adapter | 0.6349 | 0.5630 | 2.37 | 43.75 |
| AST raw PCA | 0.6892 | 0.5647 | 0.59 | 64.29 |
| CLAP normalized linear + historical harmonic | 0.7895 | 0.5918 | 4.49 | 60.71 |
| Frozen harmonic reference | 0.8070 | 0.5524 | 17.86 | 7.14 |
| Frozen V1 reference | 0.8163 | 0.5572 | 36.61 | 91.53 |

Source: overnight `macro_transfer.csv` and two-seed `seed_summary.csv`. The historical CNN and DSP references have different development and training budgets; this is not a controlled ablation of pretraining alone. The mean is an equal average over four binary domains, not a single pooled-window AUC. Worst PD and maximum PFA need not occur in the same domain.

For the AST raw PCA probe, the held-domain AUCs are 0.7430 (ITU), 0.5647 (Svanstrom), 0.6205 (SEU) and 0.8285 (UaVirBASE). The large ITU increase relative to the scratch and adversarial CNNs is the main improvement. Yet the transferred AST threshold detects only 3 of 512 UaVirBASE positives, despite good AUC, and produces 72 of 112 SEU false positives. This again separates score ranking from an operationally appropriate threshold. None of the 48 fully compared methods meets all the proposed targets of mean AUC at least 0.85, worst AUC at least 0.75, PD at least 80% in every binary domain and PFA at most 5% in every binary domain.

![Pretrained transfer benchmark](../../figures/05_pretrained_benchmark.png)

*Figure 12.1. Held-domain pretrained and DSP benchmark. Historical frozen reference scores must be distinguished from matched source-trained models. Retrospective ordering is not a selection protocol.*

The pooled neural–DSP ensemble achieves AUCs 0.9795, 0.9686, 0.8217 and 0.9765 (mean 0.9366) on ITU, Svanstrom, SEU and UaVirBASE. Its held-domain AUCs fall to 0.6466, 0.3055, 0.6467 and 0.7833 (mean 0.5955). These are different training protocols for the same method family, not one fixed model applied under two conditions. The source-selected pooled detector achieves PD/PFA 65.88/0.67%, 69.67/2.20%, 40.18/5.36% and 54.69/0% respectively. Representative domains and separated recording groups permit much stronger ranking and low false alarm rates, but the sensitivities remain below the joint target. In-domain group separation is necessary but does not replace environmental exclusion.

### 12.6 Source selection, interference and decision mismatch

| Held domain | Selected architecture | PD (%) | PFA (%) |
|---|---|---:|---:|
| ITU | Neural–DSP ensemble | 68.25 | 60.00 |
| Svanstrom | AST with early DSP fusion | 33.00 | 39.66 |
| SEU | Neural ensemble | 90.18 | 83.04 |
| UaVirBASE | Neural–DSP ensemble | 40.23 | 3.43 |
| DDL | Neural–DSP ensemble | 49.50 | N/A |

Source: overnight `selection.csv`, `metrics.csv` for `SOURCE_SELECTED`. Mean held-domain AUC is 0.6094. The most useful-looking operating point here is UaVirBASE, with 206/512 detections and 7/204 false positives. On SEU the selected model detects 89.29% of quiet positives and 91.07% of urban positives, but flags 78.57% of ordinary background and 87.50% of replay negatives. Good source validation is insufficient to identify a model that transfers reliably into an unknown environment. In particular, choosing a model with a low source-domain empirical tail rate does not bound the unknown target tail distribution.

The alternative source selector based on macro AUC has mean held-domain AUC 0.6107, also not a solution. The experiment therefore gives a negative result about the particular source-based architecture selection strategies. It does not prove that no cross-domain selection criterion could work; a credible future investigation needs more independent source and target environments rather than repeated target-informed adjustment on these four binary domains.

### 12.7 Pretrained attribution and interpretable DSP reconstruction

Five waveform frequency interventions remove 80–300 Hz, 300–1,500 Hz, 1.5–4.5 kHz, 4.5–6.5 kHz and 6.5–8 kHz from the normalized waveform via FFT-bin masking and inverse transformation. The cached intervention subset is evaluated with fitted probes; it is not a separate acoustic measurement. The pooled mean AUC drops are:

| Band | AST | CLAP |
|---|---:|---:|
| 80–300 Hz | 0.0535 | 0.0254 |
| 300–1,500 Hz | 0.1412 | 0.1159 |
| 1.5–4.5 kHz | 0.1199 | 0.0679 |
| 4.5–6.5 kHz | 0.0714 | 0.0605 |
| 6.5–8 kHz | 0.0128 | 0.0405 |

Both models are more sensitive to the 300–1,500 Hz intervention than to the lowest nominated region of the scratch CNN. Bandwidth differences and out-of-distribution filtered inputs limit causal interpretation. The guided reconstruction procedure compares band-restricted feature selection to the conventional candidate bank using source calibration. AST-guided scalar selection yields mean AUC 0.6525 and CLAP-guided selection 0.6355, versus conventional 0.5855. Each guided approach improves over the conventional control on only one of the four binary domains. Fusion with harmonic evidence produces means 0.7412 (AST guidance), 0.7318 (CLAP guidance) and 0.7347 (conventional). The added value after fusion is small and inconsistent.

A useful engineering outcome is an interpretable catalogue of hypotheses across detector families: absolute high-frequency information for V1 on UaVirBASE, periodic structure for the harmonic reference, low-frequency energy for the scratch CNN, and mid-frequency sensitivity for the pretrained representations. These are experimentally observed associations under specified interventions. They do not constitute a universal acoustic signature, nor do they identify the physical origin of each feature without controlled measurements.

### 12.8 Pretraining does not eliminate domain information

| Representation | Drone-domain probe BA (%) | Background-domain probe BA (%) |
|---|---:|---:|
| AST raw | 91.80 | 93.36 |
| AST normalized | 87.82 | 90.95 |
| CLAP raw | 91.34 | 94.10 |
| CLAP normalized | 89.22 | 91.84 |
| Chance reference | 20.00 | 25.00 |

![Pretrained domain identification](../../figures/06_domain_dependence.png)

*Figure 12.2. Within-class domain identification from frozen representations. High probe accuracy establishes the availability of domain information; it does not establish causal dependence of the final detector on every such dimension.*

Gain normalization reduces domain identification somewhat, but pretrained embeddings remain strongly informative about dataset origin. This is consistent with the measured transfer difficulties and shows that broad general-purpose training cannot be assumed to provide invariant acoustic representations. The probe results are not directly comparable in causal strength to a controlled intervention on a specific embedding dimension.

The matched hypotheses in `hypotheses.csv` provide additional context. Relative to the corresponding controls, mean held-domain AUC changes for AST/CLAP are approximately -0.029/+0.019 for full versus half source-group fitting; +0.006/-0.021 for normalization; -0.015/+0.036 for augmentation; and -0.040/-0.022 for late DSP fusion. Only CLAP's group-count experiment supports the proposed improvement descriptively in at least three domains; the other hypotheses are mixed or unsupported by that criterion. The augmentation stress diagnostic nevertheless reduces mean AUC degradation from 0.149 to 0.111 for AST and from 0.151 to 0.125 for CLAP. Robustness to simulated perturbations is not equivalent to robustness to a complete environmental change.

### 12.9 Engineering interpretation and transition to conclusions

The final campaign establishes that frozen general-purpose acoustic representations can recover some ranking failures of small CNNs and that hybrid models perform strongly when the target environment is represented by other training groups. It does not demonstrate a universally robust detector, a reliable source-only architecture selection rule, or a full fine-tuned model comparison. Large pretrained embeddings retain substantial recording information, and their measured computational cost is much higher than the local DSP algorithm. The most defensible conclusion is conditional: the physical features provide valuable low-cost interpretable baselines; pretrained models offer complementary evidence and transfer-learning hypotheses; neither replaces careful treatment of negative classes, recording provenance, domain exclusion and threshold calibration.

Part IV will consolidate the different protocols without combining incompatible performance estimates, analyze uncertainty and computational costs, document reproducibility and publication restrictions, and identify the independent evidence required before any operational claim can be justified.

---

## Evidence and implementation index for Part III

The references identify the original local repository paths and the aggregate review archives used to draft this section. The results folders are deliberately excluded from Git. The copied figures referenced in the report are the six already committed portfolio figures; additional detailed original plots remain in their experiment folders. The review ZIPs do not contain all underlying predictions, waveform data or model checkpoints. Exact source paths and original numeric precision should be retained in the private research archive.

| ID | Source | Contribution |
|---|---|---|
| E21 | `evaluate_task_aware_dsp.py`; `results/task_aware_dsp/ablation_counts.csv`; `results/fifth_uavirbase_frozen/metrics.csv` | Specialist scores, strict/soft veto and external frozen policies |
| E22 | `evaluate_adaptive_acoustic_dsp.py`; `results/adaptive_acoustic_dsp/metrics.csv`, `condition_rates.csv`, `provenance.json` | Label-assisted calibration, robust scaling, PCEN and stratum controls |
| E23 | `evaluate_autonomous_acoustic_receiver.py`; `results/autonomous_acoustic_receiver/metrics.csv`, `protocol_and_provenance.json` | Causal threshold policies, coverage, cold starts and stitched trials |
| E24 | `evaluate_joint_acoustic_estimation.py`; `results/joint_acoustic_estimation/synthetic_metrics.csv`, `real_metrics.csv`, `protocol.json` | Harmonic source-power decomposition and temporal-state controls |
| E25 | `evaluate_final_acoustic_dsp_study.py`; final DSP `review_bundle.zip`: `representation_metrics.csv`, `subset_audit.csv`, `paired_group_bootstrap.csv`, `calibrated_metrics.csv`, `desktop_benchmark.csv` | Matched subset audit, residual feature tests, calibration transfer, timings |
| E26 | `evaluate_cnn_feature_discovery.py`; CNN discovery `review_bundle(1).zip`: `summary_metrics.csv`, `feature_selection.csv`, `occlusion.csv`, `domain_probe.csv`, `paired_group_bootstrap.csv`, `splits.json`, `protocol.json` | Scratch representation discovery and matched scalar selection |
| E27 | `evaluate_domain_invariant_acoustic_features.py`; domain study `review_bundle(2).zip`: `seed_summary.csv`, `interventions.csv`, `bootstrap.csv`, `low_band_diagnostic.csv`, `domain_probe.csv`, `protocol.json` | Two-seed comparison, perturbation tests and conditional gradient reversal |
| E28 | `evaluate_ultimate_acoustic_transfer.py`; overnight `review_bundle(3).zip`: `metrics.csv`, `macro_transfer.csv`, `selection.csv`, `conditions.csv`, `hypotheses.csv`, `attribution.csv`, `domain_probe.csv` | Pretrained transfer, fusion, source selection, reconstructed features |
| E29 | Overnight `stage_status.json`, `ast_revision.json`, `clap_revision.json`, `campaign_protocol.json`, `splits.json`, `bundle_hashes.json`, `REPORT.md` | Completion status, checkpoint metadata, protocol and evidence integrity |

**End of Part III.** The detailed algorithm descriptions derive from the archived implementations, and the numerical comparisons derive from the supplied aggregate results. No target-driven reoptimization or additional experiments were performed. The early task-aware export is incomplete, so only its directly supported architecture and frozen external result are emphasized. Pretrained fine-tuning and sixth-dataset validation remain incomplete, and the report does not imply independent reproduction of model training. The next chapter will consolidate the major benchmark protocols and implementation trade-offs.
