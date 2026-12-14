# Acoustic Drone Detection Under Domain Shift

*An experimental investigation of physics-based DSP, adaptive estimation, CNN-guided feature discovery and pretrained acoustic models*

**Technical report — Part IV: Consolidated evidence, engineering verification and conclusions**  
Mohamad Abou Nasa — research portfolio, December 2026  
Status: evidence-led technical draft; continuation of Parts I–III.  
Research implementation snapshot: `600ce68`; documentation branch: `portfolio-release`.

## Contents

- 13. Consolidated benchmark, uncertainty and computational trade-offs
- 14. Software verification, reproducibility and research provenance
- 15. Conclusions and directions for independent validation
- Evidence and implementation index

This final part brings together the findings from the previous twelve chapters. It distinguishes historical frozen evaluations, group-held-out fitting, calibration with known local negatives, causal sequence experiments and leave-domain-out studies. These are complementary tests of different engineering questions, not interchangeable estimates of one deployment metric. No additional fitting, detector optimization or audio processing was performed in preparing the conclusions.

---

## 13. Consolidated benchmark, uncertainty and computational trade-offs

### 13.1 Scope and structure of the final evidence

The archived evaluation benchmark contains 2,854 one-second windows, of which 1,798 are positive and 1,056 are negative. The 353 grouping identifiers have dataset-specific meanings. Four datasets have both classes; DDL contributes only positive examples. The evaluation archive does not include the entire ITU development corpus or all consecutive recordings examined in the receiver studies.

| Dataset | Drone windows | Negative windows | Groups | Total windows |
|---|---:|---:|---:|---:|
| ITU | 674 | 150 | 13 | 824 |
| Svanstrom | 300 | 590 | 89 | 890 |
| DDL | 200 | 0 | 36 | 200 |
| SEU | 112 | 112 | 83 | 224 |
| UaVirBASE | 512 | 204 | 132 | 716 |
| Total | 1,798 | 1,056 | 353 | 2,854 |

The consolidated workbench contains 1,981 protocol-labelled rows from eleven core aggregate tables, with eighty selected headline rows. This count refers to stored aggregate records, not independent recordings, unique detectors, trials or statistical replications. The later campaigns reuse observations from earlier experiments. Consequently, the same observations must not be counted repeatedly to create an artificially large test corpus.

The report distinguishes five principal experimental questions:

| Protocol | Question answered | Important restriction |
|---|---|---|
| Historical frozen | Does an existing detector transfer without adjustment? | Its development lineage includes ITU; not a symmetric leave-domain-out learning experiment |
| Pooled recording-group held-out | Does learning transfer to new groups from represented datasets? | Other groups from the target environment are available during development |
| Leave-domain-out | Does a learned rule transfer when a whole dataset is excluded from fitting and calibration? | The project itself has previously examined all five datasets |
| Local negative calibration | Can known background examples restore a useful operating point? | Requires target-domain negative labels; not autonomous transfer |
| Causal sequence evaluation | What happens when adaptation receives only past and current observations? | Constructed sequences and selected consecutive recordings have limited field representativeness |

A sixth distinction concerns descriptive or retrospective diagnostics. An AUC derived from a scalar feature can identify discrimination potential, and a threshold swept over a labelled evaluation set can identify an attainable empirical point on that set. Neither demonstrates a deployable threshold. Descriptive analyses are useful for explaining failure but are not substituted for frozen decisions.

### 13.2 Historical DSP operating points

The following numbers are reproduced from the final archived representation table, using the original frozen decisions. All negative conditions are included in each domain's negative denominator. DDL has no negative denominator and therefore no PFA or binary AUC.

| Dataset | V1 PD (%) | V1 PFA (%) | V1 AUC | Harmonic PD (%) | Harmonic PFA (%) | Harmonic AUC |
|---|---:|---:|---:|---:|---:|---:|
| ITU | 89.76 | 0.67 | 0.9926 | 81.16 | 0.67 | 0.9795 |
| Svanstrom | 95.33 | 91.53 | 0.7390 | 52.00 | 4.07 | 0.8482 |
| DDL | 59.50 | — | — | 68.50 | — | — |
| SEU | 36.61 | 37.50 | 0.5572 | 17.86 | 7.14 | 0.5524 |
| UaVirBASE | 100.00 | 89.71 | 0.9766 | 22.66 | 0.00 | 0.8478 |

![Archived DSP discrimination benchmark](../../figures/01_dsp_benchmark.png)

*Figure 13.1. Archived discrimination of the historical representations and structured-source quantities. AUC is a ranking statistic and should be interpreted alongside the operating-point table.*

Two results illustrate why the study does not nominate a universal winner. On UaVirBASE, V1 detects all 512 positive windows but misclassifies 183 of 204 negative windows. On the same archive, the harmonic detector reports zero false positives but detects only 116 positives. The high AUC of V1 indicates a substantial ranking advantage over chance, yet its frozen threshold is unsuitable. The harmonic operating point is more conservative, but its missed-detection rate is substantial. On Svanstrom, the harmonic representation offers stronger ranking as well as markedly lower PFA than V1. On SEU, neither representation provides satisfactory discrimination and sensitivity.

The conservative harmonic behavior is therefore valuable as a historical comparator, not evidence that the underlying feature is invariant to interference. A zero observed false-positive count is not a guarantee of zero true false-alarm probability. UaVirBASE in particular has only four negative recording groups.

### 13.3 Local calibration and the limits of causal adaptation

The other-group negative calibration of Chapter 8 provides a separate measurement of operating-point recovery. The table shows the original V1 decisions and the same representation with calibration from known negatives in other groups of the target dataset.

| Dataset | Frozen PD / PFA (%) | Locally calibrated PD / PFA (%) |
|---|---:|---:|
| ITU | 89.76 / 0.67 | 97.92 / 6.67 |
| Svanstrom | 95.33 / 91.53 | 47.67 / 4.24 |
| SEU | 36.61 / 37.50 | 0.89 / 1.79 |
| UaVirBASE | 100.00 / 89.71 | 84.96 / 5.39 |

Local calibration can be effective when the score still ranks positives and negatives usefully. In UaVirBASE it reduces the false-positive count from 183 to 11, while retaining 435 positive detections. In SEU the same idea yields only one detected positive out of 112. The difference demonstrates that changing a threshold cannot manufacture discrimination which the representation does not possess. The observed false-alarm probabilities do not necessarily equal the nominal calibration tail probability because held-out groups have different distributions and finite sample support.

The causal receiver study removes the negative-label assumption. Rolling adaptation can absorb a persistent positive source into its background estimate, while update gating can be affected by an incorrect initial decision or a change in noise. On the stitched UaVirBASE episodes, a timeout-gated V1 policy yields 615 detections out of 640 active windows and 28 false positives out of 720 negative windows after warm-up exclusion. On the separate background-switch control, the same policy yields 42 false positives among 200 evaluated windows. The natural cold-start tests give still different results. A favorable artificial episode is not a replacement for continuous independent measurements.

The joint spectral-estimation experiment similarly shows the difference between mathematical verification and detector validation. A synthetic additive-power control allows an explicit decomposition error to be measured against known components. The same quantities in a real recording lack an independently observed source-only and background-only reference. A nonnegative estimated source and residual whose sum equals the measured power spectrum demonstrate accounting consistency by construction; they do not prove physical source separation. The selected UaVirBASE consecutive subset also differs from the rest of the archive. Chapter 9's matched-subset audit is therefore essential to interpreting the apparently excellent consecutive-recording discrimination.

### 13.4 Pooled learning versus exclusion of the target domain

A particularly instructive comparison uses the same named ensemble family in the final transfer-learning campaign. Each pooled rotation excludes its evaluation recording groups, whereas the leave-domain-out experiment excludes all target-dataset groups from fitting and calibration. The fitted models necessarily differ between protocols.

| Domain | Neural–DSP ensemble pooled AUC | Neural–DSP ensemble held-domain AUC | Difference (held minus pooled) |
|---|---:|---:|---:|
| ITU | 0.9795 | 0.6466 | −0.3329 |
| Svanstrom | 0.9686 | 0.3055 | −0.6631 |
| SEU | 0.8217 | 0.6467 | −0.1750 |
| UaVirBASE | 0.9765 | 0.7833 | −0.1932 |
| Equal-domain mean | 0.9366 | 0.5955 | −0.3411 |

The pooled result demonstrates strong ranking on new groups from represented domains; it does not demonstrate transfer to an unrepresented acoustic collection. The difference is not a controlled estimate of microphone mismatch alone. Changing the training-domain set also changes its composition, available group diversity and the relationship between labels and environmental cues. Nevertheless, the observed magnitude of the gap makes pooled validation an inadequate sole basis for generalization claims.

The automatically selected source-calibrated architecture is another important comparator. Its pooled performance is favorable, but its held-domain mean AUC is 0.6094 and its maximum observed PFA is 83.04%. It selects different candidates when different target datasets are excluded. This is a valid test of a selection procedure, not a single globally fitted model. The poor transfer of that procedure indicates that success on available source validation groups is not sufficient evidence that the chosen representation will preserve its class-conditional ranking and calibration in an unseen domain.

### 13.5 Equal-domain means and worst-domain requirements

A window-weighted mean can be dominated by larger collections. The overnight campaign consequently reports an equal-domain macro summary over the four binary domains. Let the set of binary domains be $\mathcal D_b$ and let $A_d$ denote the relevant domain-level AUC estimate. The macro ranking statistic and its worst-domain counterpart are

$$
\bar A=\frac{1}{|\mathcal D_b|}\sum_{d\in\mathcal D_b} A_d,
\qquad A_{\min}=\min_{d\in\mathcal D_b} A_d.
$$

The corresponding decision requirements are summarized separately:

$$
P_{D,\min}=\min_{d\in\mathcal D_b}P_{D,d},
\qquad P_{FA,\max}=\max_{d\in\mathcal D_b}P_{FA,d}.
$$

These statistics emphasize different properties. Mean AUC describes average discrimination across the observed domains, worst AUC highlights a ranking failure, and the two decision statistics expose unacceptable operating points. DDL is reported separately for sensitivity because it cannot contribute a binary AUC or PFA. None of these summaries supplies a confidence bound on future environments outside the experiment.

The following selected rows come directly from the final overnight macro table. The historical frozen scores have a different development lineage from the source-fitted neural and DSP probes and are included as reference points, not as evidence of superiority in a controlled pretraining comparison.

| Architecture | Mean AUC | Worst AUC | Mean PD (%) | Worst PD (%) | Max PFA (%) |
|---|---:|---:|---:|---:|---:|
| Historical V1 frozen | 0.8163 | 0.5572 | 80.43 | 36.61 | 91.53 |
| Historical harmonic frozen | 0.8070 | 0.5524 | 43.42 | 17.86 | 7.14 |
| Historical high-frequency frozen | 0.7817 | 0.6112 | 64.23 | 20.18 | 100.00 |
| V1, source-only recalibration | 0.8163 | 0.5572 | 22.87 | 0.00 | 18.14 |
| Harmonic, source-only recalibration | 0.8070 | 0.5524 | 29.26 | 4.49 | 34.82 |
| CLAP normalized + historical harmonic | 0.7895 | 0.5918 | 37.79 | 4.49 | 60.71 |
| AST raw + PCA | 0.6892 | 0.5647 | 33.03 | 0.59 | 64.29 |
| CLAP normalized, augmented training | 0.6444 | 0.5699 | 37.46 | 12.89 | 57.14 |
| CLAP raw nonlinear adapter | 0.6349 | 0.5630 | 20.65 | 2.37 | 43.75 |
| Source-selected architecture | 0.6094 | 0.3780 | 57.92 | 33.00 | 83.04 |
| Matched DSP linear probe | 0.5634 | 0.3022 | 46.51 | 18.33 | 52.68 |

Source: overnight `macro_transfer.csv`. The table retains the original AUC definitions and decision rules. Source-only recalibration here must not be confused with the local target-negative calibration of Section 13.3. Changing only a fixed score's threshold leaves its ranking and AUC unchanged.

The overnight campaign predeclared a joint research target:

$$
\bar A\geq 0.85,\quad A_{\min}\geq 0.75,\quad
P_{D,\min}\geq 0.80,\quad P_{FA,\max}\leq 0.05.
$$

All 48 complete four-domain macro rows have `joint_target_pass=False`. The best mean AUC in that table is 0.8163, from the historical V1 ranking (frozen and recalibrated decisions share that ranking). This result applies to that specific comparison set; it is not a claim about every retrospective feature, possible detector or acoustic dataset. Even the research PFA target is a one-second-window metric rather than an operational specification for continuous alarms.

### 13.6 Paired recording-group uncertainty

Many windows are drawn from related recordings and therefore share acoustic and channel properties. Resampling windows independently would generally underrepresent between-recording variability. The later campaigns use a paired group bootstrap: a group contributes its entire collection of relevant observations, and candidate and reference predictions are evaluated on the same resampled groups.

For bootstrap replicate $b$, let $A^{(b)}_c$ and $A^{(b)}_r$ denote the AUCs for candidate and reference. The paired change is

$$
\Delta^{(b)}=A^{(b)}_c-A^{(b)}_r.
$$

The percentile endpoints summarize the empirical distribution of these paired differences. A replicate containing only one class cannot define a binary AUC; the valid replicate count is retained rather than fabricating a value. The exact resampling settings differ across campaigns and are documented in their protocols. The final DSP study requests 400 replicates; the later pretrained study requests 250 per comparison.

| Experiment and contrast | Domain | ΔAUC | Reported interval | Valid replicates |
|---|---|---:|---:|---:|
| Residual minus raw high-relative energy | ITU | +0.0373 | [+0.0178, +0.0725] | 387 |
| Residual minus raw high-relative energy | Svanstrom | +0.0168 | [+0.0030, +0.0327] | 400 |
| Residual minus raw high-relative energy | SEU | −0.0032 | [−0.0065, −0.0003] | 400 |
| Residual minus raw high-relative energy | UaVirBASE | +0.0005 | [0.0000, +0.0012] | 392 |
| AST-guided scalar minus conventional scalar | ITU | +0.2680 | [+0.0958, +0.4281] | 240 |
| AST-guided fusion minus conventional fusion | ITU | +0.0263 | [−0.0280, +0.0669] | 241 |
| Source-selected model minus frozen harmonic | ITU | −0.3329 | [−0.5814, −0.1237] | 241 |

The residual result exemplifies a small, domain-dependent descriptive improvement. In the pretrained-guidance example, a considerable scalar selection improvement becomes a much smaller and uncertain improvement after harmonic fusion. The paired intervals support a comparison conditional on the fitted models and the recorded groups; they do not capture all variation from a new training set, a different random initialization, a new collection site, or model selection across repeated development experiments.

The two-seed scratch CNN study provides an additional sensitivity check, not a full characterization of training uncertainty. The overnight fine-tuning comparison is incomplete. Multiple features, architectures and hypotheses were investigated, so nominal percentile intervals are exploratory rather than confirmatory family-wise error control. No single favorable interval is treated as sufficient evidence of a universal mechanism.

### 13.7 Computational cost and acquisition latency

The local structured-source DSP timing was measured on the research desktop across forty trials. The raw AST and CLAP measurements are batch-average extraction timings on CPU with batches of four. They include resampling and preprocessing. Both are measured on one-second acoustic windows, but they are not equivalent complete detector pipelines.

| Processing operation | Median per window (ms) | 95th percentile (ms) | Scope |
|---|---:|---:|---|
| Local Welch PSD | 1.669 | 1.760 | PSD calculation |
| Local structured components | 0.335 | 0.357 | Component calculation |
| Combined local DSP | 2.003 | 2.106 | PSD and components |
| CLAP raw embedding extraction | 84.119 | 93.997 | Batch-average preprocessing and inference |
| AST raw embedding extraction | 938.237 | 1,029.780 | Batch-average preprocessing and inference |

The median compute-only ratios relative to the combined local DSP are approximately 42 for CLAP and 468 for AST. The corresponding real-time factors for an input duration $T_w=1$ second are

$$
\rho=\frac{T_{\mathrm{compute}}}{T_w},
$$

or approximately 0.0020, 0.0841 and 0.9382 for local DSP, CLAP and AST respectively. A ratio below one is consistent with processing throughput faster than the input duration under the measured conditions. It is not proof of bounded end-to-end latency: acquisition, buffering, scheduling, overlap, model loading, other tasks and alarm logic are excluded or measured differently. The AST batch-average p95 exceeds one second, and individual single-window latency is not established by that batch-average statistic.

For a general Welch implementation with $K$ transforms of length $N$, the FFT contribution scales as $O(KN\log N)$ under the usual FFT assumptions. A bounded candidate-frequency search adds work determined by the number of tested candidates and harmonics. Neural cost depends on the network architecture, token or feature-map dimensions and execution backend. Self-attention includes a term quadratic in token count for standard dense attention; actual runtime additionally depends on memory traffic, batching and optimized kernels. These are explanatory scaling relationships, not measured operation counts for every script.

The one-second observation interval already introduces acquisition latency. Neither a two-millisecond numerical computation nor a sub-one-second average embedding time establishes the latency of a field alarm. No embedded execution, power consumption or memory-footprint qualification was performed. The timing results justify including computational cost in architecture comparisons without implying that one architecture is already suitable for a particular embedded platform.

### 13.8 Engineering synthesis

The consolidated evidence supports three independent conclusions. First, physical periodicity and spectral-energy features can provide competitive and computationally inexpensive discrimination, but neither energy nor harmonic evidence is universally source-specific. Second, learned representations improve some transfer failures, yet they retain substantial recording-domain information and their thresholds remain unreliable in unfamiliar environments. Third, the evaluation protocol is itself a determinant of the apparent outcome: represented-domain group holdout, labelled local calibration, selected chronological subsets and fully excluded domains answer different questions.

For the portfolio, the appropriate deliverables are historical physical references, a documented adaptive-estimation investigation, pretrained representation comparisons and a hybrid research benchmark. They are not certified field detectors. Their value lies in the experimentally supported trade-offs and clearly documented limitations.

---

## 14. Software verification, reproducibility and research provenance

### 14.1 Research implementation and version control

The repository accumulated experimental scripts rather than starting as a product-oriented library. At the final static audit it contained 122 Python files, two dedicated test files and 84 result directories. The latter include intermediate studies, snapshots and incomplete runs and must not be described as 84 independent completed experiments. The audit inventoried 665 evidence files and reported zero Python syntax failures. Its selected export was bounded at 48 MiB, which excluded some historical evidence; the separate overnight review archive restores the principal final tables.

The original implementation has since been preserved as local commit `600ce68` on `master`. The `portfolio-release` branch contains subsequent documentation and benchmark changes. The consolidated benchmark was committed at `acb7d4a`, the initial illustrated README at `0ec0512`, the final installed-package inventory at `88d708b`, and the reproducibility guide at `2a0003f`. Parts I–III are preserved at `54bd859`, `7943b2e` and `64c1b10` respectively. This report continues that branch. No remote publication or permission approval follows from the existence of these local commits.

Keeping historical scripts in their original locations avoids silently breaking relative imports or artifact dependencies. A future extraction into reusable modules is a software-engineering task requiring regression evidence. A directory move by itself is not a refactor, and a refactor must not alter the frozen experiment semantics. No such broad migration is claimed in this release draft.

### 14.2 Reference software environment

The recorded final local environment is Windows with Python 3.14.0. Selected package versions are listed below; the complete installed-package inventory is retained in `requirements-final.txt`.

| Component | Recorded version |
|---|---|
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| PyTorch CPU | 2.15.0+cpu |
| Transformers | 5.27.1 |
| Librosa | 1.0.1 |
| Matplotlib | 3.11.2 |
| pytest | 9.2.0 |

The recorded `pip check` command reports no broken requirements in this environment. The requirements snapshot documents what was installed at the end of research; it does not establish that every historical campaign used identical versions, or that a fresh installation on another operating system will resolve the same dependencies. In particular, CPU-specific PyTorch distributions can require a separate package index. The earlier requirements files are historical records and should be retained separately.

### 14.3 Verification layers and evidence status

A reproducible engineering investigation requires more than executable source code. It requires verified inputs, explicit configurations, controlled numerical checks, traceable outputs and an accurate statement of what has been independently repeated.

| Verification layer | Evidence available | Scope limitation |
|---|---|---|
| Static syntax audit | 122 Python files parsed without reported syntax failures | Not proof of correct execution |
| Local package consistency | `pip check`: no broken requirements | Not a clean-install test |
| Dedicated unit tests | 7/7 passed in the final local environment | Covers basic signal and amplitude functions |
| Campaign-specific synthetic checks | Recorded tests for DSP, adaptation, CNN and transfer runners | Coverage differs across scripts; mock embeddings do not validate actual pretrained inference |
| Group separation | Recorded pooled and held-domain splits inspected | Depends on correctness of original group identifiers and dataset provenance |
| Frozen score parity | Recorded comparisons against archived scores and decisions | Does not establish correctness of all upstream dataset labels |
| Evidence integrity | 647/647 audit member hashes and 69/69 overnight member hashes verified | Verifies supplied bytes, not independent validity of their contents |
| Real-data execution | Recorded local research results and review bundles | Not independently reproduced from a clean checkout |

The seven dedicated tests cover duration, sinusoidal RMS, silence, constant signals, unit and half amplitude, and time-axis consistency. They are appropriate numerical building blocks but do not cover every algorithm, model or data path described in this report. Individual campaign checks provide additional evidence: for example, synthetic gain and source-power controls, frozen-score parity and group-split verification. These checks are complementary, not substitutes for a systematic regression suite.

For the current portfolio, the existing test commands are:

```powershell
python --version
python -m pip check
python -m pytest tests/ -v
```

The optional synthetic entry points and limitations are documented in `docs/portfolio/REPRODUCIBILITY.md`. They are not required to read the report or examine the aggregate benchmark. No full rerun is necessary to prepare the current documentation release.

### 14.4 Evidence chain and result integrity

Each selected aggregate result can be traced through the workbench registry to an original archive member. The registry records source archive, member path, SHA256 digest, table size and protocol notes. The consolidated `source_row` field identifies the CSV record index including its header; it need not equal a physical line number if a quoted field contains newlines.

A traceable result consists of at least four distinct objects: the recorded implementation and configuration, the identified input data and partition, the original output table, and the report's derived or rounded number. A SHA256 comparison can verify that the collected table matches the recorded table digest. It does not authenticate the original collection process, validate the scientific assumptions or prove that rerunning the code would produce the same result.

The working evidence chain remains partly private. `benchmarks/benchmark_long.csv`, `benchmarks/headline_metrics.csv` and `benchmarks/dataset_inventory.csv` are committed on the release branch. The copied original aggregate tables and detailed evidence registry remain under the local `acoustic_portfolio_workbench/`. A publication-ready evidence chain must review those source tables, preserve required attribution, avoid unnecessary recording identifiers and provide stable links from the public benchmark to its supporting evidence. The 1,981 rows should not be published as a leaderboard detached from the protocol qualifiers.

### 14.5 Pretrained-model provenance and incomplete stages

The overnight archive records the following repository revisions and model-file SHA256 digests. These are reproduced from the supplied metadata, not newly computed from downloaded checkpoint bytes during report preparation.

| Model | Recorded repository | Recorded revision |
|---|---|---|
| AST | `MIT/ast-finetuned-audioset-10-10-0.4593` | `f826b80d28226b62986cc218e5cec390b1096902` |
| CLAP | `laion/clap-htsat-unfused` | `79b58ed25fc00386262a2bea4b19fd21dc4310a0` |

Recorded AST `model.safetensors` SHA256:

`ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d`

Recorded CLAP `model.safetensors` SHA256:

`abba8294f0c63d00eb3f8d998dacd16177cc5860cad3a11618e7f361a75587fe`

The final run contains 27 completed stages, four timed-out stages, one initially failed dependency check and one unexecuted external-validation stage. The dependency installation and recheck subsequently succeeded. Summing the logged stage durations gives approximately 19,476 seconds (5 hours 25 minutes), excluding any unrecorded orchestration overhead. Four held-domain AST fine-tuning stages exceeded their 1,500-second individual limits. Only the DDL fine-tuning stage completed. Because DDL is positive-only, that stage cannot establish the binary discrimination or false-alarm consequences of fine-tuning.

The final comparison comprises 482 aggregate method–domain records, with 48 complete macro comparison rows. The analysis is therefore a substantial frozen-embedding study with limited partial fine-tuning evidence. It does not compare complete fine-tuned models across all binary domains. No sixth independent dataset was supplied. The status of these stages must remain visible in the report and the public-facing project description.

### 14.6 Data, licensing and release gates

The raw recordings, derived waveform arrays, trained checkpoints, embedding caches and large experimental outputs are intentionally excluded from the local Git snapshot. They are needed for some real-data reproduction paths and should be preserved separately from Git. Later scripts depend on earlier manifests, score tables, waveform hashes and cached features; the aggregate benchmark is not sufficient to regenerate them.

Access to a public dataset or a downloadable checkpoint does not itself establish permission to redistribute every underlying file or derivative. The project still requires a source-by-source review of dataset terms, model licenses, attribution, code dependencies and any restrictions relevant to public release. The evidence tables may also contain source or grouping identifiers. The static audit's absence of publication-risk flags among the then-tracked files is not a legal review or comprehensive credential scan. No license grant is inferred from that audit.

The remaining release conditions are:

- Review dataset, model and code redistribution terms and required attribution.
- Provide a public evidence chain with reviewed aggregate tables and traceable provenance.
- Document acquisition and restoration prerequisites for the derived artifacts.
- Test clean-checkout installation and synthetic verification separately from the established environment.
- Review source, history, documentation and figures for personal identifiers, credentials and unintended data redistribution.
- Label the public release as an exploratory research portfolio, with incomplete stages and generalization limitations disclosed.

The software is version-controlled locally and the central numerical evidence is consolidated. Full clean-room reproduction and publication approval remain outstanding. This distinction is essential for a credible research portfolio.

---

## 15. Conclusions and directions for independent validation

### 15.1 Answers to the original research questions

The initial objective was to compare conventional DSP and machine learning for acoustic drone classification. As the project progressed, a much more consequential question emerged: how much of the observed discrimination was due to transferable acoustic evidence rather than the recording domain, and how reliably could that evidence be converted into a decision? The study examined this question through fixed representations, supervised classifiers, adaptive receiver experiments, structured spectral estimation, neural feature attribution, domain-robust training and pretrained representations.

| Research question | Conclusion supported by the experiments |
|---|---|
| Can physical spectral and periodic features discriminate the classes? | Yes, strongly in some collections and weakly in others. No single investigated feature is demonstrated to be universal. |
| Does strong AUC imply a useful transferred threshold? | No. UaVirBASE V1 is a clear counterexample. |
| Can local calibration recover an operating point? | Sometimes, when discrimination remains strong and labelled local negatives are available. It cannot resolve intrinsically overlapping scores. |
| Is causal background adaptation sufficient? | Not in the general case. Persistent sources, initial contamination and background changes cause ambiguous observations and decision-dependent errors. |
| Can a harmonic power model separate observed components? | It provides a structured, interpretable power decomposition and useful synthetic diagnostics; exact real-source waveform separation is not established. |
| Can CNN attribution suggest useful classical features? | Yes, for particular comparisons. Guidance does not consistently outperform conventional selection or harmonic fusion. |
| Does domain-robust training eliminate recording-domain information? | No. Perturbation robustness and some held-domain discrimination improve, but domain probes remain strong. |
| Does large-scale pretraining resolve cross-domain detection? | No. It recovers certain ranking failures and performs well in represented environments, but threshold and worst-domain requirements remain unmet. |
| Does hybrid learning consistently outperform historical physical references? | No. Some hybrid comparisons are promising, especially pooled evaluations, but no universal advantage is demonstrated. |

These answers depend on the specified models, recordings, transformations, sampling protocols and comparison procedures. They are not universal statements about all acoustic classifiers or all possible datasets.

### 15.2 Central scientific finding: domain dependence has two components

A classifier or feature extractor produces a scalar score $s=f_\theta(x)$ from an observed waveform or representation $x$. In domain $d$, the score distributions conditional on class can be written as $p_d(s\mid H_0)$ and $p_d(s\mid H_1)$. For the convention that larger scores indicate positive evidence,

$$
P_{FA,d}(\gamma)=\Pr_d(s>\gamma\mid H_0),\qquad
P_{D,d}(\gamma)=\Pr_d(s>\gamma\mid H_1).
$$

A domain change may alter these distributions in a way that preserves much of their ranking while shifting the useful threshold. It may also change their overlap, distort the ranking or reverse score direction. The first is a calibration-transfer problem; the second is a representation-transfer problem. In real observations they can occur simultaneously.

The V1 UaVirBASE result illustrates the first mechanism: excellent score ranking coexists with an unsuitable frozen decision. The low scratch-CNN ITU held-domain AUC illustrates a more severe representation failure. Pretrained AST recovers much of that ITU ranking failure, but the improvement does not produce a satisfactory joint operating point across all four binary domains. Treating the two mechanisms separately is one of the most important design principles derived from the project.

Domain probes add a complementary observation. The ability to infer dataset identity from an embedding even within one acoustic class establishes that source-independent domain information remains accessible. It does not by itself prove which dimensions the detector uses causally. Likewise, an input frequency intervention measures sensitivity to the perturbation chosen by the researcher, not an isolated measurement of a physical source mechanism. The strongest conclusions arise when multiple forms of evidence agree, while keeping their individual limitations explicit.

### 15.3 Why the negative findings are valuable

The unsuccessful hypotheses provide engineering evidence rather than simply a list of rejected algorithms. Increasing model complexity did not reliably improve unknown-domain performance. A feature that was highly discriminative in one collection could be weak or reversed in another. A sophisticated adversarial objective did not remove the need for domain identification analysis. Additional history in a structured spectral estimator did not consistently improve the representation. A favorable chronological subset was not representative of the full archive. A source-selected ensemble did not automatically transfer its validation advantage to an excluded domain.

These outcomes constrain what can reasonably be claimed and prevent repeated optimization of the same benchmark from being mistaken for independent progress. They also clarify the distinction between an engineering research contribution and a deployment claim. This project has demonstrated and investigated mechanisms under documented experimental conditions. It has not qualified a reliable operational sensing product.

The historical V1, harmonic reference, adaptive and structured-source studies, scratch CNNs, pretrained AST/CLAP probes and selected fusion experiments should remain available as research evidence. Retaining them permits readers to inspect the development trajectory, rather than seeing only the configuration with the most favorable result on a particular dataset.

### 15.4 Limitations and future independent research

All five datasets became development-exposed during the research process. Whole-domain exclusion prevents direct fitting on the designated target in a particular experiment, but it does not undo earlier human knowledge of that target. The study also cannot establish that the general-purpose pretrained networks never encountered related audio during their original training. The next scientific milestone should therefore be a genuinely independent validation protocol with verified recording provenance and a frozen analysis plan, not further retrospective optimization on the same archives.

Other open questions concern controlled characterization of recording hardware and environment, repeated measurements of source/background variability, continuous observation rather than isolated clips, and evaluation at the level of recording sessions and defined alarm events. These would require new evidence and explicit acceptance criteria; the current archive cannot substitute for them. The optional pretrained fine-tuning comparison remains incomplete, and any future conclusion about it requires a complete matched evaluation rather than extrapolation from DDL.

Research should also examine reproducibility across environments and training seeds, and measure complete implementation cost rather than isolated kernels. These are prospective validation questions, not claims that a particular extension will solve the observed generalization failures. No additional model tuning is proposed for this release. New data, independent evaluation and methodological verification would be required to support stronger conclusions.

### 15.5 Final engineering contribution

The deliverable is an evidence-led study of acoustic detection under domain shift. Its central contributions are the comparative benchmark, the interpretation of representation and calibration failure, the investigation of adaptive and structured-source estimation, the translation of learned feature sensitivities into testable physical hypotheses, and the comparison of modern pretrained representations with inexpensive classical references. The implementation and evidence also demonstrate practical research engineering: data auditing, group-separated evaluation, fixed historical references, controlled numerical interventions, statistical uncertainty, failure logging and computational measurement.

The final assessment is deliberately bounded. Strong within-domain discrimination is demonstrated. Cross-domain improvement is demonstrated for certain representations and comparisons. A universal autonomous detector satisfying the joint research targets is not demonstrated. Neither independent field validation nor complete clean-room reproducibility is established. These limits are part of the deliverable rather than footnotes to be removed during publication.

The appropriate next activity is to finalize the report and its supporting evidence, complete the publication review, and present the study as a reproducible-in-intent engineering research portfolio with its verified and unverified elements clearly distinguished. The experimental phase of this version is closed.

---

## Evidence and implementation index for Part IV

| ID | Source | Contribution |
|---|---|---|
| E30 | `acoustic_portfolio_workbench/dataset_inventory.csv`, `benchmark_long.csv`, `headline_metrics.csv`, `evidence_registry.csv`, `START_HERE.md` | Consolidated counts, protocols, source mapping and workbench scope |
| E31 | Final DSP review bundle: `representation_metrics.csv`, `paired_group_bootstrap.csv`, `desktop_benchmark.csv` | Frozen reference comparison, paired uncertainty and 40-trial timing |
| E32 | `results/adaptive_acoustic_dsp/metrics.csv`; `results/autonomous_acoustic_receiver/metrics.csv`; Part III evidence index E22–E25 | Local negative calibration, causal adaptation, subset and estimation limits |
| E33 | Overnight review bundle: `metrics.csv`, `macro_transfer.csv`, `bootstrap.csv`, `REPORT.md` | Pooled versus held-domain comparisons, macro decision metrics and uncertainty |
| E34 | Overnight `ast_raw_timing.json`, `clap_raw_timing.json`, `ast_revision.json`, `clap_revision.json`, `stage_status.json`, `inventory_summary.json` | Timing, recorded checkpoint provenance and incomplete stages |
| E35 | `portfolio_audit_bundle.zip`: `AUDIT.md`, `audit.json`; workbench `START_HERE.md` | Static inventory, evidence collection limits and integrity |
| E36 | `requirements-final.txt`, `docs/portfolio/REPRODUCIBILITY.md`, recorded PowerShell test output and local Git commit log | Verified environment, unit tests and research snapshot status |

**End of Part IV and the fifteen-chapter technical report draft.** Numeric values are rounded for readability; the original CSV records retain their precision. The final report assembly should preserve all four parts, their evidence indices, figures, notation and protocol caveats, and undergo a consistency and publication-permission review. The evidence registry and several supporting tables remain in the private workbench. No new experiments were run for this part. The reported checkpoint digests are recorded metadata, not independently verified checkpoint binaries; the supplied aggregate evidence and local test output do not establish full independent reproducibility.
