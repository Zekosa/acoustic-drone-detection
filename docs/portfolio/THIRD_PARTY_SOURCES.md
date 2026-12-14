# Third-party sources and publication boundaries

Review date: 14 December 2026. This is a preliminary attribution and release-control record, not a legal opinion or a blanket redistribution authorization. The project is an independent exploratory engineering study; it is not affiliated with the dataset creators or model publishers.

## Dataset sources

| Source | Exact record / download origin | Published license evidence and status |
|---|---|---|
| ITU ARIS Lab Acoustic Drone Dataset | [Hugging Face](https://huggingface.co/datasets/imm61/itu-aris-lab-acoustic-drone-dataset); [DOI](https://doi.org/10.5281/zenodo.22682339); revision `c17df31a416412b245f371f127716de3db679c0f` | Dataset card displays CC BY 4.0, consistent with the local dataset documentation. Attribute the original dataset and identify changes. |
| Fredrik Svanström, Drone-detection-dataset | [GitHub](https://github.com/DroneDetectionThesis/Drone-detection-dataset); [DOI](https://doi.org/10.5281/zenodo.5500576) | Upstream GitHub repository displays CC0-1.0; its README requests citation. The exact downloaded revision and its terms should be checked before redistributing any recording. |
| Saeid Safavi, Mohammad Amin Safavi, Ben Cook and Wenwu Wang, DDL | [DOI](https://doi.org/10.5281/zenodo.6459183), real data archive `MLSP_2022_Real_Data.zip` | Source record and authors verified; full license terms not confirmed in this review. |
| SEU acoustic benchmark (16-channel dataset) | [DOI](https://doi.org/10.5281/zenodo.23613504) | Source identifier matches the archived acquisition script. Full license terms and creator attribution remain to be confirmed from the record. |
| UaVirBASE v1.0 | [DOI](https://doi.org/10.5281/zenodo.15391924), `Microphone_array.zip` | Source identifier matches the archived acquisition script. Full license terms and creator attribution remain to be confirmed from the record. |

No third-party audio, downloaded archives, individual recording manifests, per-window features, embeddings or derived recording excerpts are proposed for redistribution in this initial release. The project's 2,854-window benchmark is a study subset, not the complete upstream corpora. Preprocessing, resampling, segmentation, selection and evaluation are project-specific changes. DDL's evaluated subset contains positive examples only.

## Pretrained models

| Model | Source and exact revision recorded by the final campaign | Published license label |
|---|---|---|
| AST (Audio Spectrogram Transformer; Gong et al., 2021) | [Model card](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593); [paper](https://arxiv.org/abs/2104.01778); `f826b80d28226b62986cc218e5cec390b1096902` | BSD-3-Clause on the model card; pinned revision terms still to be checked before weight redistribution. |
| CLAP (Contrastive Language-Audio Pretraining) | [Model card](https://huggingface.co/laion/clap-htsat-unfused); `79b58ed25fc00386262a2bea4b19fd21dc4310a0` | Apache-2.0 label on upstream main repository; the safetensors conversion revision and its terms require separate verification before redistribution. |

The checkpoint revisions above are transcribed from the final campaign's `ast_revision.json` and `clap_revision.json`. They are not independent validation of the checkpoint contents or pretraining data. Do not commit weights, fine-tuned checkpoints, neural embedding caches or third-party model files. Users should obtain dependencies and models from the original publishers under their applicable terms. No claim is made that the pretraining corpora were disjoint from all evaluation recordings.

## Suggested release scope

- Candidate public material: original project source and tests, project-generated aggregate benchmark tables, original aggregate plots and authored reports. Review source ownership, embedded examples, individual recording identifiers and applicable dataset terms first. Aggregate results are not automatically permission-cleared by this document.
- Private/local only: `data/`, `results/`, `.venv/`, `acoustic_portfolio_workbench/`, raw audio, per-window exports, checkpoints, caches, downloaded third-party archives, secrets and personal paths or metadata that should not be disclosed.
- Preserve attribution in documentation; do not imply that this project's license overrides the terms of third-party resources. Do not apply a software license until the owner confirms the rights to release the code and chooses the intended license.
- Verify the full Git history for secrets, proprietary material, large binaries and accidentally committed datasets; `.gitignore` does not remove previously committed content. A local branch is not a privacy boundary once its history is pushed.
- Before any public release, complete unresolved source license checks, review actual tracked files and report/figure contents, and decide on a clean publication snapshot if the historical research history contains material not intended for public distribution. A private GitHub repository, if used, is still an external upload and is not a substitute for these checks.

## Release limitations

Current tests verify the existing environment (7/7 basic numerical tests), not reproduction from a clean installation. The experiments are development-exposed and no evaluated architecture met all held-domain operating targets. The report, presentation and summary remain research drafts until the release review is complete. Keep these limitations visible in the public README.
