# Dataset Documentation

## Primary dataset

- Name: ITU ARIS Lab Acoustic Drone Dataset
- Version: 1.0.0
- Repository: https://huggingface.co/datasets/imm61/itu-aris-lab-acoustic-drone-dataset
- DOI: 10.5281/zenodo.22682339
- License: CC BY 4.0
- Revision: c17df31a416412b245f371f127716de3db679c0f

## Audio properties

- Sampling rate: 22050 Hz
- Segment duration: 1 second
- Samples per segment: 22050
- Channels: 1 (mono)
- Encoding: 16-bit PCM
- Segment overlap reported in metadata: 50%

## Dataset distribution

| Partition | Drone | Background | Total |
|---|---:|---:|---:|
| Training | 3144 | 700 | 3844 |
| Validation | 673 | 150 | 823 |
| Testing | 674 | 150 | 824 |
| Total | 4491 | 1000 | 5491 |

## Verification results

- Total unique groups: 55
- Training groups: 30
- Validation groups: 12
- Testing groups: 13
- Cross-partition group intersections: 0
- Overlapping cross-partition drone intervals: 0
- Manifest dimensions: 5491 rows, 4 columns
- Duplicate manifest filenames: 0
- Downloaded training clips: 10
- Audio format verification: 10/10 passed
- SHA-256 verification: 10/10 passed

## Development protocol

- Use the published group-disjoint partitioning.
- Use training data for exploratory signal analysis.
- Use validation data for model and threshold selection.
- Keep test audio untouched until final evaluation.
- Use the same partitions for DSP and ML.
- Use fixed random seeds where appropriate.

## Known limitations

- All clips originate from one recording session.
- The dataset is class-imbalanced.
- Annotator Cohen's kappa is approximately 0.587.
- Background labels originate from unlabelled intervals.
- Background temporal separation has not been independently verified.
- Group separation does not establish independent-session generalization.
- The initial ten-clip subset is not statistically representative.

## Reproduction scripts

- inspect_dataset.py
- download_samples.py
- validate_audio.py
- verify_checksums.py