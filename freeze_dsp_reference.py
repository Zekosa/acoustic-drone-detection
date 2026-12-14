from pathlib import Path
import shutil
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "dsp_reference_v1"

folders = [
    "results/final_dsp_fusion",
    "results/final_dsp_failure_analysis",
]

inputs = [
    "data/training_features.csv",
    "results/dsp_failure_analysis/all_drone_cohorts.csv",
    "results/autocorrelation_optimization/autocorrelation_scores.npz",
    "results/harmonic_optimization/harmonic_scores.npz",
    "results/temporal_optimization/temporal_scores.npz",
]


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


# Verify inputs before creating the reference
for name in folders + inputs:
    if not (ROOT / name).exists():
        raise FileNotFoundError(name)

if OUT.exists():
    raise FileExistsError(
        "Reference already exists. Do not overwrite it."
    )

OUT.mkdir(parents=True)

# Preserve experimental results
for name in folders:
    source = ROOT / name
    destination = OUT / source.name
    shutil.copytree(source, destination)

# Preserve fingerprints of the original inputs
hashes = {
    name: sha256(ROOT / name)
    for name in inputs
}

# Preserve project Python source files
source_files = subprocess.check_output(
    [
        "git", "ls-files", "--cached", "--others",
        "--exclude-standard", "--", "*.py"
    ],
    cwd=ROOT,
    text=True
).splitlines()

for name in sorted(set(source_files)):
    source = ROOT / name

    if source.is_file():
        destination = OUT / "source" / name
        destination.parent.mkdir(
            parents=True, exist_ok=True
        )
        shutil.copy2(source, destination)

# Reference metrics
tp, fp, fn, tn = 2989, 30, 155, 670

reference = {
    "version": "DSP_V1",
    "evaluation": "group-held-out training development",
    "training_clips": 3844,
    "training_groups": 30,
    "TP": tp,
    "FP": fp,
    "FN": fn,
    "TN": tn,
    "PD": tp / (tp + fn),
    "PFA": fp / (fp + tn),
    "balanced_accuracy": (
        tp / (tp + fn) + tn / (tn + fp)
    ) / 2,
    "macro_PD": 0.9558,
    "worst_group_PD": 0.8074,
    "validation_used": False,
    "test_used": False,
    "input_sha256": hashes
}

with (OUT / "reference.json").open("w") as f:
    json.dump(reference, f, indent=4)

git_head = subprocess.check_output(
    ["git", "rev-parse", "HEAD"],
    cwd=ROOT,
    text=True
).strip()

(OUT / "git_head.txt").write_text(git_head)

print("\nDSP REFERENCE V1: SAVED")
print(f"PD: {reference['PD']:.4%}")
print(f"PFA: {reference['PFA']:.4%}")
print(f"BA: {reference['balanced_accuracy']:.4%}")
print(f"Input hashes: {len(hashes)}")
print(f"Source files listed: {len(set(source_files))}")
print(f"Saved to: {OUT}")