from pathlib import Path
import pandas as pd
from huggingface_hub import snapshot_download

root = Path("data/itu")

repo_id = "imm61/itu-aris-lab-acoustic-drone-dataset"
revision = "c17df31a416412b245f371f127716de3db679c0f"

df = pd.read_csv("data/manifest.csv")

train = df[df["partition"] == "train"]

# Exclude previously investigated groups
old_groups = [
    "drone_interval_22",
    "drone_interval_30",
    "drone_interval_32",
    "background_block_03",
    "background_block_08",
    "background_block_10",
    "background_block_15"
]

available = train[~train["group"].isin(old_groups)]

selected = []

for label in ["drone", "background"]:

    subset = available[available["label"] == label]

    subset = subset.sample(frac=1, random_state=42).copy()

    subset["rank"] = subset.groupby("group").cumcount()

    subset = subset.sort_values("rank", kind="stable")

    selected.append(subset.head(100))

selected = pd.concat(selected)

assert len(selected) == 200
assert selected["filename"].is_unique

selected.to_csv("data/training_subset.csv", index=False)

print("Class distribution:")
print(selected["label"].value_counts())

print("\nGroup distribution:")
print(selected.groupby(["label", "group"]).size())

snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",
    revision=revision,
    local_dir=root,
    allow_patterns=selected["filename"].tolist(),
    max_workers=8
)

print("Download completed.")