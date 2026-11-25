from huggingface_hub import snapshot_download
from pathlib import Path
from collections import Counter
import json

repo_id = "imm61/itu-aris-lab-acoustic-drone-dataset"

root = Path(snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",
    local_dir="data/itu",
    allow_patterns=[
        "metadata.json",
        "groups.json",
        "splits/split_interval_disjoint.json"
    ]
))

print("Dataset location:", root.resolve())

metadata = json.loads(
    (root / "metadata.json").read_text()
)

split = json.loads(
    (root / "splits/split_interval_disjoint.json").read_text()
)

print("\nMetadata:")
print(metadata)

print("\nSplit keys:")
print(split.keys())

assignment = split["assignment"]

partition_counts = Counter(assignment.values())
total_clips = len(assignment)

print("\nClip counts by partition:")
for partition, label in (
    ("Training", "train"),
    ("Validation", "val"),
    ("Testing", "test"),
):
    clip_count = partition_counts[label]
    percentage = clip_count / total_clips * 100
    print(f"{partition} clips: {clip_count} ({percentage:.2f}%)")

print("Total clips:", total_clips)