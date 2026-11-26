from huggingface_hub import snapshot_download
from pathlib import Path
from collections import Counter
import json
import csv
import pandas as pd

from huggingface_hub import HfApi

repo_id = "imm61/itu-aris-lab-acoustic-drone-dataset"

api = HfApi()

revision = "c17df31a416412b245f371f127716de3db679c0f"

print("Dataset revision:", revision)

repo_id = "imm61/itu-aris-lab-acoustic-drone-dataset"

root = Path(snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",
    revision=revision,
    local_dir="data/itu",
    allow_patterns=[
        "metadata.json",
        "groups.json",
        "splits/split_interval_disjoint.json",
        "LICENSE",
        "SHA256SUMS"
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

groups_path = root / "groups.json"

groups = json.loads(
    groups_path.read_text(encoding="utf-8")
)

print("\nGroups data type:", type(groups))
print("Number of top-level elements:", len(groups))

for key, value in groups.items():
    print("\nKey:", key)
    print("Type:", type(value))

    if isinstance(value, dict):
        print("Number of elements:", len(value))
        print("First two entries:")
        print(list(value.items())[:2])

    elif isinstance(value, list):
        print("Number of elements:", len(value))
        print("First two entries:", value[:2])

    else:
        print("Value:", value)

        segments = groups["segments"]

for segment in segments[:5]:

    filename = segment["file"]
    label = segment["label"]
    group_id = segment["group"]

    partition = assignment[filename]

    print(filename, label, group_id, partition)
    train_drone = 0
train_background = 0

val_drone = 0
val_background = 0

test_drone = 0
test_background = 0

for segment in segments:

    filename = segment["file"]
    label = segment["label"]
    partition = assignment[filename]

    if partition == "train":
        if label == "drone":
            train_drone += 1
        elif label == "background":
            train_background += 1

    elif partition == "val":
        if label == "drone":
            val_drone += 1
        elif label == "background":
            val_background += 1

    elif partition == "test":
        if label == "drone":
            test_drone += 1
        elif label == "background":
            test_background += 1

print("\nClass distribution:")
print("Training:", train_drone, train_background)
print("Validation:", val_drone, val_background)
print("Testing:", test_drone, test_background)

train_total = train_drone + train_background

train_drone_percentage = train_drone / train_total * 100
print("Training drone percentage:", train_drone_percentage)

groups_train = set()
groups_val = set()
groups_test = set()

for segment in segments:

    filename = segment["file"]
    group_id = segment["group"]
    partition = assignment[filename]

    if partition == "train":
        groups_train.add(group_id)

    elif partition == "val":
        groups_val.add(group_id)

    elif partition == "test":
        groups_test.add(group_id)

        print("\nGroup distribution:")

print("Training groups:", len(groups_train))
print("Validation groups:", len(groups_val))
print("Testing groups:", len(groups_test))

overlap_train_val = groups_train.intersection(groups_val)

overlap_train_test = groups_train.intersection(groups_test)

overlap_val_test = groups_val.intersection(groups_test)

print("\nGroup leakage verification:")

print("Train-Val overlap:", overlap_train_val)
print("Train-Test overlap:", overlap_train_test)
print("Val-Test overlap:", overlap_val_test)
print("\nSplit policy:", split["policy"])

group_partition = {}

for segment in segments:

    filename = segment["file"]
    group_id = segment["group"]
    partition = assignment[filename]

    group_partition[group_id] = partition

print("Total unique groups:", len(group_partition))

intervals = groups["intervals"]

overlap_count = 0

for i in range(len(intervals)):

    a = intervals[i]

    group_a = f"drone_interval_{a['group_id']:02d}"

    for j in range(i + 1, len(intervals)):

        b = intervals[j]

        group_b = f"drone_interval_{b['group_id']:02d}"

        if group_partition[group_a] != group_partition[group_b]:

            overlap = max(
                0,
                min(a["end_s"], b["end_s"])
                - max(a["start_s"], b["start_s"])
            )

            if overlap > 0:
                overlap_count += 1
                print("Overlap detected:", group_a, group_b, overlap)

print("Overlapping drone interval pairs:", overlap_count)

manifest_path = Path("data/manifest.csv")

with open(manifest_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "filename",
        "label",
        "group",
        "partition"
    ])

    for segment in segments:

        filename = segment["file"]
        label = segment["label"]
        group_id = segment["group"]
        partition = assignment[filename]

        writer.writerow([
            filename,
            label,
            group_id,
            partition
        ])

print("Manifest created:", manifest_path)

df = pd.read_csv(manifest_path)

print("\nManifest dimensions:")
print(df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nDuplicate filenames:")
print(df["filename"].duplicated().sum())