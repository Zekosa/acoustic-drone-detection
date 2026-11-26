import pandas as pd
from huggingface_hub import hf_hub_download
from pathlib import Path

repo_id = "imm61/itu-aris-lab-acoustic-drone-dataset"

revision = "c17df31a416412b245f371f127716de3db679c0f"

root = Path("data/itu")

df = pd.read_csv("data/manifest.csv")

train = df[df["partition"] == "train"]

drone = train[train["label"] == "drone"]

background = train[train["label"] == "background"]

drone_selected = drone.sample(n=5, random_state=42)

background_selected = background.sample(n=5, random_state=42)

selected = pd.concat([drone_selected, background_selected])

print(selected)

for filename in selected["filename"]:

    hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        filename=filename,
        local_dir=root
    )

    print("Downloaded:", filename)

print("Total selected recordings:", len(selected))