from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import periodogram

root = Path("data/itu")

df = pd.read_csv("data/training_subset.csv")

assert len(df) == 200
assert df["filename"].is_unique
assert (df["partition"] == "train").all()
assert df["label"].value_counts().to_dict() == {
    "drone": 100,
    "background": 100
}

# Load published checksums
checksums = {}

for line in (root / "SHA256SUMS").read_text(
    encoding="utf-8"
).splitlines():

    if line.strip():
        checksum, name = line.strip().split(maxsplit=1)
        name = name.lstrip("*").removeprefix("./")
        checksums[name] = checksum

results = []

for i, row in df.iterrows():

    filename = root / row["filename"]

    # Verify file integrity
    actual_hash = hashlib.sha256(
        filename.read_bytes()
    ).hexdigest()

    assert actual_hash == checksums[row["filename"]]

    # Read and validate audio
    x, Fs = sf.read(filename, dtype="float64")

    assert Fs == 22050
    assert x.shape == (22050,)
    assert sf.info(filename).subtype == "PCM_16"

    # Feature 1: RMS
    power = np.mean(x**2)
    rms = np.sqrt(power)

    rms_dbfs = 20 * np.log10(max(rms, 1e-6))

    # Calculate PSD
    f, psd = periodogram(
        x,
        fs=Fs,
        window="hann",
        detrend=False,
        scaling="density"
    )

    # Define target and reference bands
    target = (f >= 5500) & (f < 6500)

    reference = (
        ((f >= 4500) & (f < 5500)) |
        ((f >= 6500) & (f < 7500))
    )

    # Feature 2: Absolute target PSD
    P_target = np.mean(psd[target])

    target_db = 10 * np.log10(
        max(P_target, 1e-30)
    )

    # Feature 3: Relative PSD
    P_reference = np.mean(psd[reference])

    reference_db = 10 * np.log10(
        max(P_reference, 1e-30)
    )

    ratio_db = target_db - reference_db

    # Store results
    results.append({
        "filename": row["filename"],
        "label": row["label"],
        "group": row["group"],
        "rms_dbfs": rms_dbfs,
        "target_db": target_db,
        "reference_db": reference_db,
        "ratio_db": ratio_db
    })

    if (i + 1) % 20 == 0:
        print("Processed:", i + 1, "/", len(df))

features = pd.DataFrame(results)

features.to_csv("data/features.csv", index=False)

columns = ["rms_dbfs", "target_db", "ratio_db"]

print("\nFeature matrix shape:", features.shape)

print("\nFeature statistics:")
print(
    features.groupby("label")[columns]
    .agg(["min", "mean", "median", "max"])
    .T
)

print("\nAll recordings verified.")
print("Features saved to data/features.csv")