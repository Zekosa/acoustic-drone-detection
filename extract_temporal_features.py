from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from scipy.signal import spectrogram

root = Path("data/itu")

df = pd.read_csv("data/features.csv")

assert len(df) == 200
assert df["filename"].is_unique

frame_length = 1024
overlap = 768
threshold = -120

results = []

# Save frame-level measurements for our four cases
case_files = {
    "drone_0920.wav": "True positive",
    "drone_0687.wav": "False negative",
    "background_0102.wav": "False positive",
    "background_0860.wav": "True negative"
}

case_traces = {}


def to_db(power):

    return 10 * np.log10(
        np.maximum(power, 1e-30)
    )


for i, row in df.iterrows():

    filename = root / row["filename"]

    x, Fs = sf.read(filename)

    assert Fs == 22050
    assert x.shape == (22050,)

    # -------------------------------------------
    # Calculate frame-level PSD
    # -------------------------------------------

    f, t, S = spectrogram(
        x,
        fs=Fs,
        window="hann",
        nperseg=frame_length,
        noverlap=overlap,
        nfft=frame_length,
        detrend=False,
        scaling="density",
        mode="psd"
    )

    assert S.shape == (513, 83)

    # Select target frequency band
    target = (f >= 5500) & (f < 6500)

    # Average PSD over frequency for each frame
    frame_power = np.mean(
        S[target, :],
        axis=0
    )

    frame_db = to_db(frame_power)

    # -------------------------------------------
    # Calculate temporal detection features
    # -------------------------------------------

    mean_db = to_db(np.mean(frame_power))

    median_db = to_db(np.median(frame_power))

    max_db = to_db(np.max(frame_power))

    transient_db = max_db - median_db

    persistence = np.mean(
        frame_db >= threshold
    )

    variability_db = np.std(frame_db)

    # Preserve our previous features
    result = row.to_dict()

    result.update({
        "temporal_mean_db": mean_db,
        "temporal_median_db": median_db,
        "temporal_max_db": max_db,
        "transient_db": transient_db,
        "persistence": persistence,
        "variability_db": variability_db
    })

    results.append(result)

    # Store traces for our four selected recordings
    if filename.name in case_files:

        name = case_files[filename.name]

        case_traces[name] = (
            t,
            frame_db,
            filename.name
        )

    if (i + 1) % 20 == 0:

        print(
            "Processed:",
            i + 1,
            "/",
            len(df)
        )


# -----------------------------------------------
# Save extracted features
# -----------------------------------------------

features = pd.DataFrame(results)

features.to_csv(
    "data/temporal_features.csv",
    index=False
)

columns = [
    "temporal_mean_db",
    "temporal_median_db",
    "temporal_max_db",
    "transient_db",
    "persistence",
    "variability_db"
]

print("\nFeature matrix shape:", features.shape)

print("\nTemporal feature statistics:")

print(
    features.groupby("label")[columns]
    .agg(["min", "mean", "median", "max"])
    .T
)

print("\nFour selected recordings:")

selected = features[
    features["filename"].apply(
        lambda p: Path(p).name in case_files
    )
]

print(
    selected[["filename"] + columns]
    .to_string(index=False)
)


# -----------------------------------------------
# Plot temporal power for our four cases
# -----------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 8),
    sharex=True,
    sharey=True
)

order = [
    "True positive",
    "False negative",
    "False positive",
    "True negative"
]

for ax, name in zip(axes.flat, order):

    t, frame_db, filename = case_traces[name]

    ax.plot(t, frame_db, linewidth=1.5)

    ax.axhline(
        threshold,
        color="red",
        linestyle="--",
        label="Threshold"
    )

    ax.axhline(
        np.median(frame_db),
        color="green",
        linestyle=":",
        label="Median"
    )

    ax.set_title(f"{name}: {filename}")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Target PSD [dB re 1/Hz]")
    ax.set_xlim(0, 1)
    ax.grid()
    ax.legend()

fig.suptitle(
    "Temporal evolution of target-band PSD"
)

plt.tight_layout()

output = Path("results")
output.mkdir(exist_ok=True)

plt.savefig(
    output / "temporal_failure_cases.png",
    dpi=150
)

plt.show()