from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from scipy.signal import periodogram
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parent

REFERENCE = ROOT / "results/dsp_reference_v1"
OUT = ROOT / "results/interference_analysis"
AUDIO = ROOT / "data/itu"

OUT.mkdir(parents=True, exist_ok=True)

FS = 22050
EPS = 1e-20
FRAME = 1024
HOP = 512


def power_db(p):
    return 10 * np.log10(np.maximum(p, EPS))


def quality_features(x, fs):

    x = np.asarray(x, dtype=np.float64)
    power = x ** 2

    total_energy = np.sum(power)
    mean_power = np.mean(power)

    # 1. RMS and crest factor
    rms_dbfs = power_db(mean_power)

    crest_db = (
        power_db(np.max(power)) - rms_dbfs
        if mean_power > EPS else 0.0
    )

    # 2. Energy concentrated in largest 1% of samples
    k = max(1, int(np.ceil(0.01 * len(x))))

    sorted_power = np.sort(power)

    top_energy = np.sum(sorted_power[-k:])

    top1_pct = (
        100 * top_energy / max(total_energy, EPS)
    )

    # 3. Robust RMS: remove largest 1%
    robust_power = np.mean(sorted_power[:-k])
    robust_rms_dbfs = power_db(robust_power)

    rms_drop_db = rms_dbfs - robust_rms_dbfs

    # 4. Frame-based PSD
    frames = sliding_window_view(x, FRAME)[::HOP]

    f, psd = periodogram(
        frames,
        fs=fs,
        window="hann",
        detrend=False,
        scaling="density",
        axis=-1
    )

    df = f[1] - f[0]

    frame_power = np.sum(psd, axis=1) * df
    total_power = np.sum(frame_power)

    def band_fraction(low, high):
        mask = (f >= low) & (f < high)

        band_power = np.sum(psd[:, mask]) * df

        return band_power / max(total_power, EPS)

    # 5. Low-frequency dominance
    low_fraction_pct = (
        100 * band_fraction(0, 500)
    )

    # 6. Temporal power variation
    frame_db = power_db(frame_power)

    frame_range_db = (
        np.percentile(frame_db, 90)
        - np.percentile(frame_db, 10)
    )

    # 7. Relative target-band powers
    mid_relative_db = power_db(
        band_fraction(1500, 2500)
    )

    high_relative_db = power_db(
        band_fraction(4500, 6500)
    )

    return {
        "rms_dbfs": rms_dbfs,
        "crest_db": crest_db,
        "top1_energy_pct": top1_pct,
        "robust_rms_dbfs": robust_rms_dbfs,
        "rms_drop_db": rms_drop_db,
        "low_fraction_pct": low_fraction_pct,
        "frame_range_db": frame_range_db,
        "mid_relative_db": mid_relative_db,
        "high_relative_db": high_relative_db,
    }
def numerical_checks():

    t = np.arange(FS) / FS

    tone = 0.1 * np.sin(2 * np.pi * 2000 * t)
    a = quality_features(tone, FS)

    # Sinusoidal crest factor = approximately 3.01 dB
    assert np.isclose(
        a["crest_db"], 3.01, atol=0.1
    )

    # Gain invariance
    b = quality_features(0.5 * tone, FS)

    for name in [
        "crest_db",
        "top1_energy_pct",
        "low_fraction_pct",
        "mid_relative_db",
        "high_relative_db",
        "frame_range_db"
    ]:
        assert np.isclose(
            a[name], b[name], atol=1e-6
        )

    # Impulsive interference
    impulse = tone.copy()
    impulse[FS // 2] = 0.95

    c = quality_features(impulse, FS)

    assert c["crest_db"] > a["crest_db"]

    assert (
        c["top1_energy_pct"]
        > a["top1_energy_pct"]
    )

    # Silence
    silence = quality_features(np.zeros(FS), FS)

    assert all(
        np.isfinite(v) for v in silence.values()
    )

    print("Numerical checks: PASS")


numerical_checks()
def numerical_checks():

    t = np.arange(FS) / FS

    tone = 0.1 * np.sin(2 * np.pi * 2000 * t)
    a = quality_features(tone, FS)

    # Sinusoidal crest factor = approximately 3.01 dB
    assert np.isclose(
        a["crest_db"], 3.01, atol=0.1
    )

    # Gain invariance
    b = quality_features(0.5 * tone, FS)

    for name in [
        "crest_db",
        "top1_energy_pct",
        "low_fraction_pct",
        "mid_relative_db",
        "high_relative_db",
        "frame_range_db"
    ]:
        assert np.isclose(
            a[name], b[name], atol=1e-6
        )

    # Impulsive interference
    impulse = tone.copy()
    impulse[FS // 2] = 0.95

    c = quality_features(impulse, FS)

    assert c["crest_db"] > a["crest_db"]

    assert (
        c["top1_energy_pct"]
        > a["top1_energy_pct"]
    )

    # Silence
    silence = quality_features(np.zeros(FS), FS)

    assert all(
        np.isfinite(v) for v in silence.values()
    )

    print("Numerical checks: PASS")


numerical_checks()
decision_path = (
    REFERENCE
    / "final_dsp_fusion"
    / "outer_decisions.csv"
)

decisions = pd.read_csv(decision_path)

training = pd.read_csv(
    ROOT / "data/training_features.csv"
)

# Verify that decisions contain exactly the training clips
keys = ["filename", "label", "group"]

assert len(decisions) == 3844
assert len(training) == 3844

assert not decisions["filename"].duplicated().any()
assert not training["filename"].duplicated().any()

assert set(
    decisions[keys].itertuples(index=False, name=None)
) == set(
    training[keys].itertuples(index=False, name=None)
)

# Convert saved decisions safely
prediction = (
    decisions["Overall"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "1.0": True,
        "0.0": False
    })
)

assert prediction.notna().all()

is_drone = decisions["label"].eq("drone")

decisions["outcome"] = np.select(
    [
        is_drone & prediction,
        is_drone & ~prediction,
        ~is_drone & prediction
    ],
    ["TP", "FN", "FP"],
    default="TN"
)

expected = {
    "TP": 2989,
    "FN": 155,
    "FP": 30,
    "TN": 670
}

assert (
    decisions["outcome"].value_counts().to_dict()
    == expected
)

print("Frozen reference regression: PASS")
print("Training clips verified:", len(decisions))

records = []

for i, row in enumerate(
    decisions.itertuples(index=False), start=1
):

    path = AUDIO / row.filename

    x, fs = sf.read(path, dtype="float64")

    assert fs == FS
    assert x.ndim == 1
    assert len(x) == FS
    assert np.isfinite(x).all()

    features = quality_features(x, fs)

    records.append({
        "filename": row.filename,
        "label": row.label,
        "group": row.group,
        "outcome": row.outcome,
        **features
    })

    if i % 500 == 0 or i == len(decisions):
        print(f"Processed {i}/{len(decisions)}")

results = pd.DataFrame(records)

results.to_csv(
    OUT / "signal_quality_features.csv",
    index=False
)

metrics = [
    "rms_dbfs",
    "crest_db",
    "top1_energy_pct",
    "robust_rms_dbfs",
    "rms_drop_db",
    "low_fraction_pct",
    "frame_range_db",
    "mid_relative_db",
    "high_relative_db"
]

print("\nFEATURE MEDIANS BY OUTCOME")

summary = results.groupby("outcome")[metrics].median()

print(summary.T.round(3).to_string())

summary.to_csv(
    OUT / "outcome_medians.csv"
)
plot_metrics = [
    "crest_db",
    "top1_energy_pct",
    "low_fraction_pct",
    "frame_range_db",
    "mid_relative_db",
    "high_relative_db"
]


def plot_ecdf(ax, values, label):

    values = np.sort(np.asarray(values))
    probability = (
        np.arange(1, len(values) + 1) / len(values)
    )

    ax.step(
        values,
        probability,
        where="post",
        label=label
    )


# Figure 1: Detected versus missed drones
# Figure 2: Correct versus false background detections

for title, outcomes in [
    ("Drone signal quality", ["TP", "FN"]),
    ("Background signal quality", ["TN", "FP"])
]:

    fig, axes = plt.subplots(
        2, 3, figsize=(15, 8)
    )

    for ax, metric in zip(
        axes.flat, plot_metrics
    ):

        for outcome in outcomes:

            values = results.loc[
                results["outcome"] == outcome,
                metric
            ]

            plot_ecdf(
                ax,
                values,
                f"{outcome} ({len(values)})"
            )

        ax.set_title(metric)
        ax.set_ylabel("Empirical CDF")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(title)
    fig.tight_layout()

    fig.savefig(
        OUT / (
            title.lower().replace(" ", "_") + ".png"
        ),
        dpi=160
    )


# Figure 3: Compare missed and detected drones
# within the same recording groups

drone = results[results["label"] == "drone"]

group_medians = drone.groupby(
    ["group", "outcome"]
)[metrics].median()

group_medians.to_csv(
    OUT / "drone_group_medians.csv"
)

tp = group_medians.xs("TP", level="outcome")
fn = group_medians.xs("FN", level="outcome")

common = tp.index.intersection(fn.index)

difference = fn.loc[common] - tp.loc[common]

difference.to_csv(
    OUT / "drone_group_FN_minus_TP.csv"
)

print("\nWITHIN-GROUP MEDIAN DIFFERENCES: FN - TP")

print(
    difference.round(2).to_string()
)

fig, axes = plt.subplots(
    2, 3, figsize=(15, 8)
)

names = [
    g.replace("drone_interval_", "D")
    for g in common
]

for ax, metric in zip(axes.flat, plot_metrics):

    ax.bar(names, difference[metric])
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title(metric)
    ax.set_ylabel("FN median - TP median")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.3)

fig.suptitle(
    "Signal quality differences within drone groups"
)

fig.tight_layout()

fig.savefig(
    OUT / "within_group_differences.png",
    dpi=160
)

print(f"\nSaved to {OUT}")

print(
    "Training diagnostics only. "
    "No detector parameters changed. "
    "Validation/test untouched."
)

plt.show()