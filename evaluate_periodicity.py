from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from scipy.signal import (
    spectrogram,
    correlate,
    find_peaks,
    butter,
    sosfiltfilt
)

from scipy.ndimage import (
    median_filter,
    maximum_filter1d
)

root = Path("data/itu")

df = pd.read_csv("data/temporal_features.csv")

assert len(df) == 200
assert df["filename"].is_unique

Fs = 22050
L = 4096
hop = 1024

f0_min = 80
f0_max = 350

periodicity_threshold = 0.5

f0_candidates = np.arange(
    f0_min, f0_max + 1, 2
)

# Frequency range for autocorrelation
sos = butter(
    4,
    [80, 1500],
    btype="bandpass",
    fs=Fs,
    output="sos"
)

results = []
case_traces = {}

case_files = {
    "drone_0920.wav": "True positive",
    "drone_0687.wav": "False negative",
    "background_0102.wav": "False positive",
    "background_0860.wav": "True negative"
}


def to_db(power):

    return 10 * np.log10(
        np.maximum(power, 1e-30)
    )


# ================================================
# 1. Harmonic feature
# ================================================

def harmonic_analysis(x):

    f, t, S = spectrogram(
        x,
        fs=Fs,
        window="hann",
        nperseg=L,
        noverlap=L-hop,
        nfft=L,
        detrend=False,
        scaling="density",
        mode="psd"
    )

    assert S.shape == (2049, 18)

    dfreq = f[1] - f[0]

    # Local spectral reference
    reference = median_filter(
        S,
        size=(15, 1),
        mode="nearest"
    )

    contrast = to_db(S) - to_db(reference)

    # Allow +/- one frequency bin
    local_peak = maximum_filter1d(
        contrast,
        size=3,
        axis=0
    )

    # Expected frequencies for four harmonics
    harmonics = (
        f0_candidates[:, None]
        * np.arange(1, 5)[None, :]
    )

    harmonic_bins = np.rint(
        harmonics / dfreq
    ).astype(int)

    # Dimensions:
    # candidates x harmonics x frames
    harmonic_values = local_peak[
        harmonic_bins, :
    ]

    # Average across the four harmonics
    scores = np.mean(
        harmonic_values,
        axis=1
    )

    # Strongest candidate for each frame
    best_indices = np.argmax(
        scores,
        axis=0
    )

    best_scores = np.max(
        scores,
        axis=0
    )

    estimated_f0 = f0_candidates[
        best_indices
    ]

    return t, best_scores, estimated_f0


# ================================================
# 2. Normalized autocorrelation
# ================================================

def autocorrelation_analysis(frame):

    frame = frame - np.mean(frame)

    N = len(frame)

    min_lag = int(np.ceil(Fs / f0_max))
    max_lag = int(np.floor(Fs / f0_min))

    # Fast autocorrelation using FFT
    corr = correlate(
        frame,
        frame,
        mode="full",
        method="fft"
    )

    corr = corr[N-1:N+max_lag+1]

    lags = np.arange(len(corr))

    # Cumulative energy
    energy = np.concatenate((
        [0.0],
        np.cumsum(frame**2)
    ))

    # Energy in overlapping signal sections
    E1 = energy[N-lags]

    E2 = energy[N] - energy[lags]

    denominator = np.sqrt(
        np.maximum(E1 * E2, 0)
    )

    rho = np.divide(
        corr,
        denominator,
        out=np.zeros_like(corr),
        where=denominator > 1e-30
    )

    rho = np.clip(rho, -1, 1)

    # Search for local correlation maxima
    peaks, _ = find_peaks(rho)

    peaks = peaks[
        (peaks >= min_lag)
        & (peaks <= max_lag)
        & (rho[peaks] > 0)
    ]

    if len(peaks) == 0:

        return 0.0, np.nan

    best_lag = peaks[
        np.argmax(rho[peaks])
    ]

    strength = rho[best_lag]

    estimated_f0 = Fs / best_lag

    return strength, estimated_f0


# ================================================
# 3. Process all 200 recordings
# ================================================

for i, row in df.iterrows():

    filename = root / row["filename"]

    x, sample_rate = sf.read(
        filename,
        dtype="float64"
    )

    assert sample_rate == Fs
    assert x.shape == (22050,)

    # Frequency-domain harmonic analysis
    t, harmonic_scores, harmonic_f0 = (
        harmonic_analysis(x)
    )

    harmonic_score = np.median(
        harmonic_scores
    )

    # Bandpass preprocessing
    x_filtered = sosfiltfilt(sos, x)

    starts = np.arange(
        0, len(x)-L+1, hop
    )

    strengths = []
    estimated_frequencies = []

    for start in starts:

        frame = x_filtered[start:start+L]

        strength, estimated_f0 = (
            autocorrelation_analysis(frame)
        )

        strengths.append(strength)

        estimated_frequencies.append(
            estimated_f0
        )

    strengths = np.array(strengths)

    estimated_frequencies = np.array(
        estimated_frequencies
    )

    assert len(strengths) == 18

    # F11: Typical autocorrelation strength
    autocorr_strength = np.median(
        strengths
    )

    reliable = (
        (strengths >= periodicity_threshold)
        & np.isfinite(estimated_frequencies)
    )

    # F12: Periodicity persistence
    periodicity_persistence = np.mean(
        reliable
    )

    # F13: Frequency stability
    frequency_stability = 0.0

    if np.any(reliable):

        centre_frequency = np.median(
            estimated_frequencies[reliable]
        )

        stable = reliable & (
            np.abs(
                estimated_frequencies
                - centre_frequency
            ) <= 0.1 * centre_frequency
        )

        frequency_stability = np.mean(
            stable
        )

    # Preserve the existing features
    result = row.to_dict()

    result.update({
        "harmonic_score": harmonic_score,
        "autocorr_strength": autocorr_strength,
        "periodicity_persistence":
            periodicity_persistence,
        "frequency_stability":
            frequency_stability
    })

    results.append(result)

    if filename.name in case_files:

        case_traces[case_files[filename.name]] = {
            "time": t,
            "harmonic_scores": harmonic_scores,
            "harmonic_f0": harmonic_f0,
            "strengths": strengths,
            "autocorr_f0": estimated_frequencies
        }

    if (i + 1) % 20 == 0:

        print("Processed:", i+1, "/", len(df))


features = pd.DataFrame(results)

features.to_csv(
    "data/periodicity_features.csv",
    index=False
)

print("\nFeature matrix shape:", features.shape)

new_columns = [
    "harmonic_score",
    "autocorr_strength",
    "periodicity_persistence",
    "frequency_stability"
]

print("\nNEW FEATURE STATISTICS")

print(
    features.groupby("label")[new_columns]
    .agg(["min", "mean", "median", "max"])
    .T
)

selected = features[
    features["filename"].apply(
        lambda p: Path(p).name in case_files
    )
]

print("\nFOUR SELECTED RECORDINGS")

print(
    selected[["filename"] + new_columns]
    .to_string(index=False)
)


# ================================================
# 4. ROC evaluation
# ================================================

y = features["label"].to_numpy() == "drone"

assert np.sum(y) == 100
assert np.sum(~y) == 100


def calculate_roc(y, scores):

    assert np.isfinite(scores).all()

    thresholds = np.concatenate((
        [np.inf],
        np.unique(scores)[::-1]
    ))

    pd_values = []
    pfa_values = []

    for threshold in thresholds:

        prediction = scores >= threshold

        TP = np.sum(y & prediction)
        FP = np.sum(~y & prediction)

        pd_values.append(TP / np.sum(y))
        pfa_values.append(FP / np.sum(~y))

    pd_values = np.array(pd_values)
    pfa_values = np.array(pfa_values)

    auc = np.trapezoid(
        pd_values, pfa_values
    )

    return pfa_values, pd_values, thresholds, auc


detectors = {
    "Total RMS": features["rms_dbfs"],

    "Original absolute PSD":
        features["target_db"],

    "Temporal median":
        features["temporal_median_db"],

    "Harmonic score":
        features["harmonic_score"],

    "Autocorrelation":
        features["autocorr_strength"],

    "Periodicity persistence":
        features["periodicity_persistence"],

    "Frequency stability":
        features["frequency_stability"]
}

summary = []

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

for i, (name, values) in enumerate(
    detectors.items()
):

    scores = values.to_numpy()

    pfa, pd_values, thresholds, auc = (
        calculate_roc(y, scores)
    )

    valid = np.flatnonzero(pfa <= 0.05)

    best = valid[
        np.argmax(pd_values[valid])
    ]

    summary.append({
        "Detector": name,
        "AUC": auc,
        "PD_at_5pct_PFA": pd_values[best],
        "Actual_PFA": pfa[best],
        "Threshold": thresholds[best]
    })

    style = "--" if i < 3 else "-"

    line, = axes[0].plot(
        pfa,
        pd_values,
        linestyle=style,
        label=f"{name}: {auc:.3f}"
    )

    axes[1].plot(
        pfa,
        pd_values,
        linestyle=style,
        color=line.get_color()
    )

    axes[1].scatter(
        pfa[best],
        pd_values[best],
        color=line.get_color()
    )


for ax in axes:

    ax.plot([0, 1], [0, 1], "k:")

    ax.axvline(
        0.05,
        color="gray",
        linestyle=":"
    )

    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("Detection rate")
    ax.grid()


axes[0].set_xlim(0, 1)
axes[0].set_ylim(0, 1.02)
axes[0].set_title("Full ROC comparison")
axes[0].legend(fontsize=9)

axes[1].set_xlim(0, 0.15)
axes[1].set_ylim(0, 1.02)
axes[1].set_title("Low false-positive region")

summary = pd.DataFrame(summary)

summary = summary.sort_values(
    "AUC",
    ascending=False
)

print("\nPERIODICITY DETECTOR BENCHMARK")
print("=" * 75)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

output = Path("results")
output.mkdir(exist_ok=True)

summary.to_csv(
    output / "periodicity_roc_metrics.csv",
    index=False
)

fig.tight_layout()

fig.savefig(
    output / "periodicity_roc.png",
    dpi=150
)


# ================================================
# 5. Examine the four selected recordings
# ================================================

fig2, axes2 = plt.subplots(
    4, 3,
    figsize=(15, 11),
    layout="constrained"
)

order = [
    "True positive",
    "False negative",
    "False positive",
    "True negative"
]

for i, name in enumerate(order):

    case = case_traces[name]

    t = case["time"]

    # Harmonic score
    ax = axes2[i, 0]

    ax.plot(
        t,
        case["harmonic_scores"],
        marker="."
    )

    ax.set_title(f"{name}: Harmonic score")
    ax.set_ylabel("Contrast [dB]")
    ax.grid()

    # Autocorrelation strength
    ax = axes2[i, 1]

    ax.plot(
        t,
        case["strengths"],
        marker="."
    )

    ax.axhline(
        periodicity_threshold,
        color="red",
        linestyle="--"
    )

    ax.set_ylim(0, 1.05)
    ax.set_title("Autocorrelation strength")
    ax.grid()

    # Estimated repetition frequency
    ax = axes2[i, 2]

    ax.plot(
        t,
        case["harmonic_f0"],
        "o-",
        label="Harmonic estimate"
    )

    reliable = (
        case["strengths"]
        >= periodicity_threshold
    )

    ax.plot(
        t,
        np.where(
            reliable,
            case["autocorr_f0"],
            np.nan
        ),
        "s-",
        label="Autocorrelation estimate"
    )

    ax.set_ylim(70, 360)
    ax.set_ylabel("Frequency [Hz]")
    ax.set_title("Repetition frequency")
    ax.legend(fontsize=8)
    ax.grid()

    for ax in axes2[i, :]:

        ax.set_xlim(0, 1)
        ax.set_xlabel("Time [s]")


fig2.suptitle(
    "Harmonic and periodicity investigation"
)

fig2.savefig(
    output / "periodicity_cases.png",
    dpi=150
)

plt.show()