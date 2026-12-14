from pathlib import Path
import sys
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from scipy.signal import periodogram, spectrogram

root = Path("data/itu")

df = pd.read_csv("data/features.csv")

threshold = -120

# ------------------------------------------------
# Classify recordings using our original detector
# ------------------------------------------------

actual = df["label"] == "drone"
predicted = df["target_db"] >= threshold

tp = df[actual & predicted]
fn = df[actual & ~predicted]
fp = df[~actual & predicted]
tn = df[~actual & ~predicted]

print("Available recordings:")
print("TP:", len(tp))
print("FN:", len(fn))
print("FP:", len(fp))
print("TN:", len(tn))


# ------------------------------------------------
# Select representative recordings
# ------------------------------------------------

def select_middle(subset):

    ordered = subset.sort_values("target_db")

    return ordered.iloc[len(ordered) // 2]


cases = {
    "True positive": select_middle(tp),

    "False negative": select_middle(fn),

    "False positive":
        fp.loc[fp["target_db"].idxmax()],

    "True negative": select_middle(tn)
}


# ------------------------------------------------
# Print selected recordings
# ------------------------------------------------

for name, row in cases.items():

    print("\n" + name)
    print("-" * 40)

    print(row.to_string())


# ------------------------------------------------
# Optional audio playback on Windows
# ------------------------------------------------

if "--listen" in sys.argv:

    import winsound

    for name, row in cases.items():

        filename = root / row["filename"]

        input(
            f"\nPress Enter to listen to {name}: "
            f"{filename.name}"
        )

        winsound.PlaySound(
            str(filename.resolve()),
            winsound.SND_FILENAME
        )

    sys.exit(0)


# ------------------------------------------------
# Create visualization
# ------------------------------------------------

fig, axes = plt.subplots(
    4, 3,
    figsize=(16, 12),
    layout="constrained"
)

for i, (name, row) in enumerate(cases.items()):

    filename = root / row["filename"]

    x, Fs = sf.read(filename)

    t = np.arange(len(x)) / Fs

    # --------------------------------------------
    # 1. Time-domain waveform
    # --------------------------------------------

    ax = axes[i, 0]

    ax.plot(t, x, linewidth=0.7)

    ax.set_title(
        f"{name}: {filename.name}\n"
        f"RMS = {row['rms_dbfs']:.2f} dBFS"
    )

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0, 1)
    ax.grid()


    # --------------------------------------------
    # 2. Full recording PSD
    # --------------------------------------------

    f, psd = periodogram(
        x,
        fs=Fs,
        window="hann",
        detrend=False,
        scaling="density"
    )

    psd_db = 10 * np.log10(
        np.maximum(psd, 1e-16)
    )

    ax = axes[i, 1]

    ax.plot(f, psd_db, linewidth=0.7)

    ax.axvspan(
        5500, 6500,
        color="orange",
        alpha=0.2
    )

    ax.set_title(
        f"Target PSD = {row['target_db']:.2f} dB"
    )

    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("PSD [dB re 1/Hz]")

    ax.set_xlim(0, Fs / 2)
    ax.set_ylim(-160, -30)
    ax.grid()


    # --------------------------------------------
    # 3. STFT-based PSD spectrogram
    # --------------------------------------------

    f_stft, t_stft, S = spectrogram(
        x,
        fs=Fs,
        window="hann",
        nperseg=1024,
        noverlap=768,
        nfft=1024,
        detrend=False,
        scaling="density",
        mode="psd"
    )

    S_db = 10 * np.log10(
        np.maximum(S, 1e-16)
    )

    ax = axes[i, 2]

    mesh = ax.pcolormesh(
        t_stft,
        f_stft,
        S_db,
        shading="auto",
        cmap="viridis",
        vmin=-145,
        vmax=-60
    )

    ax.set_title("Spectrogram")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Frequency [Hz]")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, Fs / 2)


fig.colorbar(
    mesh,
    ax=axes[:, 2].tolist(),
    label="PSD [dB re 1/Hz]"
)

fig.suptitle(
    "Drone detection - Failure case investigation",
    fontsize=16
)

output = Path("results")
output.mkdir(exist_ok=True)

plt.savefig(
    output / "failure_case_analysis.png",
    dpi=150
)

plt.show()