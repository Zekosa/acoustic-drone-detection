from pathlib import Path
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
import pandas as pd

from scipy.signal import periodogram

root = Path("data/itu")

df = pd.read_csv("data/manifest.csv")
train = df[df["partition"] == "train"]

fig, axes = plt.subplots(
    5, 2,
    figsize=(14, 10),
    sharex=True,
    sharey=True
)

for col, label in enumerate(["drone", "background"]):

    subset = train[train["label"] == label]

    files = [
        root / name
        for name in subset["filename"]
        if (root / name).is_file()
    ]

    assert len(files) == 5

    for row, filename in enumerate(files):

        x, Fs = sf.read(filename)

        f, psd = periodogram(
            x,
            fs=Fs,
            window="hann",
            detrend=False,
            scaling="density"
        )
        target = (f >= 5500) & (f < 6500)

        reference = (
            ((f >= 4500) & (f < 5500)) |
            ((f >= 6500) & (f < 7500))
        )

        P_target = np.mean(psd[target])

        P_reference = np.mean(psd[reference])

        ratio = P_target / P_reference

        ratio_db = 10 * np.log10(ratio)

        print(label, filename.name, ratio_db)
        psd_db = 10 * np.log10(
            np.maximum(psd, 1e-16)
        )
        print(
        label,
        filename.name,
        10 * np.log10(P_target),
        10 * np.log10(P_reference),
        ratio_db
        )
        
        ax = axes[row, col]

        ax.plot(f, psd_db)
        ax.set_title(filename.name)
        ax.grid()

fig.supxlabel("Frequency [Hz]")
fig.supylabel("PSD [dB re 1 amplitude²/Hz]")

plt.tight_layout()
plt.show()