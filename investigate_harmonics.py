from pathlib import Path
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

from scipy.signal import spectrogram, find_peaks
from scipy.ndimage import median_filter

root = Path("data/itu")

cases = {
    "True positive":
        "audio/drone/drone_0920.wav",

    "False negative":
        "audio/drone/drone_0687.wav",

    "False positive":
        "audio/background/background_0102.wav",

    "True negative":
        "audio/background/background_0860.wav"
}

frame_length = 4096
overlap = 3072

fmin = 50
fmax = 1500

fig, axes = plt.subplots(
    4, 3,
    figsize=(16, 12),
    layout="constrained"
)


def to_db(power):

    return 10 * np.log10(
        np.maximum(power, 1e-30)
    )


for i, (name, relative_path) in enumerate(cases.items()):

    filename = root / relative_path

    x, Fs = sf.read(filename)

    assert Fs == 22050
    assert x.shape == (22050,)

    # -------------------------------------------
    # 1. High-resolution spectrogram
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

    assert S.shape == (2049, 18)

    S_db = to_db(S)

    df = f[1] - f[0]

    band = (f >= fmin) & (f <= fmax)

    # -------------------------------------------
    # 2. Average spectrum across time
    # -------------------------------------------

    average_psd = np.mean(S, axis=1)

    average_db = to_db(average_psd)

    # -------------------------------------------
    # 3. Detect prominent spectral peaks
    # -------------------------------------------

    peaks, properties = find_peaks(
        average_db,
        prominence=6,
        distance=int(np.ceil(20 / df)),
        wlen=41
    )

    # Restrict peaks to investigation band
    valid = band[peaks]

    peaks = peaks[valid]

    prominences = properties["prominences"][valid]

    # Keep up to eight most prominent peaks
    strongest = np.argsort(prominences)[-8:]

    peaks = peaks[strongest]
    prominences = prominences[strongest]

    # Sort selected peaks by frequency
    order = np.argsort(f[peaks])

    peaks = peaks[order]
    prominences = prominences[order]

    peak_frequencies = f[peaks]

    # -------------------------------------------
    # 4. Local spectral contrast
    # -------------------------------------------

    local_reference = median_filter(
        S,
        size=(15, 1),
        mode="nearest"
    )

    contrast_db = (
        S_db - to_db(local_reference)
    )

    # -------------------------------------------
    # 5. Print numerical results
    # -------------------------------------------

    print("\n" + name)
    print("=" * 50)
    print("Filename:", filename.name)
    print("STFT shape:", S.shape)
    print("Bin spacing:", round(df, 2), "Hz")

    print("\nPeak frequency | PSD | Prominence")

    for k, prominence in zip(peaks, prominences):

        print(
            f"{f[k]:8.2f} Hz | "
            f"{average_db[k]:8.2f} dB | "
            f"{prominence:6.2f} dB"
        )

    print("\nSelected peak spacing [Hz]:")

    print(
        np.round(
            np.diff(peak_frequencies), 2
        )
    )

    # -------------------------------------------
    # 6. Plot average PSD and detected peaks
    # -------------------------------------------

    ax = axes[i, 0]

    ax.plot(f, average_db, linewidth=1)

    ax.scatter(
        f[peaks],
        average_db[peaks],
        color="red",
        s=25,
        zorder=3
    )

    ax.set_title(
        f"{name}: {filename.name}\n"
        "Time-averaged PSD"
    )

    ax.set_xlim(0, fmax)
    ax.set_ylim(-150, -30)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("PSD [dB re 1/Hz]")
    ax.grid()

    # -------------------------------------------
    # 7. Plot high-resolution spectrogram
    # -------------------------------------------

    ax = axes[i, 1]

    mesh1 = ax.pcolormesh(
        t,
        f,
        S_db,
        shading="auto",
        cmap="viridis",
        vmin=-140,
        vmax=-50
    )

    ax.set_title("High-resolution spectrogram")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, fmax)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Frequency [Hz]")

    # -------------------------------------------
    # 8. Plot local spectral contrast
    # -------------------------------------------

    ax = axes[i, 2]

    mesh2 = ax.pcolormesh(
        t,
        f,
        contrast_db,
        shading="auto",
        cmap="viridis",
        vmin=0,
        vmax=20
    )

    ax.set_title("Local spectral contrast")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, fmax)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Frequency [Hz]")


fig.colorbar(
    mesh1,
    ax=axes[:, 1].tolist(),
    label="PSD [dB re 1/Hz]"
)

fig.colorbar(
    mesh2,
    ax=axes[:, 2].tolist(),
    label="Local contrast [dB]"
)

fig.suptitle(
    "Drone detection - Harmonic structure investigation",
    fontsize=16
)

output = Path("results")
output.mkdir(exist_ok=True)

plt.savefig(
    output / "harmonic_investigation.png",
    dpi=150
)

plt.show()