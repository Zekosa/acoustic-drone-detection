from pathlib import Path
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

root = Path("data/itu/audio")

files = sorted(root.rglob("*.wav"))

for filename in files:

    x, Fs = sf.read(filename, dtype="float64")

    N = len(x)

    dc = np.mean(x)
    power = np.mean(x**2)
    rms = np.sqrt(power)

    rms_dbfs = 20 * np.log10(max(rms, 1e-6))

    peak = np.max(np.abs(x))

    clipped = np.sum(
        (x <= -1.0) | (x >= 32767 / 32768)
    )

    label = filename.parent.name

    print(
        label,
        filename.name,
        rms,
        rms_dbfs,
        peak,
        dc,
        clipped
    )


fig, axes = plt.subplots(5, 2, figsize=(12, 10))

for i, filename in enumerate(files):

    x, Fs = sf.read(filename, dtype="float64")

    t = np.arange(len(x)) / Fs

    ax = axes.flat[i]

    ax.plot(t, x)

    ax.set_title(filename.name)
    ax.set_ylim(-0.2, 0.2)
    ax.set_xlim(0, 0.02)
    ax.grid()

plt.tight_layout()
plt.show()
