import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

# filename = "data/itu/audio/drone/drone_1992.wav"
filename = "data/itu/audio/background/background_0156.wav"

x, Fs = sf.read(filename, dtype="float64")

print("Sampling frequency:", Fs)
print("Signal shape:", x.shape)
print("Data type:", x.dtype)
print("Number of samples:", len(x))
print("First ten samples:", x[:10])

N = len(x)

duration = N / Fs

minimum = np.min(x)
maximum = np.max(x)

dc = np.mean(x)

power = np.mean(x**2)

rms = np.sqrt(power)

rms_dbfs = 20 * np.log10(max(rms, 1e-6))

power_dbfs = 10 * np.log10(max(power, 1e-12))

print("RMS [dBFS]:", rms_dbfs)
print("Power [dBFS]:", power_dbfs)

print("Duration:", duration)
print("Minimum:", minimum)
print("Maximum:", maximum)
print("DC component:", dc)
print("Average power:", power)
print("RMS:", rms)

peak = np.max(np.abs(x))

clipped_samples = np.sum(
    (x <= -1.0) | (x >= 32767 / 32768)
)

print("Peak amplitude:", peak)
print("Clipped samples:", clipped_samples)

t = np.arange(N) / Fs

plt.figure(figsize=(10, 4))

plt.plot(t, x)

plt.xlabel("Time [s]")
plt.ylabel("Normalized amplitude")
plt.title(filename)

plt.ylim(-0.02, 0.02)
plt.xlim(0, 0.02)

plt.grid()
plt.tight_layout()
plt.show()