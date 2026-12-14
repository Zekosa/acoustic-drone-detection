import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import get_window, stft

Fs = 8000
N = 8000

L = 800
H = 400
Nfft = 800

t = np.arange(N) / Fs

# Generate linear chirp
x = np.cos(2 * np.pi * (500*t + 500*t**2))

# Generate window
w = get_window("hann", L, fftbins=True)

# Calculate frame starting indices
starts = np.arange(0, N - L + 1, H)

# Frequency and frame time axes
f = np.fft.rfftfreq(Nfft, d=1/Fs)

frame_times = (starts + L/2) / Fs

# Allocate complex STFT matrix
Z = np.zeros(
    (len(f), len(starts)),
    dtype=np.complex128
)

# Calculate FFT for every frame
for i, start in enumerate(starts):

    frame = x[start:start + L]

    frame_windowed = frame * w

    X = np.fft.rfft(frame_windowed, n=Nfft)

    Z[:, i] = X / np.sum(w)

# Calculate one-sided amplitude
amplitude = np.abs(Z)

amplitude[1:-1, :] *= 2

# Convert amplitude to dB, reference amplitude = 1
amplitude_db = 20 * np.log10(
    np.maximum(amplitude, 1e-6)
)

# Find dominant frequency in every frame
peak_indices = np.argmax(amplitude, axis=0)

peak_frequencies = f[peak_indices]

print("Frame starting indices:", starts)
print("Number of frames:", len(starts))
print("STFT shape:", Z.shape)
print("Frame times:", frame_times)
print("Peak frequencies:", peak_frequencies)

f_ref, times_ref, Z_ref = stft(
    x,
    fs=Fs,
    window=w,
    nperseg=L,
    noverlap=L-H,
    nfft=Nfft,
    detrend=False,
    boundary=None,
    padded=False,
    scaling="spectrum"
)

error = np.max(np.abs(Z - Z_ref))

print("\nMaximum reference error:", error)

print("STFT verification:",
      np.allclose(Z, Z_ref,
                  rtol=0, atol=1e-12))

print("Frequency axis verification:",
      np.allclose(f, f_ref))

print("Time axis verification:",
      np.allclose(frame_times, times_ref))

plt.figure(figsize=(10, 5))

plt.pcolormesh(
    frame_times,
    f,
    amplitude_db,
    shading="auto",
    cmap="viridis",
    vmin=-80,
    vmax=0
)

plt.colorbar(label="Amplitude [dB re 1]")

plt.xlabel("Time [s]")
plt.ylabel("Frequency [Hz]")
plt.title("STFT of a 500-1500 Hz chirp")

plt.ylim(0, 2000)

plt.tight_layout()
plt.show()