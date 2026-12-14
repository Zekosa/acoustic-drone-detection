import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import get_window

Fs = 8000
N = 800
A = 1.0
f0 = 1003

t = np.arange(N) / Fs

x = A * np.cos(2 * np.pi * f0 * t)

f = np.fft.rfftfreq(N, d=1/Fs)

for window_name in ["boxcar", "hann"]:

    w = get_window(window_name, N, fftbins=True)

    coherent_gain = np.mean(w)

    x_windowed = x * w

    X = np.fft.rfft(x_windowed)

    amplitude = np.abs(X) / np.sum(w)

    amplitude[1:-1] *= 2

    peak_index = np.argmax(amplitude)

    print("\nWindow:", window_name)
    print("Window sum:", np.sum(w))
    print("Coherent gain:", coherent_gain)
    print("Peak frequency:", f[peak_index])
    print("Measured amplitude:", amplitude[peak_index])

    plt.plot(f, amplitude, label=window_name)

plt.xlabel("Frequency [Hz]")
plt.ylabel("Amplitude")
plt.title(f"Window comparison - {f0} Hz cosine")

plt.xlim(900, 1100)
plt.ylim(0, 1.1)

plt.legend()
plt.grid()
plt.show()