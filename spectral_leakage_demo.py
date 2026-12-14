import numpy as np
import matplotlib.pyplot as plt

Fs = 8000
N = 800
A = 1.0
f0 = 1003

t = np.arange(N) / Fs

x = A * np.cos(2 * np.pi * f0 * t)

X = np.fft.rfft(x)

f = np.fft.rfftfreq(N, d=1/Fs)

amplitude = np.abs(X) / N
amplitude[1:-1] *= 2

peak_index = np.argmax(amplitude)

print("True frequency:", f0)
print("Bin spacing:", Fs / N)
print("Detected frequency:", f[peak_index])
print("True amplitude:", A)
print("Measured amplitude:", amplitude[peak_index])

plt.stem(f, amplitude)

plt.xlabel("Frequency [Hz]")
plt.ylabel("Amplitude")
plt.title(f"Spectrum of {f0} Hz cosine")

plt.xlim(900, 1100)
plt.ylim(0, 1.1)

plt.grid()
plt.show()