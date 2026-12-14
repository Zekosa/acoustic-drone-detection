import numpy as np
import matplotlib.pyplot as plt

Fs = 8000
N = 800
f0 = 1000
A = 0.5

t = np.arange(N) / Fs

x = A * np.cos(2 * np.pi * f0 * t)

X = np.fft.rfft(x)

f = np.fft.rfftfreq(N, d=1/Fs)

amplitude = np.abs(X) / N

amplitude[1:-1] *= 2

peak_index = np.argmax(amplitude)

print("Peak frequency:", f[peak_index])
print("Expected amplitude:", A)
print("Measured amplitude:", amplitude[peak_index])

plt.plot(f, amplitude)

plt.xlabel("Frequency [Hz]")
plt.ylabel("Amplitude")
plt.title("One-sided amplitude spectrum")

plt.grid()
plt.show()