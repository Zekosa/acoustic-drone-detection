import numpy as np
import matplotlib.pyplot as plt

Fs = 8000
N = 800
f0 = 1000

t = np.arange(N) / Fs

x = np.cos(2 * np.pi * f0 * t)

X = np.fft.rfft(x)

f = np.fft.rfftfreq(N, d=1/Fs)

magnitude = np.abs(X)

peak_index = np.argmax(magnitude)

peak_frequency = f[peak_index]

print("Signal shape:", x.shape)
print("FFT shape:", X.shape)
print("FFT data type:", X.dtype)
print("Frequency bin spacing:", Fs / N)
print("Peak index:", peak_index)
print("Peak frequency:", peak_frequency)
print("Peak FFT magnitude:", magnitude[peak_index])

plt.plot(f, magnitude)
plt.xlabel("Frequency [Hz]")
plt.ylabel("Raw FFT magnitude")
plt.title("FFT of a 1000 Hz cosine")
plt.grid()
plt.show()