import numpy as np
import matplotlib.pyplot as plt

Fs = 8000
N = 800
f0 = 1003
A = 1.0

t = np.arange(N) / Fs

x = A * np.cos(2 * np.pi * f0 * t)

for Nfft in [800, 8000]:

    X = np.fft.rfft(x, n=Nfft)

    f = np.fft.rfftfreq(Nfft, d=1/Fs)

    amplitude = np.abs(X) / N

    amplitude[1:-1] *= 2

    peak_index = np.argmax(amplitude)

    print("\nFFT length:", Nfft)
    print("Original samples:", N)
    print("Observation duration:", N / Fs)
    print("Bin spacing:", Fs / Nfft)
    print("Peak frequency:", f[peak_index])
    print("Measured amplitude:", amplitude[peak_index])

    plt.plot(f, amplitude, marker=".",
             label=f"Nfft = {Nfft}")

plt.xlabel("Frequency [Hz]")
plt.ylabel("Amplitude")
plt.title("Zero padding comparison")

plt.xlim(950, 1050)
plt.ylim(0, 1.1)

plt.legend()
plt.grid()
plt.show()