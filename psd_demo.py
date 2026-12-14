import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import get_window, periodogram

Fs = 8000
N = 800
f0 = 1000
A = 1.0

t = np.arange(N) / Fs

x = A * np.cos(2 * np.pi * f0 * t)

power_time = np.mean(x**2)

for window_name in ["boxcar", "hann"]:

    w = get_window(window_name, N, fftbins=True)

    x_windowed = x * w

    X = np.fft.rfft(x_windowed)

    f = np.fft.rfftfreq(N, d=1/Fs)

    # Manual PSD calculation
    psd = np.abs(X)**2 / (Fs * np.sum(w**2))

    psd[1:-1] *= 2

    df = Fs / N

    power_frequency = np.sum(psd) * df

    # Independent SciPy reference
    f_ref, psd_ref = periodogram(
        x,
        fs=Fs,
        window=w,
        detrend=False,
        scaling="density"
    )

    error = np.max(np.abs(psd - psd_ref))

    print("\nWindow:", window_name)
    print("Time-domain power:", power_time)
    print("Integrated PSD:", power_frequency)
    print("Peak PSD:", np.max(psd))
    print("Maximum reference error:", error)

    print("PSD verification:",
          np.allclose(psd, psd_ref,
                      rtol=0, atol=1e-12))

    plt.plot(f, psd, label=window_name)

plt.xlabel("Frequency [Hz]")
plt.ylabel("PSD [amplitude squared / Hz]")
plt.title("Power spectral density comparison")

plt.xlim(900, 1100)
plt.legend()
plt.grid()
plt.show()