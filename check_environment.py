import numpy as np
import scipy
import matplotlib.pyplot as plt
import soundfile
import sklearn

Fs = 22050
N = 22050

t = np.arange(N) / Fs
x = np.sin(2 * np.pi * 440 * t)

print("NumPy:", np.__version__)
print("SciPy:", scipy.__version__)
print("Sampling frequency:", Fs)
print("Number of samples:", N)
print("Duration:", N / Fs)
print("RMS:", np.sqrt(np.mean(x**2)))

plt.plot(t[:250], x[:250])
plt.xlabel("Time [s]")
plt.ylabel("Amplitude")
plt.title("440 Hz sinusoidal signal")
plt.grid()
plt.show()