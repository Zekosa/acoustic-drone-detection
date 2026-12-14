import numpy as np

Fs = 16000
N = 16000

t = np.arange(N) / Fs

x1 = np.cos(2 * np.pi * 10000 * t)
x2 = np.cos(2 * np.pi * 6000 * t)

error = np.max(np.abs(x1 - x2))

print("Maximum difference:", error)

result = np.allclose(x1, x2, rtol=0, atol=1e-10)

print("Are the signals identical?", result)