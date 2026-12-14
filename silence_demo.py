import numpy as np

Fs = 22050
N = 22050

x = np.zeros(N)

power = np.mean(x**2)

rms = np.sqrt(power)

rms_dbfs = 20 * np.log10(max(rms, 1e-6))

power_dbfs = 10 * np.log10(max(power, 1e-12))

print("Power:", power)
print("RMS:", rms)
print("RMS [dBFS]:", rms_dbfs)
print("Power [dBFS]:", power_dbfs)