import numpy as np

x = np.array([
    [0.2, 0.4],
    [0.4, 0.6],
    [-0.6, -0.2],
    [-0.2, 0.2]
])

print("Stereo signal:")
print(x)

print("Stereo shape:", x.shape)

mono = np.mean(x, axis=1)

print("Mono signal:", mono)
print("Mono shape:", mono.shape)