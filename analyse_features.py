import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/features.csv")

drone = df[df["label"] == "drone"]
background = df[df["label"] == "background"]

feature_names = [
    "rms_dbfs",
    "target_db",
    "ratio_db"
]

titles = [
    "Total RMS",
    "Absolute target PSD",
    "Relative target PSD"
]

fig, axes = plt.subplots(
    1, 3, figsize=(15, 5)
)

for i, feature in enumerate(feature_names):

    ax = axes[i]

    ax.scatter(
        background[feature],
        [0] * len(background),
        alpha=0.5,
        label="Background"
    )

    ax.scatter(
        drone[feature],
        [1] * len(drone),
        alpha=0.5,
        label="Drone"
    )

    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Background", "Drone"])

    ax.set_xlabel("Feature value [dB]")
    ax.set_title(titles[i])
    ax.set_ylim(-0.5, 1.5)
    ax.grid()

# Your original proposed threshold
axes[1].axvline(
    -120,
    color="red",
    linestyle="--",
    label="Threshold"
)

axes[1].legend()

plt.tight_layout()
plt.savefig("data/feature_distributions.png", dpi=150)
plt.show()