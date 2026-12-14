from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/temporal_features.csv")

assert len(df) == 200

y = df["label"].to_numpy() == "drone"

assert np.sum(y) == 100
assert np.sum(~y) == 100


def calculate_roc(y, scores):

    assert np.isfinite(scores).all()

    thresholds = np.concatenate((
        [np.inf],
        np.unique(scores)[::-1]
    ))

    pd_values = []
    pfa_values = []

    for threshold in thresholds:

        prediction = scores >= threshold

        TP = np.sum(y & prediction)
        FP = np.sum(~y & prediction)

        PD = TP / np.sum(y)
        PFA = FP / np.sum(~y)

        pd_values.append(PD)
        pfa_values.append(PFA)

    pd_values = np.array(pd_values)
    pfa_values = np.array(pfa_values)

    auc = np.trapezoid(
        pd_values,
        pfa_values
    )

    return pfa_values, pd_values, thresholds, auc


# -----------------------------------------------
# Define detection scores
# -----------------------------------------------

features = {
    "Total RMS":
        df["rms_dbfs"].to_numpy(),

    "Original absolute PSD":
        df["target_db"].to_numpy(),

    "Original relative PSD":
        df["ratio_db"].to_numpy(),

    "Temporal mean":
        df["temporal_mean_db"].to_numpy(),

    "Temporal median":
        df["temporal_median_db"].to_numpy(),

    "Temporal maximum":
        df["temporal_max_db"].to_numpy(),

    "Low transient dominance":
        -df["transient_db"].to_numpy(),

    "Persistence":
        df["persistence"].to_numpy(),

    "Low temporal variability":
        -df["variability_db"].to_numpy()
}

summary = []

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

for i, (name, scores) in enumerate(features.items()):

    pfa, pd_values, thresholds, auc = calculate_roc(
        y,
        scores
    )

    valid = np.flatnonzero(pfa <= 0.05)

    best = valid[np.argmax(pd_values[valid])]

    summary.append({
        "Detector": name,
        "AUC": auc,
        "PD_at_5pct_PFA": pd_values[best],
        "Actual_PFA": pfa[best],
        "Score_threshold": thresholds[best]
    })

    linestyle = "--" if i < 3 else "-"

    line, = axes[0].plot(
        pfa,
        pd_values,
        linestyle=linestyle,
        linewidth=1.8,
        label=f"{name}: {auc:.3f}"
    )

    axes[1].plot(
        pfa,
        pd_values,
        linestyle=linestyle,
        color=line.get_color(),
        linewidth=1.8
    )

    axes[1].scatter(
        pfa[best],
        pd_values[best],
        color=line.get_color(),
        s=40
    )


# -----------------------------------------------
# Format ROC plots
# -----------------------------------------------

for ax in axes:

    ax.plot(
        [0, 1],
        [0, 1],
        "k:",
        alpha=0.5
    )

    ax.axvline(
        0.05,
        color="gray",
        linestyle=":"
    )

    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("Detection rate")
    ax.grid()

axes[0].set_xlim(0, 1)
axes[0].set_ylim(0, 1.02)

axes[0].set_title("Full ROC comparison")
axes[0].legend(fontsize=8, loc="lower right")

axes[1].set_xlim(0, 0.15)
axes[1].set_ylim(0, 1.02)

axes[1].set_title("Low false-positive region")


# -----------------------------------------------
# Display and save results
# -----------------------------------------------

summary = pd.DataFrame(summary)

summary = summary.sort_values(
    "AUC",
    ascending=False
)

print("\nTEMPORAL DETECTOR BENCHMARK")
print("=" * 75)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

output = Path("results")
output.mkdir(exist_ok=True)

summary.to_csv(
    output / "temporal_roc_metrics.csv",
    index=False
)

plt.tight_layout()

plt.savefig(
    output / "temporal_roc_comparison.png",
    dpi=150
)

plt.show()