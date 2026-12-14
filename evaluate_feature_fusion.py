from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/periodicity_features.csv")

assert len(df) == 200
assert df["filename"].is_unique

y = df["label"].to_numpy() == "drone"

assert np.sum(y) == 100
assert np.sum(~y) == 100

output = Path("results")
output.mkdir(exist_ok=True)

# ================================================
# 1. Investigate feature correlation
# ================================================

columns = [
    "rms_dbfs",
    "target_db",
    "ratio_db",
    "temporal_median_db",
    "harmonic_score",
    "autocorr_strength",
    "periodicity_persistence",
    "frequency_stability"
]

print("\nFEATURE CORRELATION")
print("=" * 75)

correlation = df[columns].corr()

print(correlation.round(3).to_string())

correlation.to_csv(
    output / "feature_correlation.csv"
)


# ================================================
# 2. Calculate ROC and detection metrics
# ================================================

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

        pd_values.append(
            TP / np.sum(y)
        )

        pfa_values.append(
            FP / np.sum(~y)
        )

    pd_values = np.array(pd_values)
    pfa_values = np.array(pfa_values)

    auc = np.trapezoid(
        pd_values,
        pfa_values
    )

    valid = np.flatnonzero(
        pfa_values <= 0.05
    )

    best = valid[
        np.argmax(pd_values[valid])
    ]

    return {
        "AUC": auc,
        "PD": pd_values[best],
        "PFA": pfa_values[best],
        "threshold": thresholds[best],
        "roc_pd": pd_values,
        "roc_pfa": pfa_values
    }


# ================================================
# 3. Investigate complementary detections
# ================================================

harmonic = df["harmonic_score"].to_numpy()

temporal = df["temporal_median_db"].to_numpy()

harmonic_metrics = calculate_roc(y, harmonic)

temporal_metrics = calculate_roc(y, temporal)

harmonic_detected = (
    harmonic >= harmonic_metrics["threshold"]
)

temporal_detected = (
    temporal >= temporal_metrics["threshold"]
)

both = harmonic_detected & temporal_detected

harmonic_only = (
    harmonic_detected & ~temporal_detected
)

temporal_only = (
    temporal_detected & ~harmonic_detected
)

neither = (
    ~harmonic_detected & ~temporal_detected
)

overlap_summary = pd.DataFrame([
    {
        "Category": "Both detectors",
        "Drone": np.sum(y & both),
        "Background": np.sum(~y & both)
    },
    {
        "Category": "Harmonic only",
        "Drone": np.sum(y & harmonic_only),
        "Background": np.sum(~y & harmonic_only)
    },
    {
        "Category": "Temporal only",
        "Drone": np.sum(y & temporal_only),
        "Background": np.sum(~y & temporal_only)
    },
    {
        "Category": "Neither detector",
        "Drone": np.sum(y & neither),
        "Background": np.sum(~y & neither)
    }
])

print("\nCOMPLEMENTARY DETECTIONS")
print("=" * 75)

print(
    overlap_summary.to_string(index=False)
)

print(
    "\nAdditional drones detected by temporal only:",
    np.sum(y & temporal_only)
)

print(
    "Additional false positives from temporal only:",
    np.sum(~y & temporal_only)
)

overlap_summary.to_csv(
    output / "fusion_detection_overlap.csv",
    index=False
)


# ================================================
# 4. Robust feature normalization
# ================================================

def robust_normalize(x):

    median = np.median(x)

    q25 = np.percentile(x, 25)

    q75 = np.percentile(x, 75)

    iqr = q75 - q25

    assert iqr > 0

    normalized = (x - median) / iqr

    return normalized, median, iqr


z_h, h_median, h_iqr = robust_normalize(
    harmonic
)

z_t, t_median, t_iqr = robust_normalize(
    temporal
)

print("\nNORMALIZATION PARAMETERS")
print("=" * 75)

print(
    f"Harmonic: median={h_median:.4f}, "
    f"IQR={h_iqr:.4f}"
)

print(
    f"Temporal: median={t_median:.4f}, "
    f"IQR={t_iqr:.4f}"
)

normalization = pd.DataFrame([
    {
        "feature": "harmonic_score",
        "median": h_median,
        "iqr": h_iqr
    },
    {
        "feature": "temporal_median_db",
        "median": t_median,
        "iqr": t_iqr
    }
])

normalization.to_csv(
    output / "fusion_normalization.csv",
    index=False
)


# ================================================
# 5. Evaluate weighted feature fusion
# ================================================

weights = [0, 0.25, 0.50, 0.75, 1.0]

results = []

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

for alpha in weights:

    combined = (
        alpha * z_h
        + (1 - alpha) * z_t
    )

    metrics = calculate_roc(
        y,
        combined
    )

    prediction = (
        combined >= metrics["threshold"]
    )

    TP = np.sum(y & prediction)
    TN = np.sum(~y & ~prediction)
    FP = np.sum(~y & prediction)
    FN = np.sum(y & ~prediction)

    results.append({
        "Harmonic_weight": alpha,
        "Temporal_weight": 1-alpha,
        "AUC": metrics["AUC"],
        "PD_at_5pct_PFA": metrics["PD"],
        "Actual_PFA": metrics["PFA"],
        "Threshold": metrics["threshold"],
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN
    })

    label = (
        f"H={alpha:.2f}, T={1-alpha:.2f}: "
        f"AUC={metrics['AUC']:.3f}"
    )

    style = "--" if alpha in [0, 1] else "-"

    line, = axes[0].plot(
        metrics["roc_pfa"],
        metrics["roc_pd"],
        linestyle=style,
        linewidth=2,
        label=label
    )

    axes[1].plot(
        metrics["roc_pfa"],
        metrics["roc_pd"],
        color=line.get_color(),
        linestyle=style,
        linewidth=2
    )

    axes[1].scatter(
        metrics["PFA"],
        metrics["PD"],
        color=line.get_color(),
        s=45
    )


# ================================================
# 6. Display ROC results
# ================================================

summary = pd.DataFrame(results)

print("\nFEATURE FUSION BENCHMARK")
print("=" * 100)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

best_auc = summary.loc[
    summary["AUC"].idxmax()
]

best_pd = summary.loc[
    summary["PD_at_5pct_PFA"].idxmax()
]

print("\nBEST CONFIGURATION BY AUC")
print(best_auc.to_string())

print("\nBEST CONFIGURATION AT LOW PFA")
print(best_pd.to_string())

summary.to_csv(
    output / "feature_fusion_metrics.csv",
    index=False
)

for ax in axes:

    ax.plot(
        [0, 1],
        [0, 1],
        "k:"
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
axes[0].set_title("Feature fusion - Full ROC")
axes[0].legend(fontsize=9)

axes[1].set_xlim(0, 0.15)
axes[1].set_ylim(0, 1.02)
axes[1].set_title("Low false-positive region")

fig.tight_layout()

fig.savefig(
    output / "feature_fusion_roc.png",
    dpi=150
)


# ================================================
# 7. Visualize the two-dimensional feature space
# ================================================

fig2, ax = plt.subplots(figsize=(10, 7))

ax.scatter(
    z_h[~y],
    z_t[~y],
    alpha=0.6,
    label="Background"
)

ax.scatter(
    z_h[y],
    z_t[y],
    alpha=0.6,
    label="Drone"
)

# Individual normalized thresholds

h_threshold = (
    harmonic_metrics["threshold"] - h_median
) / h_iqr

t_threshold = (
    temporal_metrics["threshold"] - t_median
) / t_iqr

ax.axvline(
    h_threshold,
    color="red",
    linestyle="--",
    label="Harmonic threshold"
)

ax.axhline(
    t_threshold,
    color="green",
    linestyle="--",
    label="Temporal threshold"
)

# Preserve scatter-plot limits
x_limits = ax.get_xlim()
y_limits = ax.get_ylim()

# Plot best combined boundary at low PFA

alpha = best_pd["Harmonic_weight"]
threshold = best_pd["Threshold"]

if np.isfinite(threshold):

    if 0 < alpha < 1:

        x_line = np.linspace(
            x_limits[0],
            x_limits[1],
            200
        )

        y_line = (
            threshold - alpha * x_line
        ) / (1 - alpha)

        ax.plot(
            x_line,
            y_line,
            color="black",
            linewidth=2,
            label="Best low-PFA boundary"
        )

    elif alpha == 1:

        ax.axvline(
            threshold,
            color="black",
            linewidth=2,
            label="Best low-PFA boundary"
        )

    else:

        ax.axhline(
            threshold,
            color="black",
            linewidth=2,
            label="Best low-PFA boundary"
        )

ax.set_xlim(x_limits)
ax.set_ylim(y_limits)

ax.set_xlabel("Normalized harmonic score")

ax.set_ylabel("Normalized temporal median PSD")

ax.set_title("Two-dimensional feature space")

ax.legend()
ax.grid()

fig2.tight_layout()

fig2.savefig(
    output / "feature_fusion_space.png",
    dpi=150
)

plt.show()