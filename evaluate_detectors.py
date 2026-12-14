from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/features.csv")

assert len(df) == 200
assert df["filename"].is_unique

# Ground truth: drone = True, background = False
y = df["label"].to_numpy() == "drone"

assert np.sum(y) == 100
assert np.sum(~y) == 100

# ------------------------------------------------
# Calculate detection metrics
# ------------------------------------------------

def evaluate(y, prediction):

    TP = np.sum(y & prediction)
    TN = np.sum(~y & ~prediction)
    FP = np.sum(~y & prediction)
    FN = np.sum(y & ~prediction)

    PD = TP / (TP + FN)
    PFA = FP / (FP + TN)

    accuracy = (TP + TN) / len(y)

    return {
        "TP": TP,
        "TN": TN,
        "FP": FP,
        "FN": FN,
        "PD": PD,
        "PFA": PFA,
        "accuracy": accuracy
    }


# ------------------------------------------------
# Calculate ROC curve
# ------------------------------------------------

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

        metrics = evaluate(y, prediction)

        pd_values.append(metrics["PD"])
        pfa_values.append(metrics["PFA"])

    pd_values = np.array(pd_values)
    pfa_values = np.array(pfa_values)

    auc = np.trapezoid(pd_values, pfa_values)

    return pfa_values, pd_values, thresholds, auc


# ------------------------------------------------
# Define our detection features
# ------------------------------------------------

features = {
    "Total RMS": df["rms_dbfs"].to_numpy(),
    "Absolute PSD": df["target_db"].to_numpy(),
    "Relative PSD": df["ratio_db"].to_numpy()
}

summary = []

fig, ax = plt.subplots(figsize=(8, 7))

print("\nROC ANALYSIS")
print("=" * 60)

for name, scores in features.items():

    pfa, pd_values, thresholds, auc = calculate_roc(
        y, scores
    )

    # Find maximum detection rate while
    # keeping false-positive rate <= 5%
    valid = np.flatnonzero(pfa <= 0.05)

    best = valid[np.argmax(pd_values[valid])]

    summary.append({
        "Detector": name,
        "AUC": auc,
        "PD_at_max_5pct_PFA": pd_values[best],
        "Actual_PFA": pfa[best],
        "Threshold": thresholds[best]
    })

    ax.plot(
        pfa,
        pd_values,
        linewidth=2,
        label=f"{name}: AUC = {auc:.3f}"
    )

    ax.scatter(
        pfa[best],
        pd_values[best],
        s=60
    )

roc_summary = pd.DataFrame(summary)

print(roc_summary.to_string(index=False))


# ------------------------------------------------
# Evaluate fixed-threshold detectors
# ------------------------------------------------

rms = features["Total RMS"]
absolute = features["Absolute PSD"]
relative = features["Relative PSD"]

rms_threshold = -40
absolute_threshold = -120
relative_threshold = 1

decisions = {
    "RMS only": rms >= rms_threshold,

    "Absolute PSD only":
        absolute >= absolute_threshold,

    "Relative PSD only":
        relative >= relative_threshold,

    "Absolute AND relative":
        (absolute >= absolute_threshold) &
        (relative >= relative_threshold),

    "Absolute OR relative":
        (absolute >= absolute_threshold) |
        (relative >= relative_threshold)
}

fixed_results = []

for name, prediction in decisions.items():

    metrics = evaluate(y, prediction)

    fixed_results.append({
        "Detector": name,
        **metrics
    })

fixed_summary = pd.DataFrame(fixed_results)

print("\nFIXED-THRESHOLD DETECTORS")
print("=" * 60)

print("RMS threshold:", rms_threshold, "dBFS")
print("Absolute threshold:", absolute_threshold, "dB")
print("Relative threshold:", relative_threshold, "dB")

print(fixed_summary.to_string(index=False))


# ------------------------------------------------
# Identify strongest background in target band
# ------------------------------------------------

background = df[df["label"] == "background"]

worst_background = background.loc[
    background["target_db"].idxmax()
]

print("\nSTRONGEST BACKGROUND IN TARGET BAND")
print("=" * 60)
print(worst_background.to_string())


# ------------------------------------------------
# Plot ROC curves
# ------------------------------------------------

ax.plot(
    [0, 1],
    [0, 1],
    "k--",
    label="Chance-level ranking"
)

ax.axvline(
    0.05,
    color="gray",
    linestyle=":",
    label="5% false-positive limit"
)

ax.set_xlabel("False-positive rate")
ax.set_ylabel("Detection rate")
ax.set_title("Acoustic drone detection - ROC comparison")

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)

ax.grid()
ax.legend(loc="lower right")

plt.tight_layout()

# Save experimental results
output = Path("results")
output.mkdir(exist_ok=True)

roc_summary.to_csv(
    output / "baseline_roc_metrics.csv",
    index=False
)

fixed_summary.to_csv(
    output / "baseline_fixed_metrics.csv",
    index=False
)

plt.savefig(
    output / "baseline_roc.png",
    dpi=150
)

plt.show()