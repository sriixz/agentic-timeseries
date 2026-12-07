
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROUND1 = Path(
    "forecast_results/autonomous_comparison_corrected/"
    "20261203_123650"
)

ROUND2 = Path(
    "forecast_results/autonomous_refined_comparison/"
    "20261206_190520"
)

OUT = Path("plots/autonomous_final_comparison")
OUT.mkdir(parents=True, exist_ok=True)

r1 = pd.read_csv(ROUND1 / "comparison_summary.csv")
r2 = pd.read_csv(ROUND2 / "comparison_summary.csv")

summary = pd.concat([r1, r2], ignore_index=True)

labels = [
    "Manual",
    "Standard\n8 trials",
    "Autonomous\n8 trials",
    "Standard\n16 trials",
    "Autonomous\n16 trials",
]

colors = [
    "#858585",
    "#3976B8",
    "#239B73",
    "#3976B8",
    "#239B73",
]

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 200,
})


def save(fig, name):
    path = OUT / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", path)


# Figure 1: Validation versus evaluation performance.

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

for ax, metric, title in zip(
    axes,
    ["validation_mean_rmse", "test_mean_rmse"],
    ["Validation RMSE", "Retrospective evaluation RMSE"],
):

    bars = ax.bar(
        labels,
        summary[metric],
        color=colors,
        width=0.65,
    )

    bars[3].set_hatch("//")
    bars[4].set_hatch("//")

    ax.bar_label(bars, fmt="%.3f", padding=4)

    ax.set_ylim(0, summary[metric].max() * 1.18)
    ax.set_title(title)
    ax.set_ylabel("Mean RMSE across horizons 1-4")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

fig.suptitle(
    "Additional Hyperparameter Tuning Improves Validation "
    "but Not Evaluation Performance",
    fontsize=15,
)

fig.tight_layout()
save(fig, "validation_vs_evaluation.png")


# Figure 2: Best-so-far validation RMSE.

standard = pd.read_csv(
    ROUND2 / "extended_standard_optuna_trials.csv"
).sort_values("trial")

autonomous = pd.read_csv(
    ROUND2 / "refined_autonomous_optuna_trials.csv"
).sort_values("trial")

fig, ax = plt.subplots(figsize=(11, 6))

for df, label, color in [
    (standard, "Conventional Optuna", "#3976B8"),
    (autonomous, "Autonomous Optuna", "#239B73"),
]:

    scores = df["validation_mean_rmse"].where(
        df["status"].eq("complete"), np.inf
    )

    ax.step(
        df["trial"] + 1,
        scores.cummin(),
        where="post",
        color=color,
        linewidth=2.5,
        label=label,
    )

    ax.scatter(
        df["trial"] + 1,
        scores.cummin(),
        color=color,
        s=25,
    )

ax.axvline(
    8.5,
    color="black",
    linestyle="--",
    alpha=0.6,
    label="Second round begins",
)

ax.set_xticks(range(1, 17))
ax.set_xlabel("Completed trial number")
ax.set_ylabel("Best-so-far validation RMSE")
ax.set_title("Search Performance Across 16 Trials")
ax.set_ylim(bottom=0)
ax.grid(alpha=0.2)
ax.legend(frameon=False)

fig.tight_layout()
save(fig, "best_so_far_validation.png")


# Figure 3: Distribution of validation trial scores.

groups = [
    standard.loc[standard["round"] == 1,
                 "validation_mean_rmse"],
    standard.loc[standard["round"] == 2,
                 "validation_mean_rmse"],
    autonomous.loc[autonomous["round"] == 1,
                   "validation_mean_rmse"],
    autonomous.loc[autonomous["round"] == 2,
                   "validation_mean_rmse"],
]

group_labels = [
    "Standard\nRound 1",
    "Standard\nRound 2",
    "Autonomous\nRound 1",
    "Autonomous\nRound 2",
]

fig, ax = plt.subplots(figsize=(10, 6))

bp = ax.boxplot(
    groups,
    patch_artist=True,
    showmeans=True,
    showfliers=False,
    widths=0.5,
)

for patch, color in zip(
    bp["boxes"],
    ["#3976B8", "#3976B8", "#239B73", "#239B73"],
):
    patch.set_facecolor(color)
    patch.set_alpha(0.35)

for i, scores in enumerate(groups, start=1):
    offsets = np.linspace(-0.09, 0.09, len(scores))
    ax.scatter(
        i + offsets,
        scores,
        color="black",
        s=30,
        alpha=0.75,
        zorder=5,
    )

ax.set_xticks(range(1, 5))
ax.set_xticklabels(group_labels)
ax.set_ylabel("Validation RMSE")
ax.set_title("Validation Score Distribution by Search Round")
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
save(fig, "validation_trial_distribution.png")


# Save combined numerical comparison.

summary.to_csv(
    OUT / "final_comparison_summary.csv",
    index=False,
)

records = []

for name, df in [
    ("Standard", standard),
    ("Autonomous", autonomous),
]:

    for round_number, group in df.groupby("round"):

        scores = group.loc[
            group["status"] == "complete",
            "validation_mean_rmse",
        ]

        records.append({
            "method": name,
            "round": round_number,
            "attempted_trials": len(group),
            "successful_trials": len(scores),
            "mean_validation_rmse": scores.mean(),
            "median_validation_rmse": scores.median(),
            "best_validation_rmse": scores.min(),
            "std_validation_rmse": scores.std(),
        })

trial_summary = pd.DataFrame(records)

trial_summary.to_csv(
    OUT / "trial_distribution_summary.csv",
    index=False,
)

print("\nTRIAL DISTRIBUTION SUMMARY")
print(trial_summary.round(4).to_string(index=False))

print("\nDONE")
