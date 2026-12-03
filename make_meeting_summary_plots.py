from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


STATE_CV_PATH = Path(
    "forecast_results/state_cv/agentic_informer_state_cv_manual_comparison.csv"
)

ED_NOED_PATH = Path(
    "forecast_results/weekly_attention_ed_vs_noed_summary.csv"
)

ATTN_PERF_PATH = Path(
    "forecast_results/informer_ed_attention_vs_absolute_performance.csv"
)

OUTPUT_DIR = Path("plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_state_cv_plot():
    df = pd.read_csv(STATE_CV_PATH)

    manual_mean = df["mean_rmse_manual"].mean()
    agent_mean = df["mean_rmse_agent"].mean()
    better_count = (df["mean_rmse_agent"] < df["mean_rmse_manual"]).sum()
    total_states = len(df)

    improvement_pct = (
        (manual_mean - agent_mean) / manual_mean * 100
        if manual_mean != 0
        else 0.0
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(
        ["Manual Informer", "Agentic Informer"],
        [manual_mean, agent_mean],
    )

    ax.set_ylabel("Mean RMSE across states")
    ax.set_title("State-CV: Manual vs Agentic Informer")

    ax.text(
        0.5,
        max(manual_mean, agent_mean) * 0.95,
        (
            f"Agent improvement: {improvement_pct:.1f}%\n"
            f"Agent lower RMSE in {better_count}/{total_states} states"
        ),
        ha="center",
        va="top",
    )

    for i, value in enumerate([manual_mean, agent_mean]):
        ax.text(
            i,
            value + 0.03,
            f"{value:.4f}",
            ha="center",
            va="bottom",
        )

    fig.tight_layout()

    out_path = OUTPUT_DIR / "meeting_state_cv_manual_vs_agentic.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_path}")


def save_ed_vs_noed_attention_plot():
    df = pd.read_csv(ED_NOED_PATH)

    ed_recent = df["ed_mean_recent_4w_attention"].mean()
    noed_recent = df["noed_mean_recent_4w_attention"].mean()

    ed_med_lag = df["ed_median_max_attention_lag"].median()
    noed_med_lag = df["noed_median_max_attention_lag"].median()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(
        ["Informer + ED", "Informer (No ED)"],
        [ed_recent, noed_recent],
    )

    ax.set_ylabel("Mean attention on most recent 4 weeks")
    ax.set_title("Recent-4-Week Attention: ED vs No-ED")

    ymax = max(ed_recent, noed_recent)
    ax.text(
        0,
        ed_recent + ymax * 0.03,
        f"{ed_recent:.4f}\nmedian max lag = {ed_med_lag:.1f}",
        ha="center",
        va="bottom",
    )
    ax.text(
        1,
        noed_recent + ymax * 0.03,
        f"{noed_recent:.4f}\nmedian max lag = {noed_med_lag:.1f}",
        ha="center",
        va="bottom",
    )

    fig.tight_layout()

    out_path = OUTPUT_DIR / "meeting_ed_vs_noed_attention.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_path}")


def save_attention_vs_performance_plot():
    df = pd.read_csv(ATTN_PERF_PATH)

    x = df["mean_recent_4w_attention"]
    y = df["mean_ed_rmse"]

    spearman_val = x.corr(y, method="spearman")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(x, y)

    ax.set_xlabel("Mean recent-4-week attention")
    ax.set_ylabel("Mean Informer+ED RMSE")
    ax.set_title("Attention vs Absolute Forecast Performance")

    ax.text(
        0.03,
        0.97,
        f"Spearman ρ = {spearman_val:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
    )

    # Label a few notable states:
    low_rmse = df.nsmallest(5, "mean_ed_rmse")
    high_rmse = df.nlargest(5, "mean_ed_rmse")
    label_df = pd.concat([low_rmse, high_rmse]).drop_duplicates("location_name")

    for _, row in label_df.iterrows():
        ax.text(
            row["mean_recent_4w_attention"],
            row["mean_ed_rmse"],
            row["location_name"],
            fontsize=8,
        )

    fig.tight_layout()

    out_path = OUTPUT_DIR / "meeting_attention_vs_performance.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_path}")


def main():
    save_state_cv_plot()
    save_ed_vs_noed_attention_plot()
    save_attention_vs_performance_plot()

    print("\nDONE")


if __name__ == "__main__":
    main()