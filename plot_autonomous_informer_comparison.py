
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


DEFAULT_DIR = Path(
    "forecast_results/autonomous_comparison_corrected/"
    "20261203_123650"
)

LABELS = {
    "ManualInformer": "Manual Informer",
    "StandardOptuna": "Standard Optuna",
    "AutonomousOptuna": "Autonomous Optuna",
    "ExtendedStandardOptuna": "Extended Standard Optuna",
    "RefinedAutonomousOptuna": "Refined Autonomous Optuna",
}

COLORS = {
    "ManualInformer": "#858585",
    "StandardOptuna": "#3976B8",
    "AutonomousOptuna": "#239B73",
    "ExtendedStandardOptuna": "#7851A9",
    "RefinedAutonomousOptuna": "#D97706",
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.titlesize": 16,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 200,
})


def save_figure(fig, output_dir, filename):

    path = output_dir / filename

    fig.savefig(
        path,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print("Saved:", path)


def plot_overall_rmse(summary, output_dir):

    methods = summary["method"].tolist()

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        [LABELS.get(m, m) for m in methods],
        summary["test_mean_rmse"],
        color=[COLORS.get(m, "#555555") for m in methods],
        width=0.58,
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=5,
        fontsize=12,
    )

    ax.set_ylabel("Mean RMSE across horizons 1-4")
    ax.set_title(
        "National Influenza Hospitalization Forecasting"
    )

    ax.set_ylim(
        0,
        summary["test_mean_rmse"].max() * 1.2,
    )

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    plt.setp(
        ax.get_xticklabels(),
        rotation=12,
        ha="right",
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "overall_rmse.png",
    )


def plot_horizon_rmse(metrics, output_dir):

    fig, ax = plt.subplots(figsize=(10, 6))

    for method, group in metrics.groupby(
        "method", sort=False
    ):

        group = group.sort_values("horizon")

        ax.plot(
            group["horizon"],
            group["rmse"],
            marker="o",
            markersize=7,
            linewidth=2.5,
            color=COLORS.get(method),
            label=LABELS.get(method, method),
        )

    ax.set_xticks([1, 2, 3, 4])

    ax.set_xlabel("Forecast horizon (weeks)")
    ax.set_ylabel("RMSE")

    ax.set_title(
        "Forecasting Error by Prediction Horizon"
    )

    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "rmse_by_horizon.png",
    )


def plot_trajectories(forecasts, methods, output_dir):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(16, 10),
        sharex=True,
        sharey=True,
    )

    for horizon, ax in zip(
        range(1, 5),
        axes.flat,
    ):

        group = forecasts.loc[
            forecasts["horizon"] == horizon
        ].sort_values("ds")

        ax.plot(
            group["ds"],
            group["y"],
            color="black",
            linewidth=2.8,
            label="Observed",
            zorder=10,
        )

        for method in methods:

            ax.plot(
                group["ds"],
                group[method],
                linewidth=1.8,
                linestyle="--",
                color=COLORS.get(method),
                label=LABELS.get(method, method),
            )

        actual_peak = group.loc[
            group["y"].idxmax()
        ]

        ax.axvline(
            actual_peak["ds"],
            color="black",
            linestyle=":",
            linewidth=1,
            alpha=0.5,
        )

        ax.set_title(
            f"{horizon}-week-ahead forecasts"
        )

        ax.grid(alpha=0.18)

        ax.xaxis.set_major_locator(
            mdates.MonthLocator(interval=2)
        )

        ax.xaxis.set_major_formatter(
            mdates.DateFormatter("%b %Y")
        )

    axes[0, 0].set_ylabel("Hospitalization rate")
    axes[1, 0].set_ylabel("Hospitalization rate")

    axes[1, 0].set_xlabel("Target week")
    axes[1, 1].set_xlabel("Target week")

    handles, labels = (
        axes[0, 0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=min(len(labels), 4),
        frameon=False,
    )

    fig.suptitle(
        "Observed vs Predicted Influenza Hospitalization Rates",
        y=0.99,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.88]
    )

    save_figure(
        fig,
        output_dir,
        "forecast_trajectories.png",
    )


def calculate_peak_metrics(forecasts, methods):

    records = []

    for horizon in range(1, 5):

        group = forecasts.loc[
            forecasts["horizon"] == horizon
        ].sort_values("ds").copy()

        # Use identical target dates for every method.
        group = group.dropna(
            subset=["y"] + methods
        )

        if group.empty:
            raise ValueError(
                f"No common forecasts for horizon {horizon}"
            )

        actual = group.loc[
            group["y"].idxmax()
        ]

        actual_date = actual["ds"]
        actual_value = float(actual["y"])

        for method in methods:

            predicted = group.loc[
                group[method].idxmax()
            ]

            predicted_date = predicted["ds"]

            predicted_value = float(
                predicted[method]
            )

            timing_error = (
                predicted_date - actual_date
            ).days / 7

            magnitude_error = (
                predicted_value - actual_value
            )

            records.append({
                "method": method,
                "horizon": horizon,
                "actual_peak_date": (
                    actual_date.date().isoformat()
                ),
                "predicted_peak_date": (
                    predicted_date.date().isoformat()
                ),
                "actual_peak_rate": actual_value,
                "predicted_peak_rate": predicted_value,
                "signed_timing_error_weeks": timing_error,
                "absolute_timing_error_weeks": abs(
                    timing_error
                ),
                "signed_peak_magnitude_error": magnitude_error,
                "absolute_peak_magnitude_error": abs(
                    magnitude_error
                ),
                "absolute_peak_percentage_error": (
                    abs(magnitude_error)
                    / actual_value * 100
                    if actual_value != 0
                    else np.nan
                ),
                "forecast_at_actual_peak": float(
                    actual[method]
                ),
                "absolute_error_at_actual_peak": abs(
                    float(actual[method]) - actual_value
                ),
                "common_target_weeks": len(group),
            })

    return pd.DataFrame(records)


def plot_peak_errors(peaks, methods, output_dir):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6),
    )

    x = np.arange(4)
    width = 0.75 / len(methods)

    for i, method in enumerate(methods):

        group = peaks.loc[
            peaks["method"] == method
        ].sort_values("horizon")

        offset = (
            i - (len(methods) - 1) / 2
        ) * width

        axes[0].bar(
            x + offset,
            group["absolute_timing_error_weeks"],
            width=width,
            color=COLORS.get(method),
            label=LABELS.get(method, method),
        )

        axes[1].bar(
            x + offset,
            group["absolute_peak_magnitude_error"],
            width=width,
            color=COLORS.get(method),
            label=LABELS.get(method, method),
        )

    axes[0].set_title("Peak timing error")
    axes[0].set_ylabel("Absolute error (weeks)")

    axes[1].set_title("Peak magnitude error")
    axes[1].set_ylabel("Absolute hospitalization-rate error")

    for ax in axes:

        ax.set_xticks(x)
        ax.set_xticklabels([1, 2, 3, 4])

        ax.set_xlabel("Forecast horizon (weeks)")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=len(methods),
        frameon=False,
    )

    fig.suptitle(
        "Epidemic Peak Forecast Accuracy"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.84]
    )

    save_figure(
        fig,
        output_dir,
        "epidemic_peak_errors.png",
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_DIR,
    )

    args = parser.parse_args()

    results_dir = args.results_dir

    output_dir = (
        Path("plots")
        / results_dir.parent.name
        / results_dir.name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = pd.read_csv(
        results_dir / "comparison_summary.csv"
    )

    metrics = pd.read_csv(
        results_dir / "metrics_by_horizon.csv"
    )

    forecasts = pd.read_csv(
        results_dir / "forecast_trajectories.csv",
        parse_dates=["ds", "cutoff"],
    )

    methods = summary["method"].tolist()

    # Confirm that each horizon has one prediction
    # per target date for the national series.
    if forecasts.duplicated(
        ["unique_id", "ds", "horizon"]
    ).any():
        raise ValueError(
            "Duplicate forecast target dates."
        )

    # Verify that horizon matches target minus cutoff.
    expected_horizon = (
        forecasts["ds"] - forecasts["cutoff"]
    ).dt.days / 7

    if not expected_horizon.eq(
        forecasts["horizon"]
    ).all():
        raise ValueError(
            "Forecast horizon alignment mismatch."
        )

    plot_overall_rmse(
        summary,
        output_dir,
    )

    plot_horizon_rmse(
        metrics,
        output_dir,
    )

    plot_trajectories(
        forecasts,
        methods,
        output_dir,
    )

    peaks = calculate_peak_metrics(
        forecasts,
        methods,
    )

    peaks.to_csv(
        output_dir / "peak_metrics.csv",
        index=False,
    )

    plot_peak_errors(
        peaks,
        methods,
        output_dir,
    )

    peak_summary = peaks.groupby(
        "method",
        sort=False,
    ).agg(
        mean_absolute_peak_timing_error_weeks=(
            "absolute_timing_error_weeks",
            "mean",
        ),
        mean_absolute_peak_magnitude_error=(
            "absolute_peak_magnitude_error",
            "mean",
        ),
        mean_absolute_peak_percentage_error=(
            "absolute_peak_percentage_error",
            "mean",
        ),
        mean_absolute_error_at_actual_peak=(
            "absolute_error_at_actual_peak",
            "mean",
        ),
    ).reset_index()

    peak_summary.to_csv(
        output_dir / "peak_summary.csv",
        index=False,
    )

    print("\nPEAK METRICS BY HORIZON")
    print("=" * 75)

    columns = [
        "method",
        "horizon",
        "actual_peak_date",
        "predicted_peak_date",
        "actual_peak_rate",
        "predicted_peak_rate",
        "signed_timing_error_weeks",
        "absolute_peak_magnitude_error",
    ]

    print(
        peaks[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nAGGREGATE PEAK ACCURACY")
    print("=" * 75)

    print(
        peak_summary.round(4).to_string(index=False)
    )

    print("\nAll outputs saved to:")
    print(output_dir.resolve())

    print("\nDONE")


if __name__ == "__main__":
    main()
