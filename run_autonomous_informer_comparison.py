import json
from pathlib import Path
from datetime import datetime

import numpy as np
import optuna
import pandas as pd

import run_agentic_informer as base

from configs.generated_autonomous_informer_config import (
    informer_config as autonomous_config,
)

SEED = 4
OPTUNA_SEED = 2
NUM_TRIALS = 8

VALIDATION_END = pd.Timestamp("2025-03-29")
VALIDATION_WEEKS = 12

OUTPUT_DIR = (
    Path("forecast_results/autonomous_comparison")
    / datetime.now().strftime("%Y%m%d_%H%M%S")
)


def human_config(trial):

    return {
        "input_size": trial.suggest_categorical(
            "input_size", [8, 12, 16, 24]
        ),
        "hidden_size": trial.suggest_categorical(
            "hidden_size", [32, 64, 128]
        ),
        "conv_hidden_size": trial.suggest_categorical(
            "conv_hidden_size", [32, 64, 128]
        ),
        "n_head": trial.suggest_categorical(
            "n_head", [2, 4, 8]
        ),
        "encoder_layers": trial.suggest_int(
            "encoder_layers", 1, 3
        ),
        "decoder_layers": trial.suggest_int(
            "decoder_layers", 1, 2
        ),
        "dropout": trial.suggest_float(
            "dropout", 0.0, 0.2
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate", 5e-5, 5e-3, log=True
        ),
        "max_steps": trial.suggest_categorical(
            "max_steps", [500, 1000]
        ),
        "batch_size": trial.suggest_categorical(
            "batch_size", [16, 32]
        ),
        "random_seed": SEED,
        "scaler_type": "standard",
    }


def tune(name, config_function, validation_df):

    records = []

    def objective(trial):

        params = config_function(trial)
        params["random_seed"] = SEED
        params["scaler_type"] = "standard"

        trial.set_user_attr("full_config", params)

        print(
            f"\n{name}: trial "
            f"{trial.number + 1}/{NUM_TRIALS}",
            flush=True,
        )

        print(json.dumps(params, indent=2), flush=True)

        try:

            score, metrics = base.validation_metrics(
                train_df=validation_df,
                params=params,
            )

            if not np.isfinite(score):
                raise ValueError("Non-finite validation RMSE")

            record = {
                "trial": trial.number,
                "status": "complete",
                "validation_mean_rmse": score,
                "params_json": json.dumps(params),
            }

            for row in metrics.itertuples(index=False):
                record[f"rmse_h{row.horizon}"] = row.rmse

            records.append(record)

            print(
                f"Validation RMSE: {score:.4f}",
                flush=True,
            )

            return score

        except Exception as exc:

            records.append({
                "trial": trial.number,
                "status": "failed",
                "error": repr(exc),
                "params_json": json.dumps(params),
            })

            print(f"Trial failed: {exc!r}", flush=True)

            return float("inf")

        finally:

            pd.DataFrame(records).to_csv(
                OUTPUT_DIR / f"{name}_trials.csv",
                index=False,
            )

    sampler = optuna.samplers.TPESampler(
        seed=OPTUNA_SEED
    )

    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
    )

    study.optimize(
        objective,
        n_trials=NUM_TRIALS,
    )

    if not np.isfinite(study.best_value):
        raise RuntimeError(f"All {name} trials failed.")

    best_params = study.best_trial.user_attrs[
        "full_config"
    ]

    result = {
        "method": name,
        "validation_mean_rmse": float(study.best_value),
        "best_trial": study.best_trial.number,
        "config": best_params,
        "successful_trials": sum(
            r["status"] == "complete"
            for r in records
        ),
    }

    (OUTPUT_DIR / f"{name}_best_config.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("\nBest configuration:")
    print(json.dumps(result, indent=2), flush=True)

    return best_params, float(study.best_value)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    base.VALIDATION_WEEKS = VALIDATION_WEEKS

    model_df, train_df, test_df = base.build_model_data()

    model_df = model_df.sort_values("ds")
    train_df = train_df.sort_values("ds")

    dates = pd.to_datetime(model_df["ds"])

    if not dates.diff().dropna().dt.days.eq(7).all():
        raise ValueError("Non-consecutive weekly data.")

    validation_df = train_df.loc[
        train_df["ds"] <= VALIDATION_END
    ].copy()

    validation_dates = (
        validation_df["ds"]
        .sort_values()
        .tail(VALIDATION_WEEKS)
    )

    if len(validation_df) < 60:
        raise ValueError("Insufficient validation history.")

    print("\nAutonomous Informer Comparison")
    print("=" * 60)

    print("Output directory:", OUTPUT_DIR)
    print("Training observations:", len(train_df))
    print("Validation observations available:", len(validation_df))
    print("Validation start:", validation_dates.min())
    print("Validation end:", validation_dates.max())
    print("Test start:", test_df["ds"].min())
    print("Test end:", test_df["ds"].max())
    print("Trials per search:", NUM_TRIALS)

    manual_params = base.MANUAL_CONFIG.copy()
    manual_params["random_seed"] = SEED

    (OUTPUT_DIR / "experiment_settings.json").write_text(
        json.dumps({
            "location": "US",
            "horizon": 4,
            "validation_start": str(validation_dates.min()),
            "validation_end": str(validation_dates.max()),
            "training_end": str(train_df["ds"].max()),
            "test_start": str(test_df["ds"].min()),
            "test_end": str(test_df["ds"].max()),
            "trials_per_search": NUM_TRIALS,
            "model_seed": SEED,
            "optuna_seed": OPTUNA_SEED,
            "objective": "mean RMSE across horizons 1-4",
            "manual_config": manual_params,
        }, indent=2),
        encoding="utf-8",
    )

    manual_score, _ = base.validation_metrics(
        train_df=validation_df,
        params=manual_params,
    )

    print(
        f"\nManual validation RMSE: {manual_score:.4f}",
        flush=True,
    )

    human_params, human_score = tune(
        "standard_optuna",
        human_config,
        validation_df,
    )

    auto_params, auto_score = tune(
        "autonomous_optuna",
        autonomous_config,
        validation_df,
    )

    configurations = [
        ("ManualInformer", manual_params, manual_score),
        ("StandardOptuna", human_params, human_score),
        ("AutonomousOptuna", auto_params, auto_score),
    ]

    summary = []
    all_metrics = []
    combined_forecasts = None

    for name, params, validation_score in configurations:

        print(f"\nEvaluating {name}", flush=True)

        forecasts, metrics = base.evaluate_config(
            model_df=model_df,
            test_df=test_df,
            params=params,
            alias=name,
        )

        metrics["method"] = name
        all_metrics.append(metrics)

        forecasts.to_csv(
            OUTPUT_DIR / f"{name}_forecasts.csv",
            index=False,
        )

        keys = ["unique_id", "ds", "cutoff"]

        if combined_forecasts is None:

            combined_forecasts = forecasts[
                keys + ["y", "horizon", name]
            ].copy()

        else:

            combined_forecasts = combined_forecasts.merge(
                forecasts[keys + [name]],
                on=keys,
                how="inner",
                validate="one_to_one",
            )

        summary.append({
            "method": name,
            "validation_mean_rmse": validation_score,
            "test_mean_rmse": metrics["rmse"].mean(),
            "test_mean_mae": metrics["mae"].mean(),
        })

        pd.DataFrame(summary).to_csv(
            OUTPUT_DIR / "comparison_summary.csv",
            index=False,
        )

        pd.concat(
            all_metrics,
            ignore_index=True,
        ).to_csv(
            OUTPUT_DIR / "metrics_by_horizon.csv",
            index=False,
        )

    combined_forecasts.to_csv(
        OUTPUT_DIR / "forecast_trajectories.csv",
        index=False,
    )

    summary_df = pd.DataFrame(summary)

    manual_rmse = summary_df.loc[
        summary_df["method"] == "ManualInformer",
        "test_mean_rmse",
    ].iloc[0]

    summary_df["improvement_vs_manual_pct"] = (
        (manual_rmse - summary_df["test_mean_rmse"])
        / manual_rmse * 100
    )

    summary_df.to_csv(
        OUTPUT_DIR / "comparison_summary.csv",
        index=False,
    )

    print("\nFINAL COMPARISON")
    print("=" * 60)
    print(summary_df.to_string(index=False))

    print(f"\nResults saved to: {OUTPUT_DIR}")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
