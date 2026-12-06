import gc
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch

import run_agentic_informer as base
import run_autonomous_informer_comparison as original

from informer_attention_patch import apply_patch

from configs.generated_autonomous_refined_config import (
    informer_config as refined_config,
)


SEED = 4
OPTUNA_SEED = 2
ADDITIONAL_TRIALS = 8

PREVIOUS_DIR = Path(
    "forecast_results/autonomous_comparison_corrected/"
    "20261203_123650"
)

OUTPUT_DIR = (
    Path("forecast_results/autonomous_refined_comparison")
    / datetime.now().strftime("%Y%m%d_%H%M%S")
)


# ============================================================
# Load previous validation trials
# ============================================================

def load_previous_trials(method):

    df = pd.read_csv(
        PREVIOUS_DIR / f"{method}_trials.csv"
    )

    if len(df) != 8:
        raise ValueError("Expected eight previous trials.")

    if not df["status"].eq("complete").all():
        raise ValueError("Previous trials must be complete.")

    records = df.to_dict("records")

    for record in records:
        record["round"] = 1

    return records


# ============================================================
# Reconstruct conventional Optuna study
# ============================================================

def reconstruct_standard_study(records):

    sampler = optuna.samplers.TPESampler(
        seed=OPTUNA_SEED
    )

    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
    )

    for record in records:

        trial = study.ask()

        generated = original.human_config(trial)

        previous = json.loads(
            record["params_json"]
        )

        # Replay the original sampled configurations.
        # Verify before attaching historical scores.
        for key, value in previous.items():

            if isinstance(value, float):

                matches = np.isclose(
                    generated[key],
                    value,
                    rtol=1e-10,
                    atol=1e-14,
                )

            else:
                matches = generated[key] == value

            if not matches:
                raise ValueError(
                    f"Trial replay mismatch: "
                    f"{trial.number}, {key}"
                )

        trial.set_user_attr(
            "full_config", previous
        )

        study.tell(
            trial,
            float(record["validation_mean_rmse"]),
        )

        print(
            f"Replayed standard trial {trial.number}: "
            f"{record['validation_mean_rmse']:.4f}",
            flush=True,
        )

    return study


# ============================================================
# Additional validation trials
# ============================================================

def extend_search(
    name,
    study,
    config_function,
    previous_records,
    validation_df,
    trial_offset=0,
):

    records = list(previous_records)

    def objective(trial):

        params = config_function(trial)

        params["random_seed"] = SEED
        params["scaler_type"] = "standard"

        trial_number = trial.number + trial_offset

        trial.set_user_attr(
            "full_config", params
        )

        print(
            f"\n{name}: trial {trial_number + 1}/16",
            flush=True,
        )

        print(
            json.dumps(params, indent=2),
            flush=True,
        )

        try:

            score, metrics = base.validation_metrics(
                train_df=validation_df,
                params=params,
            )

            if not np.isfinite(score):
                raise ValueError(
                    "Non-finite validation RMSE"
                )

            record = {
                "trial": trial_number,
                "round": 2,
                "status": "complete",
                "validation_mean_rmse": float(score),
                "params_json": json.dumps(params),
            }

            for row in metrics.itertuples(index=False):
                record[f"rmse_h{row.horizon}"] = row.rmse

            records.append(record)

            print(
                f"Validation RMSE: {score:.4f}",
                flush=True,
            )

            return float(score)

        except Exception as exc:

            records.append({
                "trial": trial_number,
                "round": 2,
                "status": "failed",
                "error": repr(exc),
                "params_json": json.dumps(params),
            })

            print(
                f"Trial failed: {exc!r}",
                flush=True,
            )

            return float("inf")

        finally:

            pd.DataFrame(records).to_csv(
                OUTPUT_DIR / f"{name}_trials.csv",
                index=False,
            )

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    study.optimize(
        objective,
        n_trials=ADDITIONAL_TRIALS,
    )

    successful = [
        record
        for record in records
        if record["status"] == "complete"
    ]

    best = min(
        successful,
        key=lambda r: r["validation_mean_rmse"],
    )

    best_round1 = min(
        r["validation_mean_rmse"]
        for r in successful
        if r["round"] == 1
    )

    round2_scores = [
        r["validation_mean_rmse"]
        for r in successful
        if r["round"] == 2
    ]

    result = {
        "method": name,
        "total_attempted_trials": len(records),
        "successful_trials": len(successful),
        "best_trial": int(best["trial"]),
        "best_round": int(best["round"]),
        "round1_best_validation_rmse": float(
            best_round1
        ),
        "round2_best_validation_rmse": (
            float(min(round2_scores))
            if round2_scores else None
        ),
        "validation_mean_rmse": float(
            best["validation_mean_rmse"]
        ),
        "config": json.loads(best["params_json"]),
    }

    (
        OUTPUT_DIR / f"{name}_best_config.json"
    ).write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(
        "\nBest configuration across both rounds:",
        flush=True,
    )

    print(
        json.dumps(result, indent=2),
        flush=True,
    )

    return result


# ============================================================
# Main experiment
# ============================================================

def main():

    apply_patch()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    base.VALIDATION_WEEKS = (
        original.VALIDATION_WEEKS
    )

    model_df, train_df, test_df = (
        base.build_model_data()
    )

    model_df = model_df.sort_values("ds")
    train_df = train_df.sort_values("ds")

    dates = pd.to_datetime(model_df["ds"])

    if not dates.diff().dropna().dt.days.eq(7).all():
        raise ValueError(
            "Non-consecutive weekly data."
        )

    validation_df = train_df.loc[
        train_df["ds"] <= original.VALIDATION_END
    ].copy()

    if len(validation_df) < 60:
        raise ValueError(
            "Insufficient validation history."
        )

    print(
        "\nExtended Autonomous Informer Comparison",
        flush=True,
    )

    print("Output directory:", OUTPUT_DIR)
    print("Validation observations:", len(validation_df))
    print("Validation end:", validation_df["ds"].max())
    print("Test start:", test_df["ds"].min())
    print("Test end:", test_df["ds"].max())

    (
        OUTPUT_DIR / "experiment_settings.json"
    ).write_text(
        json.dumps({
            "previous_results": str(PREVIOUS_DIR),
            "previous_trials_per_method": 8,
            "additional_trials_per_method": 8,
            "total_trials_per_method": 16,
            "model_seed": SEED,
            "optuna_seed": OPTUNA_SEED,
            "attention_patch": True,
            "validation_end": str(
                original.VALIDATION_END
            ),
            "validation_weeks": (
                original.VALIDATION_WEEKS
            ),
            "selection_objective": (
                "Mean validation RMSE across horizons 1-4"
            ),
            "standard_study": (
                "Replay eight previous trials and "
                "continue with eight additional trials"
            ),
            "autonomous_study": (
                "Eight new trials in LLM-refined space; "
                "select best across both rounds"
            ),
        }, indent=2),
        encoding="utf-8",
    )

    # Extended conventional Optuna.
    standard_records = load_previous_trials(
        "standard_optuna"
    )

    standard_study = reconstruct_standard_study(
        standard_records
    )

    standard_result = extend_search(
        name="extended_standard_optuna",
        study=standard_study,
        config_function=original.human_config,
        previous_records=standard_records,
        validation_df=validation_df,
    )

    # Autonomous LLM refinement.
    autonomous_records = load_previous_trials(
        "autonomous_optuna"
    )

    refined_study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(
            seed=OPTUNA_SEED
        ),
    )

    autonomous_result = extend_search(
        name="refined_autonomous_optuna",
        study=refined_study,
        config_function=refined_config,
        previous_records=autonomous_records,
        validation_df=validation_df,
        trial_offset=8,
    )

    configurations = [
        (
            "ExtendedStandardOptuna",
            standard_result,
        ),
        (
            "RefinedAutonomousOptuna",
            autonomous_result,
        ),
    ]

    summary = []
    all_metrics = []
    combined_forecasts = None

    for name, result in configurations:

        print(
            f"\nEvaluating {name}",
            flush=True,
        )

        forecasts, metrics = base.evaluate_config(
            model_df=model_df,
            test_df=test_df,
            params=result["config"],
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

            combined_forecasts = (
                combined_forecasts.merge(
                    forecasts[keys + [name]],
                    on=keys,
                    how="inner",
                    validate="one_to_one",
                )
            )

        summary.append({
            "method": name,
            "validation_mean_rmse": (
                result["validation_mean_rmse"]
            ),
            "test_mean_rmse": metrics["rmse"].mean(),
            "test_mean_mae": metrics["mae"].mean(),
            "best_round": result["best_round"],
            "best_trial": result["best_trial"],
            "successful_trials": (
                result["successful_trials"]
            ),
            "total_attempted_trials": (
                result["total_attempted_trials"]
            ),
        })

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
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

    print("\nFINAL COMPARISON")
    print("=" * 60)

    print(
        summary_df.to_string(index=False),
        flush=True,
    )

    print(f"\nResults saved to: {OUTPUT_DIR}")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
