
import json
import math
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from informer_config_agent import (
    validate_search_spec,
    search_expression,
)

load_dotenv()

MODEL = "gpt-5.4-mini"
TRAIN_END = pd.Timestamp("2025-09-30")
LOCATION = "US"
HORIZON = 4
NUM_TRIALS = 8
RANDOM_SEED = 4

OUTPUT_DIR = Path("configs")

JSON_PATH = OUTPUT_DIR / "generated_autonomous_informer_experiment.json"
PYTHON_PATH = OUTPUT_DIR / "generated_autonomous_informer_config.py"
PROFILE_PATH = OUTPUT_DIR / "autonomous_informer_data_profile.json"
PROMPT_PATH = OUTPUT_DIR / "autonomous_informer_prompt.txt"

# Parameter names only: no default search ranges.
SEARCH_PARAMETERS = [
    "input_size",
    "hidden_size",
    "conv_hidden_size",
    "n_head",
    "encoder_layers",
    "decoder_layers",
    "dropout",
    "learning_rate",
    "max_steps",
    "batch_size",
]

FIXED_PARAMETERS = {
    "random_seed": RANDOM_SEED,
    "scaler_type": "standard",
}


# ============================================================
# Training-only data
# ============================================================

def load_training_data():

    hospital = pd.read_csv(
        "data/target-hospital-admissions.csv",
        dtype={"location": str},
    )

    ed = pd.read_csv(
        "data/target-ed-visits-prop.csv",
        dtype={"location": str},
    )

    hospital["date"] = pd.to_datetime(hospital["date"])
    ed["date"] = pd.to_datetime(ed["date"])

    hospital = hospital.loc[
        (hospital["location"].str.strip() == LOCATION)
        & (hospital["date"] <= TRAIN_END),
        ["date", "weekly_rate"],
    ]

    ed = ed.loc[
        (ed["location"].str.strip() == LOCATION)
        & (ed["date"] <= TRAIN_END),
        ["date", "value"],
    ].rename(columns={"value": "ed_visits_prop"})

    hospital = (
        hospital.dropna()
        .sort_values("date")
        .drop_duplicates("date", keep="last")
    )

    ed = (
        ed.sort_values("date")
        .drop_duplicates("date", keep="last")
    )

    merged = hospital.merge(
        ed,
        on="date",
        how="inner",
        validate="one_to_one",
    ).sort_values("date")

    if merged.empty:
        raise ValueError("No overlapping training data.")

    if merged["ed_visits_prop"].isna().any():
        raise ValueError("Missing ED values in training data.")

    gaps = merged["date"].diff().dropna().dt.days

    if not gaps.eq(7).all():
        raise ValueError(
            "Non-weekly gaps detected. "
            "Verify calendar alignment before applying ED lag."
        )

    merged["ed_visits_lag4"] = (
        merged["ed_visits_prop"].shift(4)
    )

    merged = (
        merged.dropna()
        .reset_index(drop=True)
    )

    if merged.empty:
        raise ValueError("Empty training data after ED lag.")

    return merged


# ============================================================
# Dataset characterization
# ============================================================

def safe_number(value):

    value = float(value)

    if not math.isfinite(value):
        return None

    return round(value, 6)


def summarize_series(series):

    return {
        "mean": safe_number(series.mean()),
        "std": safe_number(series.std()),
        "min": safe_number(series.min()),
        "max": safe_number(series.max()),
        "median": safe_number(series.median()),
        "q25": safe_number(series.quantile(0.25)),
        "q75": safe_number(series.quantile(0.75)),
    }


def build_data_profile(df):

    y = df["weekly_rate"]

    peak_rows = []

    seasons = df["date"].dt.year.where(
        df["date"].dt.month >= 7,
        df["date"].dt.year - 1,
    )

    for season, group in df.groupby(seasons):

        peak = group.loc[
            group["weekly_rate"].idxmax()
        ]

        peak_rows.append({
            "season": f"{season}-{season + 1}",
            "observations": len(group),
            "peak_date": str(peak["date"].date()),
            "peak_rate": safe_number(
                peak["weekly_rate"]
            ),
        })

    return {
        "location": LOCATION,
        "target": "weekly influenza hospitalization rate",
        "frequency": "weekly",
        "first_observation": str(
            df["date"].min().date()
        ),
        "last_observation": str(
            df["date"].max().date()
        ),
        "number_of_observations": len(df),
        "forecast_horizon": HORIZON,
        "target_statistics": summarize_series(y),
        "weekly_change_statistics": summarize_series(
            y.diff().dropna()
        ),
        "target_autocorrelation": {
            str(lag): safe_number(y.autocorr(lag))
            for lag in [1, 2, 4, 8, 12, 26, 52]
            if len(y) > lag + 1
        },
        "ed_feature": {
            "description": (
                "ED visit proportion lagged by four weeks"
            ),
            "statistics": summarize_series(
                df["ed_visits_lag4"]
            ),
            "correlation_with_target": safe_number(
                y.corr(df["ed_visits_lag4"])
            ),
        },
        "observed_seasonal_peaks": peak_rows,
    }


# ============================================================
# Curated literature context
# Only sources published before the evaluation season.
# ============================================================

LITERATURE = [
    {
        "id": "L1",
        "title": (
            "Evaluation of FluSight influenza forecasting "
            "in the 2021-22 and 2022-23 seasons with a new "
            "target laboratory-confirmed influenza "
            "hospitalizations"
        ),
        "year": 2024,
        "url": (
            "https://doi.org/10.1038/"
            "s41467-024-50601-9"
        ),
        "summary": (
            "Evaluates national and jurisdiction-specific "
            "weekly influenza hospitalization forecasts "
            "at one-to-four-week horizons. Influenza "
            "epidemic timing and intensity can differ "
            "between seasons. Forecasting accuracy "
            "can deteriorate at longer horizons."
        ),
    },
    {
        "id": "L2",
        "title": (
            "Informer: Beyond Efficient Transformer "
            "for Long Sequence Time-Series Forecasting"
        ),
        "year": 2021,
        "url": "https://arxiv.org/abs/2012.07436",
        "summary": (
            "Introduces ProbSparse self-attention and "
            "attention distillation for efficient temporal "
            "dependency modeling. Its architecture was "
            "designed for long-sequence forecasting. "
            "This does not establish optimal numerical "
            "hyperparameters for short influenza series."
        ),
    },
]


# ============================================================
# Autonomous agent prompt
# ============================================================

def build_prompt(profile):

    return f"""
You are a time-series modeling research agent.

Your task is to independently design a hyperparameter
search space for a NeuralForecast Informer model used
to forecast weekly US influenza hospitalization rates.

The model forecasts one through four weeks ahead.

It uses hospitalization history and a four-week-lagged
ED visit proportion feature.

The training loss is MAE. Configuration selection will
use mean validation RMSE across forecast horizons.

You have eight Optuna trials.

No predefined candidate hyperparameter ranges are
provided. You must propose the numerical values or
ranges yourself.

Use the supplied training-data characteristics and
literature context to formulate your recommendations.

TRAINING DATA PROFILE:

{json.dumps(profile, indent=2)}

LITERATURE CONTEXT:

{json.dumps(LITERATURE, indent=2)}

REQUIRED SEARCH PARAMETERS:

{json.dumps(SEARCH_PARAMETERS, indent=2)}

FIXED EXPERIMENT CONTROLS:

{json.dumps(FIXED_PARAMETERS, indent=2)}

Choose your own values and ranges for every required
search parameter.

Allowed specification formats:

{{"method": "fixed", "value": VALUE}}

{{"method": "suggest_categorical", "values": [VALUES]}}

{{"method": "suggest_int", "low": LOW, "high": HIGH}}

{{"method": "suggest_float", "low": LOW,
  "high": HIGH, "log": BOOLEAN}}

Rules:

1. The forecasting model must remain Informer.

2. Do not alter the target, forecast horizon,
   training cutoff, or evaluation protocol.

3. Independently propose numerical search ranges
   or candidate values.

4. Keep the search manageable for eight trials.
   Fix parameters when searching them is unlikely
   to be worthwhile.

5. Every candidate hidden_size must be divisible
   by every candidate n_head.

6. Use valid positive integer architecture and
   training-size parameters, valid dropout values,
   and positive learning rates.

7. The input window must leave sufficient training
   observations to learn the forecasting task.

8. Explain every parameter choice using dataset
   characteristics, modeling principles, or the
   supplied literature.

9. Distinguish literature-supported observations
   from your own proposed modeling hypotheses.
   Do not claim the cited literature establishes
   particular numeric ranges unless it actually does.

10. Do not invent citations or empirical results.

11. Do not claim the configuration will improve
    forecasting performance before evaluation.

Return valid JSON only, containing exactly:

{{
  "search_space": {{
    "parameter_name": {{...}}
  }},
  "parameter_rationale": {{
    "parameter_name": "Explanation"
  }},
  "data_interpretation": "Interpretation of training data",
  "overall_strategy": "Overall search strategy",
  "limitations": ["Limitations and assumptions"],
  "literature_used": ["L1", "L2"]
}}

Include every required search parameter exactly once
in search_space and parameter_rationale.
""".strip()


# ============================================================
# Deterministic validation
# ============================================================

def possible_values(spec):

    method = spec["method"]

    if method == "fixed":
        return [spec["value"]]

    if method == "suggest_categorical":
        return spec["values"]

    if method == "suggest_int":
        if spec["high"] - spec["low"] > 10000:
            raise ValueError("Integer search range too large.")

        return list(
            range(spec["low"], spec["high"] + 1)
        )

    if method == "suggest_float":
        return [spec["low"], spec["high"]]

    raise ValueError("Unsupported method.")


def validate_config(config, profile):

    required_keys = {
        "search_space",
        "parameter_rationale",
        "data_interpretation",
        "overall_strategy",
        "limitations",
        "literature_used",
    }

    if set(config) != required_keys:
        raise ValueError("Incorrect output schema.")

    search = config["search_space"]
    rationale = config["parameter_rationale"]

    if set(search) != set(SEARCH_PARAMETERS):
        raise ValueError("Incorrect search parameters.")

    if set(rationale) != set(SEARCH_PARAMETERS):
        raise ValueError("Missing parameter rationale.")

    if not all(
        isinstance(value, str) and value.strip()
        for value in rationale.values()
    ):
        raise ValueError("Empty or invalid rationale.")

    if not set(config["literature_used"]).issubset(
        {"L1", "L2"}
    ):
        raise ValueError("Unknown literature reference.")

    for name, spec in search.items():
        validate_search_spec(name, spec)

    integer_parameters = set(SEARCH_PARAMETERS) - {
        "dropout",
        "learning_rate",
    }

    for name in integer_parameters:

        if search[name]["method"] == "suggest_float":
            raise ValueError(
                f"{name} cannot use a float search."
            )

        values = possible_values(search[name])

        if not all(
            type(v) is int and v > 0
            for v in values
        ):
            raise ValueError(
                f"Invalid integer values for {name}."
            )

    for name in ["dropout", "learning_rate"]:

        values = possible_values(search[name])

        if not all(
            type(v) in (int, float)
            and math.isfinite(v)
            for v in values
        ):
            raise ValueError(
                f"Invalid numeric values for {name}."
            )

    if not all(
        0 <= v < 1
        for v in possible_values(search["dropout"])
    ):
        raise ValueError("Invalid dropout.")

    if not all(
        0 < v <= 1
        for v in possible_values(search["learning_rate"])
    ):
        raise ValueError("Invalid learning rate.")

    for hidden in possible_values(search["hidden_size"]):
        for heads in possible_values(search["n_head"]):

            if hidden % heads != 0:
                raise ValueError(
                    "hidden_size must be divisible by n_head."
                )

    # Broad resource ceilings, not proposed search ranges.
    limits = {
        "input_size": (
            profile["number_of_observations"] - 12 - HORIZON
        ),
        "hidden_size": 512,
        "conv_hidden_size": 1024,
        "n_head": 32,
        "encoder_layers": 6,
        "decoder_layers": 6,
        "max_steps": 3000,
        "batch_size": 128,
    }

    for name, limit in limits.items():

        if max(possible_values(search[name])) > limit:
            raise ValueError(
                f"{name} exceeds resource limit {limit}."
            )


# ============================================================
# Generate and save configuration
# ============================================================

def render_python_config(config):

    lines = [
        '"""Autonomous agent-generated Informer config."""',
        "",
        "",
        "def informer_config(trial):",
        "    return {",
    ]

    for name, spec in config["search_space"].items():

        expression = search_expression(name, spec)

        lines.append(
            f"        {name!r}: {expression},"
        )

    for name, value in FIXED_PARAMETERS.items():

        lines.append(
            f"        {name!r}: {value!r},"
        )

    lines.extend(["    }", ""])

    return "\n".join(lines)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_training_data()
    profile = build_data_profile(df)

    PROFILE_PATH.write_text(
        json.dumps(profile, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    prompt = build_prompt(profile)

    PROMPT_PATH.write_text(
        prompt,
        encoding="utf-8",
    )

    print("Training data profile:")
    print(json.dumps(profile, indent=2))

    print("\nRequesting autonomous configuration...")

    client = OpenAI()

    response = client.responses.create(
        model=MODEL,
        input=prompt,
        text={
            "format": {
                "type": "json_object"
            }
        },
    )

    raw_text = response.output_text.strip()

    raw_path = (
        OUTPUT_DIR / "autonomous_informer_raw_response.json"
    )

    raw_path.write_text(
        raw_text,
        encoding="utf-8",
    )

    config = json.loads(raw_text)

    validate_config(config, profile)

    output = {
        "agent_model": MODEL,
        "response_id": response.id,
        "experiment": {
            "model": "Informer",
            "location": LOCATION,
            "target": "weekly_rate",
            "train_end": str(TRAIN_END.date()),
            "horizon": HORIZON,
            "num_trials": NUM_TRIALS,
            "use_ed": True,
        },
        "training_data_profile": profile,
        "literature": LITERATURE,
        "fixed_parameters": FIXED_PARAMETERS,
        **config,
    }

    JSON_PATH.write_text(
        json.dumps(output, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    PYTHON_PATH.write_text(
        render_python_config(config),
        encoding="utf-8",
    )

    print("\nAUTONOMOUS SEARCH SPACE")
    print("=======================")

    print(
        json.dumps(
            config["search_space"],
            indent=2,
        )
    )

    print("\nPARAMETER RATIONALE")
    print("===================")

    for name, explanation in (
        config["parameter_rationale"].items()
    ):
        print(f"\n{name}:")
        print(explanation)

    print("\nOVERALL STRATEGY")
    print(config["overall_strategy"])

    print(f"\nSaved: {JSON_PATH}")
    print(f"Saved: {PYTHON_PATH}")
    print(f"Saved: {PROFILE_PATH}")
    print(f"Saved: {PROMPT_PATH}")

    print("\nDONE")


if __name__ == "__main__":
    main()
