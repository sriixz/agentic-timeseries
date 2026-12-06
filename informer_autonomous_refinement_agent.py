
import json
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from informer_autonomous_config_agent import (
    MODEL,
    SEARCH_PARAMETERS,
    FIXED_PARAMETERS,
    validate_config,
    render_python_config,
)

load_dotenv()

CONFIG_DIR = Path("configs")

INITIAL_CONFIG_PATH = (
    CONFIG_DIR
    / "generated_autonomous_informer_experiment.json"
)

VALIDATION_TRIALS_PATH = Path(
    "forecast_results/autonomous_comparison_corrected/"
    "20261203_123650/autonomous_optuna_trials.csv"
)

OUTPUT_JSON = (
    CONFIG_DIR
    / "generated_autonomous_refined_experiment.json"
)

OUTPUT_PYTHON = (
    CONFIG_DIR
    / "generated_autonomous_refined_config.py"
)

PROMPT_PATH = (
    CONFIG_DIR
    / "autonomous_refinement_prompt.txt"
)

RAW_RESPONSE_PATH = (
    CONFIG_DIR
    / "autonomous_refinement_raw_response.json"
)


# ============================================================
# Load validation feedback only
# ============================================================

def load_validation_history():

    df = pd.read_csv(VALIDATION_TRIALS_PATH)

    required_columns = [
        "trial",
        "status",
        "validation_mean_rmse",
        "params_json",
        "rmse_h1",
        "rmse_h2",
        "rmse_h3",
        "rmse_h4",
    ]

    df = df[required_columns].copy()

    records = []

    for row in df.itertuples(index=False):

        record = {
            "trial": int(row.trial),
            "status": row.status,
            "parameters": json.loads(row.params_json),
        }

        if row.status == "complete":

            record["validation_mean_rmse"] = float(
                row.validation_mean_rmse
            )

            record["validation_rmse_by_horizon"] = {
                "h1": float(row.rmse_h1),
                "h2": float(row.rmse_h2),
                "h3": float(row.rmse_h3),
                "h4": float(row.rmse_h4),
            }

        records.append(record)

    return records


# ============================================================
# Reflective refinement prompt
# ============================================================

def build_prompt(initial, history):

    profile = initial["training_data_profile"]

    return f"""
You are an autonomous time-series modeling research agent.

You previously designed an Informer hyperparameter search
space for weekly US influenza hospitalization forecasting.

The forecasting model uses hospitalization history and
a four-week-lagged ED visit proportion feature.

The forecast horizon is one through four weeks.

Your initial search space has now been evaluated using
eight Optuna trials.

Your task is to interpret the validation feedback and
independently propose a refined search space for eight
additional trials.

TRAINING DATA CHARACTERISTICS:

{json.dumps(profile, indent=2)}

LITERATURE CONTEXT:

{json.dumps(initial["literature"], indent=2)}

INITIAL SEARCH SPACE:

{json.dumps(initial["search_space"], indent=2)}

INITIAL PARAMETER RATIONALE:

{json.dumps(initial["parameter_rationale"], indent=2)}

INITIAL OVERALL STRATEGY:

{initial["overall_strategy"]}

VALIDATION PROTOCOL:

- National US influenza hospitalization-rate series.
- Weekly observations.
- Validation period: January 11 through March 29, 2025.
- Models are fitted on observations preceding validation.
- Model weights are fixed during rolling validation.
- Training loss: MAE.
- Selection objective: mean validation RMSE across
  forecast horizons one through four.
- All eight trials completed successfully.
- The Informer attention implementation uses a
  dimension-preserving correction supporting single-head
  attention configurations.

EMPIRICAL VALIDATION FEEDBACK:

{json.dumps(history, indent=2)}

FIXED EXPERIMENT CONTROLS:

{json.dumps(FIXED_PARAMETERS, indent=2)}

REQUIRED SEARCH PARAMETERS:

{json.dumps(SEARCH_PARAMETERS, indent=2)}

Allowed search specification formats:

{{"method": "fixed", "value": VALUE}}

{{"method": "suggest_categorical", "values": [VALUES]}}

{{"method": "suggest_int", "low": LOW, "high": HIGH}}

{{"method": "suggest_float", "low": LOW,
  "high": HIGH, "log": BOOLEAN}}

Your responsibilities:

1. Identify patterns in the validation results.

2. Examine both strong and weak configurations.

3. Consider performance separately at each forecast
   horizon as well as the aggregate objective.

4. Explain which findings support or challenge your
   original modeling hypotheses.

5. Independently propose a revised numerical search
   space for eight additional trials.

6. You may retain, narrow, widen, or shift the original
   ranges, or fix selected parameters.

7. Keep the search focused enough for eight trials.

8. Every proposed hidden_size must be divisible by
   every proposed n_head.

9. Maintain valid positive integer architecture sizes,
   valid dropout, and positive learning rates.

10. Do not infer causal effects of individual
    hyperparameters from jointly varied configurations.

11. Acknowledge the limitations of eight validation
    trials and a single national time series.

12. Do not invent citations or empirical results.

13. Do not request or speculate about evaluation-season
    forecasting results.

14. Do not claim the refinement will improve forecasting
    performance before empirical evaluation.

15. The previous best configuration will remain eligible
    for final selection. The additional trials should
    explore alternatives rather than merely duplicate it.

Return valid JSON only, containing exactly:

{{
  "search_space": {{
    "parameter_name": {{...}}
  }},
  "parameter_rationale": {{
    "parameter_name": "Explanation"
  }},
  "data_interpretation": "Interpretation of validation feedback",
  "overall_strategy": "Refined search strategy",
  "limitations": ["Limitations and assumptions"],
  "literature_used": ["L1", "L2"]
}}

In parameter_rationale, reference specific validation
trials or observed performance patterns where relevant.

In data_interpretation, explain the empirical evidence
and how it updates the original modeling hypotheses.

Include every required search parameter exactly once
in search_space and parameter_rationale.

Return JSON only.
""".strip()


# ============================================================
# Generate revised search space
# ============================================================

def main():

    initial = json.loads(
        INITIAL_CONFIG_PATH.read_text(encoding="utf-8")
    )

    history = load_validation_history()

    print("Validation trials supplied to refinement agent:")
    print(json.dumps(history, indent=2))

    prompt = build_prompt(initial, history)

    PROMPT_PATH.write_text(
        prompt,
        encoding="utf-8",
    )

    print("\nRequesting autonomous refinement...")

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

    raw = response.output_text.strip()

    RAW_RESPONSE_PATH.write_text(
        raw,
        encoding="utf-8",
    )

    refined = json.loads(raw)

    # The validation series contains 127 observations,
    # including the 12-week validation segment.
    validation_profile = dict(
        initial["training_data_profile"]
    )
    validation_profile["number_of_observations"] = 127

    validate_config(
        refined,
        validation_profile,
    )

    output = {
        "agent_model": MODEL,
        "response_id": response.id,
        "round": 2,
        "experiment": initial["experiment"],
        "training_data_profile": (
            initial["training_data_profile"]
        ),
        "literature": initial["literature"],
        "fixed_parameters": FIXED_PARAMETERS,
        "initial_search_space": initial["search_space"],
        "validation_history": history,
        "additional_trials": 8,
        **refined,
    }

    OUTPUT_JSON.write_text(
        json.dumps(
            output,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    OUTPUT_PYTHON.write_text(
        render_python_config(refined),
        encoding="utf-8",
    )

    print("\nVALIDATION INTERPRETATION")
    print("=========================")
    print(refined["data_interpretation"])

    print("\nREFINED SEARCH SPACE")
    print("====================")
    print(
        json.dumps(
            refined["search_space"],
            indent=2,
        )
    )

    print("\nPARAMETER RATIONALE")
    print("===================")

    for name, rationale in (
        refined["parameter_rationale"].items()
    ):
        print(f"\n{name}:")
        print(rationale)

    print("\nREFINED STRATEGY")
    print("================")
    print(refined["overall_strategy"])

    print("\nLIMITATIONS")

    for limitation in refined["limitations"]:
        print("-", limitation)

    print(f"\nSaved: {OUTPUT_JSON}")
    print(f"Saved: {OUTPUT_PYTHON}")
    print(f"Saved: {PROMPT_PATH}")
    print(f"Saved: {RAW_RESPONSE_PATH}")

    print("\nDONE")


if __name__ == "__main__":
    main()
