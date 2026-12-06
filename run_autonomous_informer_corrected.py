import run_autonomous_informer_comparison as experiment
from informer_attention_patch import apply_patch

from pathlib import Path
from datetime import datetime


if __name__ == "__main__":

    apply_patch()

    experiment.OUTPUT_DIR = (
        Path("forecast_results/autonomous_comparison_corrected")
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    experiment.main()
