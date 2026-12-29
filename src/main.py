"""
==============================================================================
Pipeline Orchestrator — Dissertation Data Pipeline

Description:
    Forecasting Realized Volatility of U.S. Natural Gas (Henry Hub / NYMEX).
    This script orchestrates the entire Python ETL pipeline in a modular 
    hybrid architecture, preparing data for downstream R econometric models.

Methodology:
    1. Step 1a: Raw data collection (data/raw/)
    2. Step 1b: Data quality audit & cleaning (data/interim/cleaned/)
    3. Step 2a: Build Variables & Consolidate (data/interim/variables/)
    4. Step 2b: Transformations (data/interim/transformed/)
    5. Step 3 : Temporal alignment & MIDAS matrices (data/final/)

Assumptions:
    - Environment variables are properly configured in .env
    - External APIs are reachable for data collection steps

Inputs:
    - Config : core_py.config (Project paths and endpoints)
    - File : .env (API keys and credentials)

Outputs:
    - Data : data/*

Execution:
    $ uv run python src/main.py                            # All steps
    $ uv run python src/main.py --skip-collection          # Skip Step 1a
    $ uv run python src/main.py --skip-quality             # Skip Step 1b
    $ uv run python src/main.py --steps 2a 2b 3            # Subset of steps
==============================================================================
"""

# %% ===========================================================================
# Imports and Logging Setup
# ==============================================================================
import os
import argparse
import logging
import sys
import time
import subprocess
from pathlib import Path

# Add src/python to sys.path so sibling modules are importable
sys.path.insert(0, str(Path(__file__).parent))

from core_py.infra import io_utils
from core_py.config import DATA_FINAL_DIR, OUTPUT_TABLES

DATA_DIR = str(DATA_FINAL_DIR.parent)
OUTPUT_DIR = str(OUTPUT_TABLES.parent)

def run_python_script(script_name: str, args: list[str] | None = None) -> None:
    """Helper to run a Python script via subprocess."""
    log = logging.getLogger(__name__)
    if args is None:
        args = []
    try:
        cmd = ["python", f"src/pipeline/{script_name}"] + args
        
        env = os.environ.copy()
        src_path = str(Path(__file__).parent.absolute())
        if "PYTHONPATH" in env:
            env["PYTHONPATH"] = f"{src_path}:{env['PYTHONPATH']}"
        else:
            env["PYTHONPATH"] = src_path
            
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env
        )
        py_logger = logging.getLogger("py_script")
        if process.stdout is not None:
            for line in iter(process.stdout.readline, ''):
                py_logger.info(line.rstrip('\n'))
            
        process.wait()
        if process.returncode != 0:
            log.error(f"Python script {script_name} failed with exit code {process.returncode}")
            sys.exit(process.returncode)
    except Exception as e:
        log.error(f"Python script {script_name} execution failed: {str(e)}")
        sys.exit(1)

def run_r_script(script_name: str) -> None:
    """Helper to run an R script via subprocess."""
    log = logging.getLogger(__name__)
    try:
        process = subprocess.Popen(
            ["Rscript", f"src/pipeline/{script_name}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )
        # Iterate over output as it's being generated
        if process.stdout is not None:
            for line in iter(process.stdout.readline, ''):
                r_logger.info(line.rstrip('\n'))
            
        process.wait()
        if process.returncode != 0:
            log.error(f"R script {script_name} failed with exit code {process.returncode}")
            sys.exit(process.returncode)
    except Exception as e:
        log.error(f"R script {script_name} execution failed: {str(e)}")
        sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("pipeline.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# Create a dedicated logger for Python and R scripts to prevent double-formatting
r_logger = logging.getLogger("r_script")
r_logger.propagate = False
r_logger.setLevel(logging.INFO)

py_logger = logging.getLogger("py_script")
py_logger.propagate = False
py_logger.setLevel(logging.INFO)

raw_formatter = logging.Formatter("%(message)s")

ch = logging.StreamHandler(sys.stdout)
ch.setFormatter(raw_formatter)
fh = logging.FileHandler("pipeline.log", encoding="utf-8")
fh.setFormatter(raw_formatter)

r_logger.addHandler(ch)
r_logger.addHandler(fh)
py_logger.addHandler(ch)
py_logger.addHandler(fh)


# %% ===========================================================================
# Pipeline Runner
# ==============================================================================

def run_pipeline(skip_collection: bool = False,
                 skip_noaa: bool = False,
                 skip_quality: bool = False,
                 steps: list[str] | None = None) -> None:
    """Executes the data pipeline steps based on provided parameters.

    Args:
        skip_collection (bool, optional): Skip Step 1a (raw data collection). Defaults to False.
        skip_noaa (bool, optional): Skip NOAA temperature collection within Step 1a. Defaults to False.
        skip_quality (bool, optional): Skip Step 1b (quality audit and cleaning). Defaults to False.
        steps (list[str] | None, optional): Specific steps to execute (e.g., ["1a", "2a"]). 
            If None, defaults to ["1a", "1b", "2a", "2b", "3", "4", "5", "6a", "6b", "6c", "7", "8"]. Defaults to None.
    """
    t0 = time.time()
    
    io_utils.setup_directories()

    steps_to_run = steps if steps else ["1a", "1b", "2a", "2b", "3", "4", "5", "6a", "6b", "6c", "7", "8"]

    # ------------------------------------------------------------------
    # STEP 1A : Raw data collection
    # ------------------------------------------------------------------
    if "1a" in steps_to_run and not skip_collection:
        args = ["--skip-noaa"] if skip_noaa else []
        run_python_script("step1a_collect_series.py", args)
    else:
        log.info("STEP 1A skipped.")

    # ------------------------------------------------------------------
    # STEP 1B : Data quality audit & cleaning
    # ------------------------------------------------------------------
    if "1b" in steps_to_run and not skip_quality:
        run_python_script("step1b_clean_series.py")
    else:
        log.info("STEP 1B skipped (--skip-quality).")

    # ------------------------------------------------------------------
    # STEP 2A : Build Variables & Consolidate
    # ------------------------------------------------------------------
    if "2a" in steps_to_run:
        run_python_script("step2a_build_variables.py")
    else:
        log.info("STEP 2A skipped.")

    # ------------------------------------------------------------------
    # STEP 2B : Transformations
    # ------------------------------------------------------------------
    if "2b" in steps_to_run:
        run_python_script("step2b_transform_variables.py")
    else:
        log.info("STEP 2B skipped.")

    # ------------------------------------------------------------------
    # STEP 3 : Temporal alignment & MIDAS matrices
    # ------------------------------------------------------------------
    if "3" in steps_to_run:
        run_python_script("step3_build_midas_matrices.py")
    else:
        log.info("STEP 3 skipped.")

    # ------------------------------------------------------------------
    # STEP 4 : Exploratory Data Analysis & Statistical Testing
    # ------------------------------------------------------------------
    if "4" in steps_to_run:
        run_r_script("step4_compute_statistics.R")
    else:
        log.info("STEP 4 skipped.")

    # ------------------------------------------------------------------
    # STEP 5 : Regularized Regressions (LASSO / Elastic Net)
    # ------------------------------------------------------------------
    if "5" in steps_to_run:
        run_r_script("step5_estimate_regularized_regressions.R")
    else:
        log.info("STEP 5 skipped.")

    # ------------------------------------------------------------------
    # STEP 6A : Linear Econometric Models (ARX / HARX)
    # ------------------------------------------------------------------
    if "6a" in steps_to_run:
        run_r_script("step6a_estimate_linear_models.R")
    else:
        log.info("STEP 6A skipped.")

    # ------------------------------------------------------------------
    # STEP 6B : Non-Linear ML Models (RF / XGBoost)
    # ------------------------------------------------------------------
    if "6b" in steps_to_run:
        run_python_script("step6b_estimate_nonlinear_models.py")
    else:
        log.info("STEP 6B skipped.")

    # ------------------------------------------------------------------
    # STEP 6C : Sequential Hybrid Models (Linear + ML)
    # ------------------------------------------------------------------
    if "6c" in steps_to_run:
        run_python_script("step6c_estimate_hybrid_models.py")
    else:
        log.info("STEP 6C skipped.")

    # ------------------------------------------------------------------
    # STEP 7 : Performance Evaluation (MCS / Economic Utility)
    # ------------------------------------------------------------------
    if "7" in steps_to_run:
        run_r_script("step7_evaluate_performance.R")
    else:
        log.info("STEP 7 skipped.")

    # ------------------------------------------------------------------
    # STEP 8 : Model Interpretability (TreeSHAP)
    # ------------------------------------------------------------------
    if "8" in steps_to_run:
        run_python_script("step8_interpret_best_model.py")
    else:
        log.info("STEP 8 skipped.")

    elapsed = time.time() - t0
    log.info(f"Pipeline completed in {elapsed / 60:.1f} min.")


# %% ===========================================================================
# CLI Argument Parser
# ==============================================================================

def _parse_args() -> argparse.Namespace:
    """Parses command-line arguments for the pipeline orchestrator.

    Returns:
        argparse.Namespace: The parsed command-line arguments.
    """
    p = argparse.ArgumentParser(
        description=(
            "ETL Pipeline — Henry Hub Natural Gas Realized Volatility Forecasting"
        )
    )
    p.add_argument(
        "--skip-collection",
        action="store_true",
        help="Skip Step 1a entirely (raw data already in data/raw/).",
    )
    p.add_argument(
        "--skip-quality",
        action="store_true",
        help=(
            "Skip Step 1b (data quality audit & cleaning). "
            "Useful when data/interim/cleaned/ already contains up-to-date files."
        ),
    )
    p.add_argument(
        "--skip-noaa",
        action="store_true",
        help=(
            "Skip NOAA temperature collection within Step 1. "
            "Useful because NOAA requires ~280 API calls (~28 years × 10 stations). "
            "NOAA data is still loaded from cache if noaa_hdd_cdd_daily.parquet exists."
        ),
    )
    p.add_argument(
        "--steps",
        type=str,
        nargs="+",
        default=None,
        help="Space-separated list of steps to run, e.g. '1a 1b 2a 2b 3 4 5 6a 6b 6c 7 8'.",
    )
    return p.parse_args()


# %% ===========================================================================
# Entry point
# ==============================================================================

if __name__ == "__main__":
    args  = _parse_args()
    steps = args.steps if args.steps else None
    run_pipeline(
        skip_collection=args.skip_collection,
        skip_noaa=args.skip_noaa,
        skip_quality=args.skip_quality,
        steps=steps,
    )
