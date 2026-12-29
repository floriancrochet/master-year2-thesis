"""
==============================================================================
Reporting & Logging Utilities

Description:
    Provides standardized utilities for logging and reporting during pipeline steps.
    Includes the `LogAccumulator` class to collect metrics and formatting
    functions to render beautiful console tables.

Methodology:
    - Centralizes logger configurations and custom formatters.
    - Accumulates step-level metrics for summary reporting at pipeline end.

Assumptions:
    - The standard `logging` module is the underlying engine.

Inputs:
    - Data : Runtime metrics and log strings

Outputs:
    - Data : Formatted console output and log files

Execution:
    Not directly executable - Imported by the pipeline.
    Example: `from core_py.infra.reporting import LogAccumulator`
==============================================================================
"""

# %% ===========================================================================
# Imports
# ==============================================================================

import logging
from collections import defaultdict
from typing import Any

# %% ===========================================================================
# Helpers — Console Formatting
# ==============================================================================

def print_section_header(title: str, width: int = 65) -> None:
    """Print a standardized section header."""
    log = logging.getLogger(__name__)
    log.info("=" * width)
    log.info(title)
    log.info("=" * width)

def print_separator(width: int = 65) -> None:
    """Print a simple separator line."""
    log = logging.getLogger(__name__)
    log.info(f"  {'-' * width}")

def print_table_header(columns: list[str], widths: list[int]) -> None:
    """Print a formatted table header."""
    log = logging.getLogger(__name__)
    if len(columns) != len(widths):
        raise ValueError("Number of columns must match number of widths.")
    
    parts = []
    for col, w in zip(columns, widths):
        parts.append(f"{col:<{w}}")
    
    row_str = " | ".join(parts)
    log.info(f"  | {row_str} |")
    
    # Calculate total width for separator including pipes and spaces
    # 2 spaces for initial padding + 2 spaces per pipe separator + width of each column + 4 spaces for the ends
    total_width = sum(widths) + 3 * len(widths) + 1
    print_separator(total_width)

def print_table_row(values: list[Any], widths: list[int]) -> None:
    """Print a formatted table row."""
    log = logging.getLogger(__name__)
    if len(values) != len(widths):
        raise ValueError("Number of values must match number of widths.")
    
    parts = []
    for val, w in zip(values, widths):
        str_val = str(val) if val is not None else ""
        parts.append(f"{str_val:<{w}}")
    
    row_str = " | ".join(parts)
    log.info(f"  | {row_str} |")

# %% ===========================================================================
# Classes — LogAccumulator
# ==============================================================================

class LogAccumulator:
    """Utility class to accumulate logging metrics during pipeline steps."""
    def __init__(self):
        self.metrics = defaultdict(list)
        self.counters = defaultdict(int)

    def increment(self, section: str, amount: int = 1):
        """Increment a counter for a specific section."""
        self.counters[section] += amount

    def add_record(self, section: str, message: str | None = None, **kwargs):
        """Add a record to a specific section.
        
        Can accept a simple string message, or structured keyword arguments, or both.
        Structured kwargs are saved as a dictionary.
        """
        if message is not None and not kwargs:
            self.metrics[section].append(message)
        elif kwargs and message is None:
            self.metrics[section].append(kwargs)
        else:
            record = {"message": message} if message else {}
            record.update(kwargs)
            self.metrics[section].append(record)
