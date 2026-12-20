"""Reusable offline evaluation framework, diagnostics, benchmark, and consolidation for BC."""

from neuropilot.bc.evaluation.baselines import (
    BaselineSpec,
    MeanBaseline,
    MedianBaseline,
    NeutralBaseline,
    PersistenceBaseline,
)
from neuropilot.bc.evaluation.bc01_eval import evaluate_checkpoint
from neuropilot.bc.evaluation.benchmark import (
    CONTROL_FREQ_HZ,
    DECISION_BUDGET_MS,
    format_benchmark_md,
    run_inference_benchmark,
    save_benchmark_outputs,
)
from neuropilot.bc.evaluation.compare_v1_v2_1_v3 import compare_v1_v2_1_v3
from neuropilot.bc.evaluation.compare_versions import compare_v1_vs_v2_1
from neuropilot.bc.evaluation.complementary_eval import evaluate_checkpoints_on_complementary_sessions
from neuropilot.bc.evaluation.consolidate import (
    consolidate_bc01_runs,
    discover_bc01_runs,
)
from neuropilot.bc.evaluation.dataset_comparison import (
    THROTTLE_BAND_SPECS,
    analyze_command_population,
    assign_throttle_band_indices,
    run_v1_vs_v2_1_dataset_comparison,
)
from neuropilot.bc.evaluation.dataset_comparison_v3 import run_v1_v2_1_v3_dataset_comparison
from neuropilot.bc.evaluation.diagnostics import (
    compute_prediction_diagnostics,
    save_worst_errors_contact_sheet,
)
from neuropilot.bc.evaluation.metrics import (
    ACTIVE_THRESHOLD,
    AXIS_CENTERS,
    AXIS_SPANS,
    HOLDOUT_SPLITS,
    HoldoutProtectedError,
    compute_axis_metrics,
    enforce_split_access,
    evaluate_predictions,
)

__all__ = [
    "ACTIVE_THRESHOLD",
    "AXIS_CENTERS",
    "AXIS_SPANS",
    "BaselineSpec",
    "CONTROL_FREQ_HZ",
    "DECISION_BUDGET_MS",
    "HOLDOUT_SPLITS",
    "HoldoutProtectedError",
    "MeanBaseline",
    "MedianBaseline",
    "NeutralBaseline",
    "PersistenceBaseline",
    "THROTTLE_BAND_SPECS",
    "analyze_command_population",
    "assign_throttle_band_indices",
    "compare_v1_v2_1_v3",
    "compare_v1_vs_v2_1",
    "compute_axis_metrics",
    "compute_prediction_diagnostics",
    "consolidate_bc01_runs",
    "discover_bc01_runs",
    "enforce_split_access",
    "evaluate_checkpoint",
    "evaluate_checkpoints_on_complementary_sessions",
    "evaluate_predictions",
    "format_benchmark_md",
    "run_inference_benchmark",
    "run_v1_v2_1_v3_dataset_comparison",
    "run_v1_vs_v2_1_dataset_comparison",
    "save_benchmark_outputs",
    "save_worst_errors_contact_sheet",
]
