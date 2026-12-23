"""Offline owner-vs-outsider evaluation harness and calibration utilities."""

from bplock.eval.harness import (
    EvaluationReport,
    SessionDataset,
    evaluate_sessions,
    split_sessions_by_gap,
)

__all__ = [
    "EvaluationReport",
    "SessionDataset",
    "evaluate_sessions",
    "split_sessions_by_gap",
]
