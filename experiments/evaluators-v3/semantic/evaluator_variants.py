"""Separate DEV-only candidates evaluated before choosing a frozen API."""

from __future__ import annotations

from typing import Any

from evaluator import _evaluate_with_config, MSMARCO_DEV_N05, STAQC_DEV_N00, STAQC_DEV_N05


def evaluate_staqc_n05(
    index: dict[str, Any], task: str, diagnostics: str, retrieved: dict[str, Any],
) -> dict[str, Any]:
    return _evaluate_with_config(index, task, diagnostics, retrieved, STAQC_DEV_N05)


def evaluate_staqc_n00(
    index: dict[str, Any], task: str, diagnostics: str, retrieved: dict[str, Any],
) -> dict[str, Any]:
    return _evaluate_with_config(index, task, diagnostics, retrieved, STAQC_DEV_N00)


def evaluate_msmarco_n05(
    index: dict[str, Any], task: str, diagnostics: str, retrieved: dict[str, Any],
) -> dict[str, Any]:
    return _evaluate_with_config(index, task, diagnostics, retrieved, MSMARCO_DEV_N05)
