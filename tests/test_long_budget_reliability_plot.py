from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType


def _plotter() -> ModuleType:
    path = Path(__file__).parents[1] / "scripts" / "plot_long_budget_reliability_v5.py"
    spec = importlib.util.spec_from_file_location("plot_long_budget_reliability_v5", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_source_rows_preserve_every_seed_and_reliability_bin() -> None:
    plotter = _plotter()
    predictability = {}
    for job, _model, transition, _label in plotter.PANELS:
        job_report = predictability.setdefault(job, {})
        job_report.setdefault("five_seed_summary", {})[transition] = {
            "prevalence": {"mean": 0.05},
            "auprc": {"mean": 0.07, "sample_sd": 0.01},
        }
        for seed in plotter.SEEDS:
            job_report.setdefault(str(seed), {})[transition] = {
                "reliability_bins": [
                    {
                        "bin": index,
                        "count": index,
                        "empirical_rate": None if index == 0 else 0.01 * index,
                        "lower": 0.1 * index,
                        "mean_score": None if index == 0 else 0.1 * index + 0.05,
                        "upper": 0.1 * (index + 1),
                    }
                    for index in range(10)
                ]
            }

    rows = plotter.build_source_rows({"status": "ok", "predictability": predictability})

    assert len(rows) == 4 * 5 * 10
    assert {row["training_seed"] for row in rows} == set(plotter.SEEDS)
    assert {row["bin"] for row in rows} == set(range(10))
    assert all(row["prevalence_mean"] == 0.05 for row in rows)
    assert all(row["auprc_mean"] == 0.07 for row in rows)
