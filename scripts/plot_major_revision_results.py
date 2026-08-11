"""Create the v4 operating-curve and common-margin attribution figures."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MODELS = (
    ("Qwen3-8B", "qwen3-8b"),
    ("DeepSeek-R1-Distill-Llama-8B", "deepseek-r1-distill-llama-8b"),
)
DATASETS = (
    ("MATH-500", "math500"),
    ("AIME 2024--2025", "aime-2024-2025"),
    ("GPQA Diamond", "gpqa-diamond"),
)
REFERENCE_METHODS = (
    ("fixed-512", "Fixed 512", "X", "#707070"),
    ("reforc-c0.8", "Re-FORC", "s", "#D8872A"),
    ("lynx-c0.8", "LYNX", "^", "#6A3D9A"),
)
BLUE = "#0F4D92"
INK = "#252525"
GRID = "#D8D8D8"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 6.8,
            "axes.linewidth": 0.75,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "legend.frameon": False,
        }
    )


def save_figure(fig: plt.Figure, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    svg_path = base.with_suffix(".svg")
    fig.savefig(svg_path, bbox_inches="tight")
    svg_text = svg_path.read_text(encoding="utf-8")
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_text.splitlines()) + "\n",
        encoding="utf-8",
    )
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def cluster_interval(
    rows: list[dict[str, Any]], metric: str, *, seed: int = 20260804
) -> tuple[float, float, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["item_id"])].append(float(row[metric]))
    values = np.asarray([np.mean(grouped[key]) for key in sorted(grouped)])
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, len(values), size=(10_000, len(values)))
    samples = values[indexes].mean(axis=1)
    lower, upper = np.quantile(samples, (0.025, 0.975))
    return float(values.mean()), float(lower), float(upper)


def load_selected_rows(root: Path) -> dict[str, list[dict[str, Any]]]:
    selected = {name for name, *_ in REFERENCE_METHODS}
    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str, int]] = set()
    for path in sorted(root.glob("*/*rows.jsonl")):
        for row in read_jsonl(path):
            method = str(row.get("method"))
            if method not in selected:
                continue
            key = (method, str(row["item_id"]), int(row["trajectory_seed"]))
            if key not in seen:
                seen.add(key)
                result[method].append(row)
    return dict(result)


def plot_operating_curves(analysis_root: Path, output_dir: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.65), constrained_layout=True)
    source: list[dict[str, Any]] = []
    legend: dict[str, Any] = {}
    for row_index, (model_label, model_slug) in enumerate(MODELS):
        for column_index, (dataset_label, dataset_slug) in enumerate(DATASETS):
            ax = axes[row_index, column_index]
            root = analysis_root / f"{dataset_slug}-{model_slug}"
            report = read_json(root / "murac-open-loop-v4" / "replay_report.json")
            points = sorted(
                report["operating_curve"].values(),
                key=lambda value: float(value["stop_margin"]),
            )
            tokens = np.asarray([float(value["total_tokens"]["estimate"]) for value in points])
            accuracy = np.asarray([float(value["accuracy"]["estimate"]) for value in points])
            low = np.asarray([float(value["accuracy"]["lower"]) for value in points])
            high = np.asarray([float(value["accuracy"]["upper"]) for value in points])
            (line,) = ax.plot(tokens, accuracy, "o-", ms=2.3, lw=1.1, color=BLUE)
            ax.fill_between(tokens, low, high, color=BLUE, alpha=0.12, linewidth=0)
            legend.setdefault("MuRAC margin curve", line)
            for point in points:
                source.append(
                    {
                        "model": model_label,
                        "dataset": dataset_label,
                        "kind": "MuRAC margin curve",
                        "method": "murac-open-loop-v4",
                        "stop_margin": point["stop_margin"],
                        "accuracy": point["accuracy"]["estimate"],
                        "accuracy_ci95_low": point["accuracy"]["lower"],
                        "accuracy_ci95_high": point["accuracy"]["upper"],
                        "mean_total_tokens": point["total_tokens"]["estimate"],
                        "tokens_ci95_low": point["total_tokens"]["lower"],
                        "tokens_ci95_high": point["total_tokens"]["upper"],
                        "item_count": point["item_count"],
                        "trajectory_count": point["trajectory_count"],
                        "bootstrap_seed": 20260804,
                        "interval_method": "item-cluster bootstrap; seeds nested within item",
                    }
                )
            frozen = report["methods"]["murac-open-loop-v4"]
            frozen_handle = ax.scatter(
                frozen["total_tokens"]["estimate"],
                frozen["accuracy"]["estimate"],
                s=58,
                marker="*",
                color="#C43C39",
                edgecolor="white",
                linewidth=0.5,
                zorder=5,
            )
            legend.setdefault("Frozen MuRAC", frozen_handle)
            source.append(
                {
                    "model": model_label,
                    "dataset": dataset_label,
                    "kind": "frozen point",
                    "method": "murac-open-loop-v4",
                    "stop_margin": report["stop_margin"],
                    "accuracy": frozen["accuracy"]["estimate"],
                    "accuracy_ci95_low": frozen["accuracy"]["lower"],
                    "accuracy_ci95_high": frozen["accuracy"]["upper"],
                    "mean_total_tokens": frozen["total_tokens"]["estimate"],
                    "tokens_ci95_low": frozen["total_tokens"]["lower"],
                    "tokens_ci95_high": frozen["total_tokens"]["upper"],
                    "item_count": frozen["item_count"],
                    "trajectory_count": frozen["trajectory_count"],
                    "bootstrap_seed": 20260804,
                    "interval_method": "item-cluster bootstrap; seeds nested within item",
                }
            )
            selected = load_selected_rows(root)
            for method, label, marker, color in REFERENCE_METHODS:
                accuracy_i = cluster_interval(selected[method], "correct")
                tokens_i = cluster_interval(selected[method], "total_tokens")
                handle = ax.errorbar(
                    tokens_i[0],
                    accuracy_i[0],
                    xerr=[[tokens_i[0] - tokens_i[1]], [tokens_i[2] - tokens_i[0]]],
                    yerr=[[accuracy_i[0] - accuracy_i[1]], [accuracy_i[2] - accuracy_i[0]]],
                    fmt=marker,
                    ms=4.0,
                    color=color,
                    capsize=1.5,
                    elinewidth=0.6,
                    zorder=4,
                )
                legend.setdefault(label, handle)
                source.append(
                    {
                        "model": model_label,
                        "dataset": dataset_label,
                        "kind": "reference",
                        "method": method,
                        "stop_margin": "",
                        "accuracy": accuracy_i[0],
                        "accuracy_ci95_low": accuracy_i[1],
                        "accuracy_ci95_high": accuracy_i[2],
                        "mean_total_tokens": tokens_i[0],
                        "tokens_ci95_low": tokens_i[1],
                        "tokens_ci95_high": tokens_i[2],
                        "item_count": len({str(row["item_id"]) for row in selected[method]}),
                        "trajectory_count": len(selected[method]),
                        "bootstrap_seed": 20260804,
                        "interval_method": "item-cluster bootstrap; seeds nested within item",
                    }
                )
            short_model = "Qwen3-8B" if row_index == 0 else "DeepSeek-R1-Distill-Llama-8B"
            ax.set_title(f"{short_model}\n{dataset_label}", fontsize=7, fontweight="bold")
            ax.set_xlabel("Mean generated-output tokens")
            ax.set_ylabel("Accuracy")
            ax.grid(color=GRID, linewidth=0.45)
            ax.text(
                -0.14,
                1.05,
                chr(97 + row_index * 3 + column_index),
                transform=ax.transAxes,
                fontweight="bold",
                fontsize=8,
            )
    fig.legend(
        list(legend.values()),
        list(legend),
        loc="outside lower center",
        ncol=5,
        fontsize=6.2,
    )
    save_figure(fig, output_dir / "figure3_policy_frontiers")
    with (output_dir / "figure3_policy_frontiers_source.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(source[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(source)


def plot_damage_attribution(final_root: Path, analysis_root: Path, output_dir: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), constrained_layout=True)
    source: list[dict[str, Any]] = []
    mapping = {
        (0, 0): "damage-both-off",
        (0, 1): "damage-head-off",
        (1, 0): "damage-penalty-off",
        (1, 1): "murac-open-loop-v4",
    }
    for row_index, (model_label, model_slug) in enumerate(MODELS):
        summaries: dict[str, dict[str, Any]] = {}
        primary_report = read_json(
            final_root
            / "evaluation"
            / f"math500-{model_slug}"
            / "murac-open-loop-v4"
            / "replay_report.json"
        )
        summaries["murac-open-loop-v4"] = primary_report["methods"]["murac-open-loop-v4"]
        for variant in ("damage-head-off", "damage-penalty-off", "damage-both-off"):
            report = read_json(
                final_root / "damage-common-grid" / model_slug / variant / "replay_report.json"
            )
            summaries[variant] = report["methods"][variant]
        comparison = read_json(analysis_root / f"damage-comparison-{model_slug}.json")
        for column_index, (metric, title, cmap, fmt) in enumerate(
            (
                ("accuracy", "Accuracy", "Blues", ".3f"),
                ("total_tokens", "Mean generated-output tokens", "YlOrBr", ".1f"),
            )
        ):
            ax = axes[row_index, column_index]
            matrix = np.empty((2, 2))
            for position, method in mapping.items():
                interval = summaries[method][metric]
                matrix[position] = float(interval["estimate"])
                source.append(
                    {
                        "model": model_label,
                        "stop_margin": primary_report["stop_margin"],
                        "damage_head": "on" if position[0] else "off",
                        "damage_penalty": "on" if position[1] else "off",
                        "method": method,
                        "metric": metric,
                        "estimate": interval["estimate"],
                        "ci95_low": interval["lower"],
                        "ci95_high": interval["upper"],
                        "comparison_report": f"damage-comparison-{model_slug}.json",
                        "multiplicity": comparison["multiplicity"],
                        "item_count": summaries[method]["item_count"],
                        "trajectory_count": summaries[method]["trajectory_count"],
                        "bootstrap_seed": 20260804,
                        "interval_method": "item-cluster bootstrap; seeds nested within item",
                    }
                )
            image = ax.imshow(matrix, cmap=cmap, aspect="auto")
            for y in range(2):
                for x in range(2):
                    value = format(matrix[y, x], fmt)
                    ax.text(x, y, value, ha="center", va="center", color=INK, fontweight="bold")
            ax.add_patch(
                plt.Rectangle((0.5, 0.5), 1, 1, fill=False, edgecolor="#C43C39", linewidth=2)
            )
            ax.set_xticks((0, 1), ("Penalty off", "Penalty on"))
            ax.set_yticks((0, 1), ("Head off", "Head on"))
            ax.set_title(f"{model_label}\n{title}", fontsize=7, fontweight="bold")
            ax.text(
                -0.14,
                1.05,
                chr(97 + row_index * 2 + column_index),
                transform=ax.transAxes,
                fontweight="bold",
                fontsize=8,
            )
            fig.colorbar(image, ax=ax, fraction=0.045, pad=0.03)
    save_figure(fig, output_dir / "figure4_mechanism")
    with (output_dir / "figure4_mechanism_source.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(source[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(source)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-root", type=Path, required=True)
    parser.add_argument("--final-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    plot_operating_curves(args.analysis_root, args.output_dir)
    plot_damage_attribution(args.final_root, args.analysis_root, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
