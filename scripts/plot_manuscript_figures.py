"""Build publication figures from frozen MuRAC artifacts.

The script never fabricates missing observations. A requested data-driven
figure fails if any declared frozen artifact is absent or incomplete.
"""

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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

PALETTE = {
    "murac": "#0F4D92",
    "reward": "#42949E",
    "conformal": "#9A4D8E",
    "fixed": "#767676",
    "scalar": "#A8A8A8",
    "correct": "#8BCF8B",
    "incorrect": "#E9A6A1",
    "damage": "#B64342",
    "benefit": "#2E9E44",
    "ink": "#272727",
    "soft": "#D8D8D8",
    "panel": "#F7F8FA",
}

METHOD_LABELS = {
    "murac-action-value": "MuRAC open-loop surrogate",
    "reforc-c0.8": "Re-FORC-style forecaster",
    "lynx-c0.8": "LYNX-style fixed-checkpoint probe",
    "terminator-t0.5-w1": "TERMINATOR-style checkpoint adapter",
    "terminator-t0.9-w2": "TERMINATOR-style checkpoint adapter",
    "conformal-thinking-balanced": "Conformal-Thinking-style risk rule",
    "learnstop-a0.15": "LearnStop-style scalar-feature stopper",
    "fixed-512": "Fixed 512",
    "lexical-repetition": "Lexical repetition",
}

ROOT_SPECS = (
    ("Qwen3-8B", "MATH-500", "math500-qwen3-8b"),
    ("Qwen3-8B", "AIME 2024--2025", "aime-2024-2025-qwen3-8b"),
    (
        "DeepSeek-R1-Distill-Llama-8B",
        "MATH-500",
        "math500-deepseek-r1-distill-llama-8b",
    ),
    (
        "DeepSeek-R1-Distill-Llama-8B",
        "AIME 2024--2025",
        "aime-2024-2025-deepseek-r1-distill-llama-8b",
    ),
)

CHECKPOINT_CAPS = (128, 256, 512, 1024)


def apply_style() -> None:
    """Apply the exclusive Python publication style."""

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = 7
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["legend.frameon"] = False


def _normalize_text_artifact(path: Path) -> None:
    """Use LF endings and remove generator-only trailing whitespace."""

    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text(
        "\n".join(line.rstrip() for line in lines) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def save_figure(fig: plt.Figure, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    svg_path = base.with_suffix(".svg")
    fig.savefig(svg_path, bbox_inches="tight")
    _normalize_text_artifact(svg_path)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.03,
        1.03,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )


def rounded_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str,
    edgecolor: str = PALETTE["ink"],
    linestyle: str = "-",
    fontsize: float = 6.5,
) -> FancyBboxPatch:
    box = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=0.8,
        linestyle=linestyle,
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=PALETTE["ink"],
    )
    return box


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = PALETTE["ink"],
    style: str = "-|>",
    connectionstyle: str = "arc3",
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=8,
            linewidth=0.8,
            color=color,
            connectionstyle=connectionstyle,
        )
    )


def plot_method_figure(output_dir: Path) -> None:
    """Figure 1: implemented method and causal-label schematic."""

    apply_style()
    fig = plt.figure(figsize=(7.0, 5.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=(1.03, 1.25), height_ratios=(1, 1))
    axes = [fig.add_subplot(grid[index]) for index in range(4)]
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    ax = axes[0]
    panel_label(ax, "a")
    ax.text(
        0,
        0.97,
        "Forced-answer readouts reveal asymmetric transitions",
        fontweight="bold",
    )
    y = 0.63
    points = (0.10, 0.37, 0.64, 0.91)
    budgets = ("128", "256", "512", "1024")
    states = (False, True, True, False)
    ax.plot((points[0], points[-1]), (y, y), color=PALETTE["fixed"], lw=1.2)
    for index, (x, budget, correct) in enumerate(zip(points, budgets, states, strict=True)):
        color = PALETTE["correct"] if correct else PALETTE["incorrect"]
        ax.scatter(x, y, s=145, color=color, edgecolor=PALETTE["ink"], linewidth=0.8, zorder=3)
        ax.text(x, y + 0.13, f"$b_{index}$", ha="center", fontweight="bold")
        ax.text(x, y - 0.15, budget, ha="center")
        ax.text(x, y - 0.28, "Finalize", ha="center", fontsize=6, color=PALETTE["fixed"])
    ax.text(0.02, 0.04, "○ incorrect", color=PALETTE["damage"], fontsize=6.5)
    ax.text(0.35, 0.04, "● correct", color=PALETTE["benefit"], fontsize=6.5)
    ax.text(0.63, 0.04, "correct → incorrect = damage", color=PALETTE["damage"], fontsize=6.5)
    arrow(ax, (0.65, 0.57), (0.88, 0.57), color=PALETTE["damage"])

    ax = axes[1]
    panel_label(ax, "b")
    ax.text(0, 0.97, "Horizon-pooled open-loop surrogate", fontweight="bold")
    rounded_box(
        ax,
        (0.03, 0.58),
        0.27,
        0.22,
        "Same prefix\n$K=8$ continuations",
        facecolor="#E0F0F0",
    )
    rounded_box(
        ax,
        (0.38, 0.58),
        0.26,
        0.22,
        "Pool correctness,\ncost, damage by horizon",
        facecolor="#E4E4F0",
    )
    rounded_box(
        ax,
        (0.72, 0.58),
        0.24,
        0.22,
        "Optimize one pooled\ncontinuation plan",
        facecolor="#E4CCD8",
        edgecolor=PALETTE["murac"],
    )
    arrow(ax, (0.30, 0.69), (0.38, 0.69))
    arrow(ax, (0.64, 0.69), (0.72, 0.69))
    rounded_box(
        ax,
        (0.38, 0.17),
        0.26,
        0.18,
        "Pathwise suffix oracle\nsees sampled outcomes",
        facecolor="#F1F1F1",
        edgecolor=PALETTE["fixed"],
        linestyle="--",
    )
    ax.text(
        0.70,
        0.26,
        "No sampled next-state\nfeatures are archived",
        color=PALETTE["damage"],
        va="center",
        fontsize=6.2,
    )

    ax = axes[2]
    panel_label(ax, "c")
    ax.text(0, 0.97, "History-aware multi-task controller", fontweight="bold")
    rounded_box(
        ax,
        (0.02, 0.58),
        0.25,
        0.25,
        "25/50/75/100% depth\nlast / mean / s.d.",
        facecolor="#E0E0F0",
    )
    rounded_box(
        ax,
        (0.02, 0.20),
        0.25,
        0.25,
        "Online scalars\nentropy / drift / repetition",
        facecolor="#E0F0F0",
    )
    rounded_box(
        ax,
        (0.37, 0.40),
        0.22,
        0.25,
        "Layer attention\n+ feature fusion",
        facecolor="#F0E0D0",
    )
    rounded_box(
        ax,
        (0.65, 0.40),
        0.17,
        0.25,
        "2-layer GRU\nhistory",
        facecolor="#E4CCD8",
        edgecolor=PALETTE["murac"],
    )
    arrow(ax, (0.27, 0.70), (0.37, 0.55))
    arrow(ax, (0.27, 0.32), (0.37, 0.50))
    arrow(ax, (0.59, 0.52), (0.65, 0.52))
    for y_head, label, color in (
        (0.76, "$p_{now}$\n$p_{next}$", "#DDF3DE"),
        (0.52, "damage\nrisk", "#F6CFCB"),
        (0.28, "$Q_{STOP}$\n$Q_{CONT}$", "#E4CCD8"),
    ):
        rounded_box(ax, (0.85, y_head - 0.08), 0.14, 0.16, label, facecolor=color, fontsize=5.3)
        arrow(ax, (0.82, 0.52), (0.85, y_head))

    ax = axes[3]
    panel_label(ax, "d")
    ax.text(
        0,
        0.97,
        "Frozen online policy and declared accounting boundary",
        fontweight="bold",
    )
    rounded_box(ax, (0.04, 0.60), 0.21, 0.20, "Generate to\ncheckpoint", facecolor="#E0F0F0")
    rounded_box(
        ax,
        (0.38, 0.60),
        0.21,
        0.20,
        "MuRAC\n$Q_{stop},Q_{cont}$",
        facecolor="#E4CCD8",
        edgecolor=PALETTE["murac"],
    )
    rounded_box(ax, (0.73, 0.60), 0.21, 0.20, "STOP + finalize\nor CONTINUE", facecolor="#F0E0D0")
    arrow(ax, (0.25, 0.70), (0.38, 0.70))
    arrow(ax, (0.59, 0.70), (0.73, 0.70))
    arrow(ax, (0.84, 0.58), (0.15, 0.58), color=PALETTE["reward"], connectionstyle="arc3,rad=-0.35")
    rounded_box(
        ax,
        (0.07, 0.17),
        0.86,
        0.20,
        "Ledger: reasoning + finalization + hidden capture + features + transfer\n"
        "+ controller + synchronization + cache + queueing",
        facecolor="#F7F8FA",
        edgecolor=PALETTE["fixed"],
        fontsize=6.2,
    )

    fig.text(
        0.5,
        -0.01,
        "Only current-prefix information is available to the deployed controller.",
        ha="center",
        fontsize=6.5,
    )
    save_figure(fig, output_dir / "figure1_method")
    (output_dir / "figure1_method_source.json").write_text(
        json.dumps(
            {
                "type": "schematic",
                "checkpoint_budgets": [128, 256, 512, 1024],
                "continuations_per_prefix": 8,
                "hidden_relative_depths": [0.25, 0.50, 0.75, 1.00],
                "primary_actions": ["STOP", "CONTINUE"],
                "note": "Diagram values are frozen method configuration, not observations.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def cluster_interval(
    rows: list[dict[str, Any]],
    value_key: str,
    *,
    resamples: int = 10_000,
    seed: int = 20260804,
) -> tuple[float, float, float]:
    """Item-clustered percentile interval for a mean."""

    by_item: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_item[str(row["item_id"])].append(float(row[value_key]))
    if not by_item:
        raise ValueError("cluster interval requires rows")
    item_means = np.asarray([np.mean(values) for values in by_item.values()], dtype=float)
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, len(item_means), size=(resamples, len(item_means)))
    bootstrap = item_means[indexes].mean(axis=1)
    return (
        float(item_means.mean()),
        float(np.quantile(bootstrap, 0.025)),
        float(np.quantile(bootstrap, 0.975)),
    )


def validate_final_trajectories(rows: list[dict[str, Any]], expected_items: int) -> None:
    item_ids = {str(row["item_id"]) for row in rows}
    seeds = {int(row["seed"]) for row in rows}
    if len(rows) != expected_items * 2 or len(item_ids) != expected_items or seeds != {0, 1}:
        raise RuntimeError(
            "incomplete frozen trajectories: "
            f"rows={len(rows)}, items={len(item_ids)}, seeds={seeds}"
        )
    if any(str(row.get("derived_split")) != "final_test" for row in rows):
        raise RuntimeError("non-final_test row found in frozen trajectories")


def trajectory_budget_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    for row in rows:
        checkpoints = row["checkpoints"]
        for checkpoint in checkpoints:
            checkpoint_index = int(checkpoint["checkpoint_index"])
            if checkpoint_index >= len(CHECKPOINT_CAPS):
                raise RuntimeError(f"unexpected checkpoint index: {checkpoint_index}")
            values.append(
                {
                    "item_id": row["item_id"],
                    "seed": row["seed"],
                    "checkpoint_index": checkpoint_index,
                    "checkpoint_cap": CHECKPOINT_CAPS[checkpoint_index],
                    "actual_tokens": int(checkpoint["token_budget"]),
                    "natural_terminal": bool(
                        row.get("trajectory_natural_termination")
                        and checkpoint_index == len(checkpoints) - 1
                    ),
                    "correct": float(checkpoint["stop_correct"]),
                }
            )
    return values


def plot_dynamics_figure(artifact_root: Path, output_dir: Path) -> None:
    """External checkpoint accuracy with item-clustered intervals."""

    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.1), sharex=True, sharey=True)
    source_rows: list[dict[str, Any]] = []
    for ax, (model, task, relative) in zip(axes.flat, ROOT_SPECS, strict=True):
        trajectory_path = artifact_root / relative / "merged" / "m1_records.jsonl"
        rows = read_jsonl(trajectory_path)
        validate_final_trajectories(rows, 500 if task == "MATH-500" else 60)
        budget_rows = trajectory_budget_rows(rows)
        grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in budget_rows:
            grouped[int(row["checkpoint_index"])].append(row)
        checkpoint_indexes = sorted(grouped)
        budgets = [CHECKPOINT_CAPS[index] for index in checkpoint_indexes]
        estimates = []
        lower = []
        upper = []
        for checkpoint_index, budget in zip(checkpoint_indexes, budgets, strict=True):
            checkpoint_rows = grouped[checkpoint_index]
            estimate, lo, hi = cluster_interval(checkpoint_rows, "correct")
            estimates.append(estimate)
            lower.append(lo)
            upper.append(hi)
            source_rows.append(
                {
                    "model": model,
                    "task": task,
                    "checkpoint_index": checkpoint_index,
                    "budget": budget,
                    "mean_actual_tokens": float(
                        np.mean([row["actual_tokens"] for row in checkpoint_rows])
                    ),
                    "accuracy": estimate,
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "items": len({row["item_id"] for row in checkpoint_rows}),
                    "trajectories": len(checkpoint_rows),
                    "natural_terminal_trajectories": sum(
                        bool(row["natural_terminal"]) for row in checkpoint_rows
                    ),
                }
            )
        estimates_array = np.asarray(estimates)
        ax.errorbar(
            budgets,
            estimates,
            yerr=(estimates_array - np.asarray(lower), np.asarray(upper) - estimates_array),
            color=PALETTE["murac"],
            marker="o",
            linewidth=1.5,
            markersize=4,
            capsize=2,
        )
        ax.set_title(f"{model}\n{task}", fontsize=7.2, fontweight="bold")
        ax.set_xscale("log", base=2)
        ax.set_xticks(budgets, [str(value) for value in budgets])
        ax.grid(axis="y", color=PALETTE["soft"], linewidth=0.5)
        ax.set_ylim(0, 1)
    for ax in axes[:, 0]:
        ax.set_ylabel("Checkpoint accuracy")
    for ax in axes[-1, :]:
        ax.set_xlabel("Checkpoint token cap")
    for label, ax in zip("abcd", axes.flat, strict=True):
        panel_label(ax, label)
    fig.suptitle(
        "Frozen checkpoint accuracy is evaluated at identical prefixes and finalization rules",
        fontsize=8.2,
        fontweight="bold",
    )
    fig.subplots_adjust(top=0.86, bottom=0.11, hspace=0.40, wspace=0.20)
    save_figure(fig, output_dir / "figure2_checkpoint_dynamics")
    with (output_dir / "figure2_checkpoint_dynamics_source.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(source_rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(source_rows)


def policy_color(method: str) -> str:
    if method == "murac-action-value":
        return PALETTE["murac"]
    if method == "reforc-c0.8":
        return "#2A9D8F"
    if method.startswith("fixed-"):
        return PALETTE["fixed"]
    if method == "lexical-repetition":
        return "#9C755F"
    if method.startswith("lynx"):
        return "#7A5195"
    if method.startswith("conformal"):
        return "#BC5090"
    if method.startswith("learnstop"):
        return "#00876C"
    if method.startswith("terminator"):
        return "#E76F51"
    return PALETTE["reward"]


def policy_marker(method: str) -> str:
    if method == "murac-action-value":
        return "*"
    if method == "reforc-c0.8":
        return "o"
    if method.startswith("lynx"):
        return "s"
    if method.startswith("terminator"):
        return "^"
    if method.startswith("conformal"):
        return "D"
    if method.startswith("learnstop"):
        return "P"
    if method.startswith("fixed-"):
        return "X"
    return "v"


def load_policy_rows(root: Path) -> dict[str, list[dict[str, Any]]]:
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str, int]] = set()
    candidates = sorted(root.glob("*/policy_rows.jsonl")) + sorted(
        root.glob("*/baseline_rows.jsonl")
    )
    if not candidates:
        raise FileNotFoundError(f"no policy rows under {root}")
    for path in candidates:
        for row in read_jsonl(path):
            method = str(row["method"])
            key = (method, str(row["item_id"]), int(row["trajectory_seed"]))
            if key in seen:
                continue
            seen.add(key)
            by_method[method].append(row)
    return dict(by_method)


def plot_policy_figure(artifact_root: Path, output_dir: Path) -> None:
    """Frozen accuracy--token frontiers in four model/task settings."""

    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.8))
    source_rows: list[dict[str, Any]] = []
    legend_handles = []
    legend_labels = []
    for panel_index, (ax, (model, task, relative)) in enumerate(
        zip(axes.flat, ROOT_SPECS, strict=True)
    ):
        root = artifact_root / relative
        comparison_path = root / "primary_comparison.json"
        if not comparison_path.is_file():
            raise FileNotFoundError(comparison_path)
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        selected = [str(comparison["reference_method"]), *map(str, comparison["baseline_methods"])]
        methods = load_policy_rows(root)
        missing = [method for method in selected if method not in methods]
        if missing:
            raise RuntimeError(f"missing frozen methods in {root}: {missing}")
        for method in selected:
            rows = methods[method]
            accuracy, accuracy_low, accuracy_high = cluster_interval(rows, "correct")
            total_tokens, tokens_low, tokens_high = cluster_interval(rows, "total_tokens")
            marker = policy_marker(method)
            size = 65 if marker == "*" else 28
            ax.errorbar(
                total_tokens,
                accuracy,
                xerr=np.asarray([[total_tokens - tokens_low], [tokens_high - total_tokens]]),
                yerr=np.asarray([[accuracy - accuracy_low], [accuracy_high - accuracy]]),
                fmt="none",
                ecolor=policy_color(method),
                elinewidth=0.65,
                capsize=1.5,
                alpha=0.75,
                zorder=2,
            )
            handle = ax.scatter(
                total_tokens,
                accuracy,
                s=size,
                marker=marker,
                color=policy_color(method),
                edgecolor="white",
                linewidth=0.5,
                zorder=4 if marker == "*" else 3,
            )
            short = METHOD_LABELS.get(method, method)
            if panel_index == 0:
                legend_handles.append(handle)
                legend_labels.append(short)
            source_rows.append(
                {
                    "model": model,
                    "task": task,
                    "method": method,
                    "display_method": short,
                    "accuracy": accuracy,
                    "accuracy_ci95_low": accuracy_low,
                    "accuracy_ci95_high": accuracy_high,
                    "mean_total_tokens": total_tokens,
                    "tokens_ci95_low": tokens_low,
                    "tokens_ci95_high": tokens_high,
                    "trajectories": len(rows),
                }
            )
        display_model = "DeepSeek-R1-Distill-\nLlama-8B" if model.startswith("DeepSeek") else model
        ax.set_title(f"{display_model}\n{task}", fontsize=7.0, fontweight="bold")
        ax.set_xlabel("Mean generated-output tokens")
        ax.set_ylabel("Accuracy")
        ax.grid(color=PALETTE["soft"], linewidth=0.45)
        ax.margins(x=0.05, y=0.15)
    for label, ax in zip("abcd", axes.flat, strict=True):
        panel_label(ax, label)
    fig.suptitle(
        "Frozen operating points expose model- and task-dependent accuracy–compute trade-offs",
        fontsize=8.2,
        fontweight="bold",
    )
    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.01),
        fontsize=5.6,
        columnspacing=1.2,
        handletextpad=0.4,
    )
    fig.subplots_adjust(top=0.85, bottom=0.17, hspace=0.58, wspace=0.28)
    save_figure(fig, output_dir / "figure3_policy_frontiers")
    with (output_dir / "figure3_policy_frontiers_source.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(source_rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(source_rows)


def _calibration_bins(
    rows: list[dict[str, Any]], *, bins: int = 10
) -> list[dict[str, float | int]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    scores = np.asarray([float(row["score"]) for row in rows])
    targets = np.asarray([float(row["target"]) for row in rows])
    indexes = np.minimum(np.digitize(scores, edges[1:-1]), bins - 1)
    result: list[dict[str, float | int]] = []
    for index in range(bins):
        selected = indexes == index
        if not np.any(selected):
            continue
        result.append(
            {
                "bin": index,
                "count": int(selected.sum()),
                "mean_score": float(scores[selected].mean()),
                "observed_rate": float(targets[selected].mean()),
            }
        )
    return result


def _mean_policy_point(root: Path, method: str) -> tuple[float, float]:
    rows = load_policy_rows(root).get(method, [])
    if not rows:
        raise RuntimeError(f"missing {method} rows under {root}")
    return (
        float(np.mean([float(row["total_tokens"]) for row in rows])),
        float(np.mean([float(row["correct"]) for row in rows])),
    )


def plot_mechanism_figure(
    artifact_root: Path,
    legacy_policy_root: Path,
    ablation_report_path: Path,
    output_dir: Path,
) -> None:
    """Damage diagnostics, development attribution, and v3 correction sensitivity."""

    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.7))
    source_rows: list[dict[str, Any]] = []
    math_roots = (
        ("Qwen3-8B", "math500-qwen3-8b", PALETTE["murac"]),
        ("DeepSeek-R1-Distill-Llama-8B", "math500-deepseek-r1-distill-llama-8b", "#E76F51"),
    )

    ax = axes[0, 0]
    positions = np.arange(len(math_roots))
    widths = 0.32
    for index, (model, relative, color) in enumerate(math_roots):
        report_path = artifact_root / relative / "murac" / "replay_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        damage = report["prediction_heads"]["damage_short"]
        prevalence = damage["prevalence"]
        auprc = damage["auprc"]
        ax.bar(index - widths / 2, prevalence["estimate"], widths, color=PALETTE["fixed"])
        ax.bar(index + widths / 2, auprc["estimate"], widths, color=color)
        ax.errorbar(
            index + widths / 2,
            auprc["estimate"],
            yerr=np.asarray(
                [[auprc["estimate"] - auprc["lower"]], [auprc["upper"] - auprc["estimate"]]]
            ),
            fmt="none",
            color=PALETTE["ink"],
            capsize=2,
            linewidth=0.8,
        )
        source_rows.extend(
            (
                {
                    "panel": "a",
                    "model": model,
                    "measure": "prevalence",
                    "estimate": prevalence["estimate"],
                    "ci95_low": prevalence["lower"],
                    "ci95_high": prevalence["upper"],
                },
                {
                    "panel": "a",
                    "model": model,
                    "measure": "AUPRC",
                    "estimate": auprc["estimate"],
                    "ci95_low": auprc["lower"],
                    "ci95_high": auprc["upper"],
                },
            )
        )
    ax.set_xticks(positions, ["Qwen3-8B", "DeepSeek-R1\nDistill-Llama-8B"])
    ax.set_ylabel("Rate / AUPRC")
    ax.set_title("Damage AUPRC versus event prevalence", fontweight="bold")
    ax.legend(["Prevalence", "AUPRC"], fontsize=6)
    ax.grid(axis="y", color=PALETTE["soft"], linewidth=0.5)
    panel_label(ax, "a")

    ax = axes[0, 1]
    ax.plot((0, 1), (0, 1), linestyle="--", color=PALETTE["fixed"], linewidth=0.8)
    for model, relative, color in math_roots:
        prediction_path = artifact_root / relative / "murac" / "prediction_rows.jsonl"
        rows = [row for row in read_jsonl(prediction_path) if row.get("head") == "damage_short"]
        binned = _calibration_bins(rows)
        ax.plot(
            [row["mean_score"] for row in binned],
            [row["observed_rate"] for row in binned],
            marker="o",
            markersize=3,
            linewidth=1.2,
            color=color,
            label="Qwen3-8B" if model.startswith("Qwen") else "DeepSeek-Llama-8B",
        )
        for row in binned:
            source_rows.append({"panel": "b", "model": model, **row})
    ax.set_xlabel("Mean predicted damage")
    ax.set_ylabel("Observed damage rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Damage calibration", fontweight="bold")
    ax.legend(fontsize=6)
    ax.grid(color=PALETTE["soft"], linewidth=0.5)
    panel_label(ax, "b")

    ax = axes[1, 0]
    ablation = json.loads(ablation_report_path.read_text(encoding="utf-8"))["variants"]
    variant_map = {
        (0, 0): "damage-both-off",
        (0, 1): "damage-head-off",
        (1, 0): "damage-penalty-off",
        (1, 1): "full",
    }
    matrix = np.zeros((2, 2), dtype=float)
    for (row_index, column_index), name in variant_map.items():
        evaluation = ablation[name]["evaluation"]
        accuracy = float(evaluation["accuracy"]["estimate"])
        tokens = float(evaluation["total_tokens"]["estimate"])
        matrix[row_index, column_index] = accuracy
        source_rows.append(
            {
                "panel": "c",
                "variant": name,
                "damage_head": "on" if row_index else "off",
                "damage_penalty": "on" if column_index else "off",
                "accuracy": accuracy,
                "mean_total_tokens": tokens,
            }
        )
    ax.imshow(
        matrix,
        cmap="Blues",
        vmin=max(0.0, float(matrix.min()) - 0.05),
        vmax=float(matrix.max()) + 0.03,
    )
    for (row_index, column_index), name in variant_map.items():
        evaluation = ablation[name]["evaluation"]
        ax.text(
            column_index,
            row_index,
            (
                f"{evaluation['accuracy']['estimate'] * 100:.1f}%\n"
                f"{evaluation['total_tokens']['estimate']:.0f} tok"
            ),
            ha="center",
            va="center",
            color="white" if matrix[row_index, column_index] > matrix.mean() else PALETTE["ink"],
            fontsize=6.5,
        )
    ax.set_xticks((0, 1), ("Penalty off", "Penalty on"))
    ax.set_yticks((0, 1), ("Head off", "Head on"))
    ax.set_title("Development damage 2x2", fontweight="bold")
    panel_label(ax, "c")

    ax = axes[1, 1]
    for model, relative, color in math_roots:
        old_point = _mean_policy_point(legacy_policy_root / relative, "murac-action-value")
        new_point = _mean_policy_point(artifact_root / relative, "murac-action-value")
        ax.scatter(*old_point, marker="o", s=28, facecolor="white", edgecolor=color, linewidth=1.2)
        ax.scatter(*new_point, marker="*", s=75, color=color, edgecolor="white", linewidth=0.5)
        arrow(ax, old_point, new_point, color=color)
        short = "Qwen" if model.startswith("Qwen") else "DeepSeek"
        ax.text(new_point[0], new_point[1], f"  {short} v3", va="center", fontsize=6.2)
        source_rows.extend(
            (
                {
                    "panel": "d",
                    "model": model,
                    "version": "withdrawn-v2",
                    "mean_total_tokens": old_point[0],
                    "accuracy": old_point[1],
                },
                {
                    "panel": "d",
                    "model": model,
                    "version": "causal-v3",
                    "mean_total_tokens": new_point[0],
                    "accuracy": new_point[1],
                },
            )
        )
    ax.set_xlabel("Mean generated-output tokens")
    ax.set_ylabel("Accuracy")
    ax.set_title("Causal repair sensitivity", fontweight="bold")
    ax.grid(color=PALETTE["soft"], linewidth=0.5)
    panel_label(ax, "d")

    fig.suptitle(
        "Mechanism evidence is exploratory and sensitive to causal feature construction",
        fontsize=8.2,
        fontweight="bold",
    )
    fig.subplots_adjust(top=0.87, bottom=0.11, hspace=0.42, wspace=0.34)
    save_figure(fig, output_dir / "figure4_mechanism")
    fields = sorted({key for row in source_rows for key in row})
    with (output_dir / "figure4_mechanism_source.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(source_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("artifacts/final"),
        help="Root containing frozen policy and comparison artifact directories.",
    )
    parser.add_argument(
        "--trajectory-root",
        type=Path,
        default=Path("artifacts/final"),
        help="Root containing the immutable M1 trajectory directories.",
    )
    parser.add_argument(
        "--legacy-policy-root",
        type=Path,
        default=Path("artifacts/final"),
        help="Root containing withdrawn v2 policies for correction-sensitivity display.",
    )
    parser.add_argument(
        "--ablation-report",
        type=Path,
        default=Path(
            "artifacts/corrective-v3/ablation-matrix-qwen3-8b/ablation_matrix_report.json"
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("paper/figures"))
    parser.add_argument(
        "--figures",
        nargs="+",
        choices=("method", "dynamics", "policy", "mechanism", "all"),
        default=("all",),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    requested = (
        {"method", "dynamics", "policy", "mechanism"}
        if "all" in args.figures
        else set(args.figures)
    )
    if "method" in requested:
        plot_method_figure(args.output_dir)
    if "dynamics" in requested:
        plot_dynamics_figure(args.trajectory_root, args.output_dir)
    if "policy" in requested:
        plot_policy_figure(args.artifact_root, args.output_dir)
    if "mechanism" in requested:
        plot_mechanism_figure(
            args.artifact_root,
            args.legacy_policy_root,
            args.ablation_report,
            args.output_dir,
        )


if __name__ == "__main__":
    main()
