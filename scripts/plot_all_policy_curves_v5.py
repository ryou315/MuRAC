"""Plot Route-B learned-policy curves from the audited non-GPQA source."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

plt.switch_backend("Agg")

MODELS = ("Qwen3-8B", "DeepSeek-R1-Distill-Llama-8B")
DATASETS = ("MATH-500", "AIME 2024--2025")
METHODS: dict[str, dict[str, Any]] = {
    "murac_open_loop": {
        "short": "MuRAC open-loop surrogate",
        "color": "#0F4D92",
        "marker": "o",
        "linestyle": "-",
    },
    "reforc_shared_forecaster": {
        "short": "Re-FORC-style forecaster",
        "color": "#2A9D8F",
        "marker": "s",
        "linestyle": "--",
    },
    "lynx_fixed_probe": {
        "short": "LYNX-style probe",
        "color": "#7A5195",
        "marker": "^",
        "linestyle": "-.",
    },
    "terminator_checkpoint_adaptation": {
        "short": "TERMINATOR-style adapter",
        "color": "#E76F51",
        "marker": "D",
        "linestyle": ":",
    },
    "conformal_fixed_probe": {
        "short": "Conformal-Thinking-style rule",
        "color": "#BC5090",
        "marker": "P",
        "linestyle": "-",
    },
    "learnstop_scalar": {
        "short": "LearnStop-style stopper",
        "color": "#6B8E23",
        "marker": "X",
        "linestyle": "--",
    },
}
Y_LIMITS = {
    "MATH-500": (5.0, 60.0),
    "AIME 2024--2025": (-0.1, 3.0),
}


def apply_style() -> None:
    """Apply the exclusive Python publication style with editable vector text."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["svg.hashsalt"] = "murac-route-b-v6"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = 6.5
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.linewidth"] = 0.75
    plt.rcParams["legend.frameon"] = False
    plt.rcParams["xtick.major.width"] = 0.7
    plt.rcParams["ytick.major.width"] = 0.7


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_svg(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text(
        "\n".join(line.rstrip() for line in lines) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def save_figure(fig: plt.Figure, base: Path, *, include_tiff: bool) -> list[Path]:
    base.parent.mkdir(parents=True, exist_ok=True)
    outputs = [base.with_suffix(ext) for ext in (".svg", ".pdf", ".png")]
    fig.savefig(
        outputs[0],
        bbox_inches="tight",
        metadata={"Date": None, "Creator": "MuRAC Route-B figure pipeline"},
    )
    normalize_svg(outputs[0])
    fig.savefig(
        outputs[1],
        bbox_inches="tight",
        metadata={
            "CreationDate": None,
            "ModDate": None,
            "Creator": "MuRAC Route-B figure pipeline",
        },
    )
    fig.savefig(outputs[2], dpi=300, bbox_inches="tight")
    if include_tiff:
        tiff = base.with_suffix(".tiff")
        fig.savefig(
            tiff,
            dpi=600,
            bbox_inches="tight",
            pil_kwargs={"compression": "tiff_lzw"},
        )
        outputs.append(tiff)
    plt.close(fig)
    return outputs


def finite_float(row: dict[str, str], key: str) -> float:
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"non-finite value in {key}: {row[key]!r}")
    return value


def read_curve_source(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        raw = list(csv.DictReader(handle))
    expected_points = 136
    if len(raw) != expected_points:
        raise RuntimeError(
            f"expected {expected_points} audited non-GPQA curve points, found {len(raw)}"
        )
    if any("gpqa" in " ".join(row.values()).casefold() for row in raw):
        raise RuntimeError("Route-B curve source contains GPQA material")
    rows: list[dict[str, Any]] = []
    for row in raw:
        family = row["method_family"]
        if family not in METHODS:
            raise RuntimeError(f"unexpected method family: {family}")
        parsed: dict[str, Any] = dict(row)
        parsed.update(
            {
                "point_index": int(row["point_index"]),
                "selected": row["selected"] == "True",
                "accuracy": finite_float(row, "accuracy") * 100.0,
                "accuracy_low": finite_float(row, "accuracy_ci95_low") * 100.0,
                "accuracy_high": finite_float(row, "accuracy_ci95_high") * 100.0,
                "tokens": finite_float(row, "mean_total_tokens"),
                "tokens_low": finite_float(row, "tokens_ci95_low"),
                "tokens_high": finite_float(row, "tokens_ci95_high"),
            }
        )
        rows.append(parsed)

    expected = {
        (model, dataset, family)
        for model in MODELS
        for dataset in DATASETS
        for family in METHODS
    }
    actual = {(row["model"], row["dataset"], row["method_family"]) for row in rows}
    if actual != expected:
        raise RuntimeError(
            f"curve group mismatch: missing={expected-actual}, extra={actual-expected}"
        )
    for group in expected:
        selected = [
            row
            for row in rows
            if (row["model"], row["dataset"], row["method_family"]) == group
            and row["selected"]
        ]
        if len(selected) != 1:
            raise RuntimeError(f"expected one selected point for {group}, found {len(selected)}")
    return rows


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def group_rows(
    rows: list[dict[str, Any]], model: str, dataset: str, family: str
) -> list[dict[str, Any]]:
    return sorted(
        (
            row
            for row in rows
            if row["model"] == model
            and row["dataset"] == dataset
            and row["method_family"] == family
        ),
        key=lambda row: row["point_index"],
    )


def draw_curve(
    ax: plt.Axes,
    points: list[dict[str, Any]],
    family: str,
    *,
    show_all_intervals: bool,
) -> None:
    style = METHODS[family]
    x = np.asarray([point["tokens"] for point in points])
    y = np.asarray([point["accuracy"] for point in points])
    if show_all_intervals:
        xerr = np.asarray(
            [
                [point["tokens"] - point["tokens_low"] for point in points],
                [point["tokens_high"] - point["tokens"] for point in points],
            ]
        )
        yerr = np.asarray(
            [
                [point["accuracy"] - point["accuracy_low"] for point in points],
                [point["accuracy_high"] - point["accuracy"] for point in points],
            ]
        )
        ax.errorbar(
            x,
            y,
            xerr=xerr,
            yerr=yerr,
            fmt="none",
            ecolor=style["color"],
            elinewidth=0.35,
            capsize=0.8,
            alpha=0.18,
            zorder=1,
        )
    ax.plot(
        x,
        y,
        color=style["color"],
        linestyle=style["linestyle"],
        linewidth=1.0,
        marker=style["marker"],
        markersize=2.6,
        markeredgewidth=0.35,
        markeredgecolor="white",
        zorder=3,
    )
    selected = [point for point in points if point["selected"]]
    point = selected[0]
    ax.scatter(
        point["tokens"],
        point["accuracy"],
        s=39,
        marker="*",
        color=style["color"],
        edgecolor="#1A1A1A",
        linewidth=0.65,
        zorder=5,
    )


def style_panel(ax: plt.Axes, model: str, dataset: str) -> None:
    ax.set_xlim(100, 1180)
    ax.set_ylim(*Y_LIMITS[dataset])
    ax.grid(color="#D8D8D8", linewidth=0.35, alpha=0.75)
    ax.set_axisbelow(True)
    ax.set_xlabel("Mean generated-output tokens")
    ax.set_ylabel("Accuracy (%)")
    model_label = "DeepSeek-R1-Distill-Llama-8B" if model.startswith("DeepSeek") else model
    ax.text(
        0.02,
        0.97,
        model_label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.6,
        color="#4D4D4D",
    )


def legend_handles() -> tuple[list[Any], list[str]]:
    handles: list[Any] = []
    labels: list[str] = []
    for _family, style in METHODS.items():
        handles.append(
            mlines.Line2D(
                [],
                [],
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=1.0,
                markersize=4,
            )
        )
        labels.append(style["short"])
    handles.append(
        mlines.Line2D(
            [],
            [],
            color="white",
            marker="*",
            markeredgecolor="#1A1A1A",
            linestyle="none",
            markersize=7,
        )
    )
    labels.append("Development/calibration-selected point")
    return handles, labels


def make_main_figure(rows: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.20, 5.55))
    for row_index, model in enumerate(MODELS):
        for column_index, dataset in enumerate(DATASETS):
            ax = axes[row_index, column_index]
            for family in METHODS:
                draw_curve(
                    ax,
                    group_rows(rows, model, dataset, family),
                    family,
                    show_all_intervals=True,
                )
            style_panel(ax, model, dataset)
            if row_index == 0:
                ax.set_title(dataset, fontsize=7.2, fontweight="bold", pad=7)
            panel_label(ax, "abcd"[row_index * 2 + column_index])
    handles, labels = legend_handles()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.008),
        fontsize=5.0,
        columnspacing=0.85,
        handletextpad=0.35,
    )
    fig.subplots_adjust(left=0.08, right=0.99, top=0.92, bottom=0.16, wspace=0.32, hspace=0.35)
    return save_figure(fig, output_dir / "figure3_policy_frontiers", include_tiff=True)


def make_supplement_figures(
    rows: list[dict[str, Any]], output_dir: Path
) -> list[Path]:
    outputs: list[Path] = []
    for family, style in METHODS.items():
        apply_style()
        fig, axes = plt.subplots(2, 2, figsize=(7.20, 5.20))
        for row_index, model in enumerate(MODELS):
            for column_index, dataset in enumerate(DATASETS):
                ax = axes[row_index, column_index]
                draw_curve(
                    ax,
                    group_rows(rows, model, dataset, family),
                    family,
                    show_all_intervals=True,
                )
                style_panel(ax, model, dataset)
                if row_index == 0:
                    ax.set_title(dataset, fontsize=7.2, fontweight="bold", pad=7)
                panel_label(ax, "abcd"[row_index * 2 + column_index])
        fig.suptitle(style["short"], fontsize=8.0, fontweight="bold", y=0.985)
        selected_handle = mlines.Line2D(
            [],
            [],
            color=style["color"],
            marker="*",
            markeredgecolor="#1A1A1A",
            linestyle="none",
            markersize=7,
        )
        fig.legend(
            [selected_handle],
            ["Development/calibration-selected point"],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.008),
            fontsize=5.5,
        )
        fig.subplots_adjust(
            left=0.08,
            right=0.99,
            top=0.90,
            bottom=0.12,
            wspace=0.30,
            hspace=0.34,
        )
        outputs.extend(
            save_figure(
                fig,
                output_dir / f"supplement_curve_{family}",
                include_tiff=False,
            )
        )
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--curve-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--current-source-copy",
        type=Path,
        action="append",
        default=[],
        help="Additional current source aliases that must be byte-identical to --curve-source.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_curve_source(args.curve_source)
    main_outputs = make_main_figure(rows, args.output_dir)
    supplement_outputs = make_supplement_figures(rows, args.output_dir)
    source_copy = args.output_dir / "figure3_policy_frontiers_source.csv"
    source_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.curve_source, source_copy)
    current_source_copies = [source_copy]
    for additional_copy in args.current_source_copy:
        additional_copy.parent.mkdir(parents=True, exist_ok=True)
        if additional_copy.resolve() == source_copy.resolve():
            continue
        if additional_copy.resolve() != args.curve_source.resolve():
            shutil.copyfile(args.curve_source, additional_copy)
        current_source_copies.append(additional_copy)
    outputs = [*main_outputs, *supplement_outputs, *current_source_copies]
    manifest = {
        "status": "pass",
        "backend": "Python/matplotlib only",
        "source": args.curve_source.as_posix(),
        "source_sha256": sha256(args.curve_source),
        "current_source_copies": [
            {"path": path.as_posix(), "sha256": sha256(path)}
            for path in current_source_copies
        ],
        "point_count": len(rows),
        "curve_group_count": 24,
        "selected_point_count": sum(bool(row["selected"]) for row in rows),
        "main_panel_count": 4,
        "supplement_figure_count": 6,
        "interval": "item-clustered percentile bootstrap stored in source",
        "line_semantics": (
            "Lines connect ordered prespecified grid points and do not imply "
            "interpolation between policies."
        ),
        "outputs": [
            {"path": path.as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size}
            for path in outputs
        ],
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "pass", "outputs": len(outputs)}, sort_keys=True))


if __name__ == "__main__":
    main()
