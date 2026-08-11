"""Plot long-budget damage reliability from the accepted reviewer-v5 report.

Figure contract
---------------
Core conclusion: longer-horizon damage scores are poorly calibrated and their
low absolute AUPRC should not be mistaken for reliable event probabilities.
Archetype: quantitative 2x2 grid (model by adjacent horizon transition).
Backend/export: Python/matplotlib only; editable SVG/PDF plus PNG and LZW TIFF.
Review risk: the figure is descriptive, uses only exact start-checkpoint states,
and does not pool controller-training seeds as independent observations.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

SEEDS = (20260804, 20260811, 20260818, 20260825, 20260901)
PANELS = (
    ("math500-qwen3-8b", "Qwen3-8B", "1024_to_2048", "1024 to 2048"),
    ("math500-qwen3-8b", "Qwen3-8B", "2048_to_4096", "2048 to 4096"),
    (
        "math500-deepseek-r1-distill-llama-8b",
        "DeepSeek-R1-Distill-Llama-8B",
        "1024_to_2048",
        "1024 to 2048",
    ),
    (
        "math500-deepseek-r1-distill-llama-8b",
        "DeepSeek-R1-Distill-Llama-8B",
        "2048_to_4096",
        "2048 to 4096",
    ),
)


def read_report(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("status") != "ok":
        raise RuntimeError("long-budget report is not complete")
    return value


def build_source_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    predictability = report.get("predictability", {})
    for job, model, transition, transition_label in PANELS:
        job_report = predictability.get(job)
        if not isinstance(job_report, dict):
            raise RuntimeError(f"missing predictability job: {job}")
        five_seed = job_report.get("five_seed_summary", {}).get(transition, {})
        prevalence = five_seed.get("prevalence", {})
        auprc = five_seed.get("auprc", {})
        for seed in SEEDS:
            seed_report = job_report.get(str(seed), {}).get(transition, {})
            bins = seed_report.get("reliability_bins")
            if not isinstance(bins, list) or len(bins) != 10:
                raise RuntimeError(f"invalid reliability bins: {job}/{transition}/{seed}")
            for bin_row in bins:
                rows.append(
                    {
                        "job": job,
                        "model": model,
                        "transition": transition,
                        "transition_label": transition_label,
                        "training_seed": seed,
                        "bin": int(bin_row["bin"]),
                        "bin_lower": float(bin_row["lower"]),
                        "bin_upper": float(bin_row["upper"]),
                        "count": int(bin_row["count"]),
                        "mean_score": bin_row["mean_score"],
                        "empirical_rate": bin_row["empirical_rate"],
                        "prevalence_mean": prevalence.get("mean"),
                        "auprc_mean": auprc.get("mean"),
                        "auprc_sample_sd": auprc.get("sample_sd"),
                    }
                )
    return rows


def write_source_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        raise ValueError("reliability source rows are empty")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows: list[dict[str, Any]], output_prefix: Path) -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.linewidth": 0.7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    colors = ("#2F6690", "#5B8DB8", "#66A182", "#9C6B9A", "#D0805C")
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(183 / 25.4, 128 / 25.4),
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )
    panel_letters = "abcd"
    for panel_index, (panel, panel_spec) in enumerate(zip(axes.flat, PANELS, strict=True)):
        job, model, transition, transition_label = panel_spec
        panel_rows = [
            row
            for row in rows
            if row["job"] == job and row["transition"] == transition
        ]
        observations = set()
        for color, seed in zip(colors, SEEDS, strict=True):
            seed_rows = [
                row
                for row in panel_rows
                if int(row["training_seed"]) == seed and int(row["count"]) > 0
            ]
            seed_rows.sort(key=lambda row: int(row["bin"]))
            observations.add(sum(int(row["count"]) for row in seed_rows))
            x = [float(row["mean_score"]) for row in seed_rows]
            y = [float(row["empirical_rate"]) for row in seed_rows]
            sizes = [12.0 + 1.7 * math.sqrt(int(row["count"])) for row in seed_rows]
            panel.plot(x, y, color=color, linewidth=0.8, alpha=0.8, zorder=2)
            panel.scatter(
                x,
                y,
                s=sizes,
                facecolor=color,
                edgecolor="white",
                linewidth=0.35,
                alpha=0.9,
                zorder=3,
            )
        if len(observations) != 1:
            raise RuntimeError(f"training seeds changed evaluation count: {job}/{transition}")
        sample_count = observations.pop()
        first = panel_rows[0]
        auprc_mean = float(first["auprc_mean"])
        auprc_sd = float(first["auprc_sample_sd"])
        prevalence = float(first["prevalence_mean"])
        panel.plot([0, 1], [0, 1], color="#777777", linestyle="--", linewidth=0.8, zorder=1)
        panel.set_xlim(0, 1)
        panel.set_ylim(0, 1)
        panel.set_aspect("equal", adjustable="box")
        panel.set_xticks((0, 0.25, 0.5, 0.75, 1.0))
        panel.set_yticks((0, 0.25, 0.5, 0.75, 1.0))
        panel.grid(color="#E6E6E6", linewidth=0.45, zorder=0)
        panel.set_title(f"{model}\n{transition_label} tokens", fontsize=7.3, pad=3)
        panel.text(
            0.03,
            0.95,
            f"n={sample_count}; prev.={prevalence:.3f}\nAUPRC={auprc_mean:.3f} +/- {auprc_sd:.3f}",
            ha="left",
            va="top",
            transform=panel.transAxes,
            fontsize=6.2,
            color="#333333",
        )
        panel.text(
            0.96,
            0.97,
            panel_letters[panel_index],
            transform=panel.transAxes,
            fontsize=8,
            fontweight="bold",
            va="top",
            ha="right",
        )
    fig.supxlabel("Mean predicted damage probability within score bin", fontsize=7.5, y=0.08)
    fig.supylabel("Empirical harmful-transition rate", fontsize=7.5, x=0.04)
    handles = [
        Line2D(
            [0],
            [0],
            color=color,
            marker="o",
            markersize=4,
            linewidth=0.9,
            label=str(seed),
        )
        for color, seed in zip(colors, SEEDS, strict=True)
    ]
    fig.legend(
        handles=handles,
        title="Controller-training seed",
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.005),
        fontsize=6.4,
        title_fontsize=6.6,
        handlelength=1.5,
        columnspacing=1.1,
    )
    fig.text(0.985, 0.012, "Marker area is proportional to bin count", ha="right", fontsize=5.8)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.93, bottom=0.16, wspace=0.18, hspace=0.28)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(
        output_prefix.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--source-csv", required=True, type=Path)
    parser.add_argument("--output-prefix", required=True, type=Path)
    args = parser.parse_args()
    report = read_report(args.report.resolve())
    rows = build_source_rows(report)
    write_source_csv(rows, args.source_csv.resolve())
    plot(rows, args.output_prefix.resolve())
    print(json.dumps({"status": "ok", "source_rows": len(rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
