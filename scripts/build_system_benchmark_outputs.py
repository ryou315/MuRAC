"""Build manuscript systems tables, source data, figure, and paired comparisons."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METHOD_ORDER = [
    "murac-open-loop-v4",
    "reforc-c0.8",
    "lynx-c0.8",
    "fixed-512",
    "fixed-1024",
]
LABELS = {
    "murac-open-loop-v4": "MuRAC open-loop surrogate",
    "reforc-c0.8": "Re-FORC-style forecaster",
    "lynx-c0.8": "LYNX-style fixed-checkpoint probe",
    "fixed-512": "Fixed 512",
    "fixed-1024": "Fixed 1024",
}
COLORS = {
    "murac-open-loop-v4": "#C84E4B",
    "reforc-c0.8": "#4C78A8",
    "lynx-c0.8": "#72B7B2",
    "fixed-512": "#A0A0A0",
    "fixed-1024": "#595959",
}


def _read_rows(root: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (root / "request_rows.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def _paired_interval(rows: list[dict[str, Any]], baseline: str, metric: str) -> dict[str, float]:
    reference = "murac-open-loop-v4"
    by_method = {
        method: {str(row["item_id"]): float(row[metric]) for row in rows if row["policy"] == method}
        for method in (reference, baseline)
    }
    item_ids = sorted(set(by_method[reference]) & set(by_method[baseline]))
    differences = np.asarray(
        [by_method[reference][item] - by_method[baseline][item] for item in item_ids],
        np.float64,
    )
    rng = np.random.default_rng(20260804)
    samples = differences[rng.integers(0, len(differences), size=(10_000, len(differences)))]
    estimates = samples.mean(axis=1)
    return {
        "estimate": float(differences.mean()),
        "lower": float(np.quantile(estimates, 0.025)),
        "upper": float(np.quantile(estimates, 0.975)),
    }


def _roots(system_root: Path) -> dict[tuple[str, str], Path]:
    return {
        ("Qwen3-8B", "Batch 1"): system_root / "qwen3-8b" / "batch1",
        ("Qwen3-8B", "4 replicas"): system_root / "qwen3-8b" / "concurrent4",
        ("DeepSeek-R1-Distill-Llama-8B", "Batch 1"): (
            system_root / "deepseek-r1-distill-llama-8b" / "batch1"
        ),
        ("DeepSeek-R1-Distill-Llama-8B", "4 replicas"): (
            system_root / "deepseek-r1-distill-llama-8b" / "concurrent4"
        ),
    }


def _collect(system_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source_rows: list[dict[str, Any]] = []
    comparisons: dict[str, Any] = {}
    for (model, regime), root in _roots(system_root).items():
        report = json.loads((root / "systems_report.json").read_text(encoding="utf-8"))
        requests = _read_rows(root)
        key = f"{model}|{regime}"
        comparisons[key] = {}
        for method in METHOD_ORDER:
            values = report["methods"][method]
            source_rows.append(
                {
                    "model": model,
                    "regime": regime,
                    "method": LABELS[method],
                    "method_id": method,
                    "requests": values["requests"],
                    "mean_latency_ms": values["mean_end_to_end_ms"]["estimate"],
                    "mean_latency_ci_low": values["mean_end_to_end_ms"]["lower"],
                    "mean_latency_ci_high": values["mean_end_to_end_ms"]["upper"],
                    "p95_latency_ms": values["p95_end_to_end_ms"]["estimate"],
                    "p99_latency_ms": values["p99_end_to_end_ms"]["estimate"],
                    "throughput_requests_s": values["throughput_requests_per_second"],
                    "mean_reasoning_tokens": values["mean_reasoning_tokens"],
                    "mean_total_tokens": values["mean_total_tokens"],
                    "mean_energy_joules": values["mean_energy_joules"]["estimate"],
                    "energy_ci_low": values["mean_energy_joules"]["lower"],
                    "energy_ci_high": values["mean_energy_joules"]["upper"],
                    "peak_memory_gib": values["peak_memory_bytes"] / 2**30,
                    "item_count": 24,
                    "bootstrap_seed": 20260804,
                    "interval_method": "item bootstrap; one request per item and policy",
                    "code_commit": report["code_commit"],
                    **values["component_mean_ms"],
                }
            )
        for baseline in METHOD_ORDER[1:]:
            comparisons[key][baseline] = {
                metric: _paired_interval(requests, baseline, metric)
                for metric in ("end_to_end_ms", "energy_joules", "total_tokens")
            }
    return source_rows, comparisons


def _write_table(rows: list[dict[str, Any]], output: Path) -> None:
    selected = [row for row in rows if row["method_id"] in set(METHOD_ORDER)]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Integrated RTX 5090 serving benchmark on the frozen 24-item "
        r"systems subset. Latency is seconds/request; energy is raw board "
        r"kJ/request. Four-replica throughput uses four GPUs. P95 is the "
        r"empirical request percentile and can fall below the arithmetic mean "
        r"for a right-skewed sample with an extreme slow request.}",
        r"\label{tab:systems}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllrrrrr}",
        r"\toprule",
        r"Model & Regime & Policy & Mean latency & P95 latency & Throughput & "
        r"Reasoning tokens & Energy \\",
        r"\midrule",
    ]
    for row in selected:
        model = "Qwen3-8B" if row["model"] == "Qwen3-8B" else "DeepSeek-R1-Distill-Llama-8B"
        lines.append(
            f"{model} & {row['regime']} & {row['method']} & "
            f"{row['mean_latency_ms'] / 1000:.2f} & {row['p95_latency_ms'] / 1000:.2f} & "
            f"{row['throughput_requests_s']:.3f} & {row['mean_reasoning_tokens']:.1f} & "
            f"{row['mean_energy_joules'] / 1000:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", "}", r"\end{table}"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_figure(rows: list[dict[str, Any]], output: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.2))
    for ax, model, panel in zip(
        axes[0], ("Qwen3-8B", "DeepSeek-R1-Distill-Llama-8B"), ("a", "b"), strict=True
    ):
        selected = [row for row in rows if row["model"] == model and row["regime"] == "Batch 1"]
        x = np.arange(len(selected))
        means = np.asarray([row["mean_latency_ms"] / 1000 for row in selected])
        lower = means - np.asarray([row["mean_latency_ci_low"] / 1000 for row in selected])
        upper = np.asarray([row["mean_latency_ci_high"] / 1000 for row in selected]) - means
        ax.bar(x, means, color=[COLORS[row["method_id"]] for row in selected])
        ax.errorbar(x, means, yerr=np.stack((lower, upper)), fmt="none", color="black", capsize=2)
        ax.set_xticks(
            x,
            [row["method"].replace("Fixed ", "F") for row in selected],
            rotation=28,
            ha="right",
        )
        ax.set_ylabel("Mean latency (s/request)")
        title = "Qwen3-8B batch 1" if panel == "a" else "DeepSeek-R1 batch 1"
        ax.set_title(title, fontweight="bold")
        ax.text(-0.14, 1.04, panel, transform=ax.transAxes, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 0]
    width = 0.36
    x = np.arange(len(METHOD_ORDER))
    for offset, model in ((-width / 2, "Qwen3-8B"), (width / 2, "DeepSeek-R1-Distill-Llama-8B")):
        selected = {
            row["method_id"]: row
            for row in rows
            if row["model"] == model and row["regime"] == "4 replicas"
        }
        ax.bar(
            x + offset,
            [selected[method]["throughput_requests_s"] for method in METHOD_ORDER],
            width,
            label="Qwen3-8B" if model == "Qwen3-8B" else "DeepSeek-R1",
        )
    ax.set_xticks(
        x,
        [LABELS[value].replace("Fixed ", "F") for value in METHOD_ORDER],
        rotation=28,
        ha="right",
    )
    ax.set_ylabel("Throughput (requests/s)")
    ax.set_title("Four-replica throughput", fontweight="bold")
    ax.legend(frameon=False, fontsize=6)
    ax.text(-0.14, 1.04, "c", transform=ax.transAxes, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    component_names = [
        "prefill_ms",
        "decode_ms",
        "finalization_ms",
        "feature_ms",
        "controller_ms",
        "synchronization_and_cache_ms",
    ]
    component_labels = ["Prefill", "Decode", "Finalize", "Features", "Controller", "Other/sync"]
    selected = [
        row
        for row in rows
        if row["regime"] == "Batch 1" and row["method_id"] == "murac-open-loop-v4"
    ]
    bottom = np.zeros(len(selected))
    for name, label in zip(component_names, component_labels, strict=True):
        values = np.asarray([row[name] / 1000 for row in selected])
        ax.bar(["Qwen3-8B", "DeepSeek-R1"], values, bottom=bottom, label=label)
        bottom += values
    ax.set_ylabel("Mean component time (s)")
    ax.set_title("MuRAC open-loop surrogate service decomposition", fontweight="bold")
    ax.legend(frameon=False, fontsize=5.5, ncol=2)
    ax.text(-0.14, 1.04, "d", transform=ax.transAxes, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Integrated serving exposes policy- and model-specific systems trade-offs",
        fontweight="bold",
    )
    fig.subplots_adjust(top=0.90, bottom=0.11, hspace=0.88, wspace=0.30)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    svg_path = output.with_suffix(".svg")
    fig.savefig(svg_path, bbox_inches="tight")
    svg_text = svg_path.read_text(encoding="utf-8")
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_text.splitlines()) + "\n",
        encoding="utf-8",
    )
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system-root", type=Path, required=True)
    parser.add_argument("--paper-root", type=Path, required=True)
    parser.add_argument("--analysis-output", type=Path, required=True)
    parser.add_argument("--audit-source-copy", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    rows, comparisons = _collect(args.system_root)
    source_path = args.paper_root / "figures" / "figure5_systems_source.csv"
    source_path.parent.mkdir(parents=True, exist_ok=True)
    with source_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    args.audit_source_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_path, args.audit_source_copy)
    args.analysis_output.parent.mkdir(parents=True, exist_ok=True)
    args.analysis_output.write_text(
        json.dumps(comparisons, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_table(rows, args.paper_root / "tables" / "table_system_results.tex")
    _write_figure(rows, args.paper_root / "figures" / "figure5_systems")
    figure_stem = args.paper_root / "figures" / "figure5_systems"
    outputs = [
        source_path,
        args.audit_source_copy,
        args.paper_root / "tables" / "table_system_results.tex",
        *[figure_stem.with_suffix(suffix) for suffix in (".pdf", ".svg", ".png", ".tiff")],
        args.analysis_output,
    ]
    manifest = {
        "status": "pass",
        "canonical_source": source_path.as_posix(),
        "canonical_source_sha256": _sha256(source_path),
        "current_source_copies": [
            {"path": path.as_posix(), "sha256": _sha256(path)}
            for path in (source_path, args.audit_source_copy)
        ],
        "row_count": len(rows),
        "outputs": [
            {"path": path.as_posix(), "sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in outputs
        ],
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "ok", "rows": len(rows), "comparisons": len(comparisons)}))


if __name__ == "__main__":
    main()
