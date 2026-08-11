"""Build traceable TeX tables for the final reviewer-v5 result reports."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

JOB_ORDER = (
    "math500-qwen3-8b",
    "math500-deepseek-r1-distill-llama-8b",
    "aime-2024-2025-qwen3-8b",
    "aime-2024-2025-deepseek-r1-distill-llama-8b",
)

MODEL_TEX = {
    "Qwen3-8B": "Qwen3-8B",
    "DeepSeek-R1-Distill-Llama-8B": "DeepSeek-R1-Distill-Llama-8B",
}

MODEL_TEX_SHORT = {
    "Qwen3-8B": "Qwen",
    "DeepSeek-R1-Distill-Llama-8B": "DeepSeek",
}

DATASET_TEX = {
    "MATH-500": "MATH-500",
    "AIME 2024--2025": "AIME 2024--2025",
}


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"YAML root must be a mapping: {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if number == number and abs(number) != float("inf") else None


def numeric_interval(
    interval: dict[str, Any], *, scale: float = 1.0, digits: int = 1, suffix: str = ""
) -> str:
    values = [finite(interval.get(key)) for key in ("estimate", "lower", "upper")]
    if any(value is None for value in values):
        return "NA"
    estimate, lower, upper = (float(value) for value in values)
    return (
        f"{scale * estimate:.{digits}f} "
        f"[{scale * lower:.{digits}f}, {scale * upper:.{digits}f}]{suffix}"
    )


def percent_interval(interval: dict[str, Any]) -> str:
    return numeric_interval(interval, scale=100.0, digits=1, suffix=r"\%")


def estimate_and_bounds(
    interval: dict[str, Any], *, scale: float = 1.0, digits: int = 1, suffix: str = ""
) -> tuple[str, str]:
    values = [finite(interval.get(key)) for key in ("estimate", "lower", "upper")]
    if any(value is None for value in values):
        return "NA", "NA"
    estimate, lower, upper = (float(value) for value in values)
    return (
        f"{scale * estimate:.{digits}f}{suffix}",
        f"[{scale * lower:.{digits}f}, {scale * upper:.{digits}f}]{suffix}",
    )


def mean_sd(summary: dict[str, Any], *, scale: float = 1.0, digits: int = 3) -> str:
    mean = finite(summary.get("mean"))
    sample_sd = finite(summary.get("sample_sd"))
    if mean is None or sample_sd is None:
        return "NA"
    return f"{scale * mean:.{digits}f} $\\pm$ {scale * sample_sd:.{digits}f}"


def tex_rows(rows: list[list[str]]) -> str:
    return "\n".join(" & ".join(row) + r" \\" for row in rows)


def job_metadata(manifest: dict[str, Any], job_name: str) -> tuple[str, str]:
    jobs = manifest.get("jobs")
    if not isinstance(jobs, dict) or job_name not in jobs:
        raise ValueError(f"long-budget manifest lacks job: {job_name}")
    job = jobs[job_name]
    model = str(job["model"])
    dataset = str(job["dataset"])
    if model not in MODEL_TEX or dataset not in DATASET_TEX:
        raise ValueError(f"unrecognized job metadata: {job_name}")
    return model, dataset


def build_tables(
    long_manifest_path: Path,
    long_report_path: Path,
    near_native_report_path: Path,
    output_dir: Path,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    manifest = read_yaml(long_manifest_path)
    long_report = read_json(long_report_path)
    near_report = read_json(near_native_report_path)
    if long_report.get("status") != "ok":
        raise RuntimeError("long-budget report is not complete")
    if near_report.get("status") != "ok":
        raise RuntimeError("near-native report is not complete")
    report_jobs = set(long_report.get("existence", {}))
    if report_jobs != set(JOB_ORDER):
        raise RuntimeError(f"long-budget report job set changed: {sorted(report_jobs)}")

    accuracy_rows: list[list[str]] = []
    transition_rows: list[list[str]] = []
    pairwise_transition_rows: list[list[str]] = []
    prediction_rows: list[list[str]] = []
    control_rows: list[list[str]] = []
    normalized_jobs: dict[str, Any] = {}
    for job_name in JOB_ORDER:
        model, dataset = job_metadata(manifest, job_name)
        existence = long_report["existence"][job_name]
        fixed = existence["fixed_budget_accuracy"]
        predictability = long_report["predictability"][job_name]["five_seed_summary"]
        exploitability = long_report["exploitability"][job_name]["five_seed_summary"]
        accuracy_rows.append(
            [
                MODEL_TEX_SHORT[model],
                DATASET_TEX[dataset],
                percent_interval(fixed["1024"]),
                percent_interval(fixed["2048"]),
                percent_interval(fixed["4096"]),
            ]
        )
        transition_rows.append(
            [
                MODEL_TEX_SHORT[model],
                DATASET_TEX[dataset],
                percent_interval(existence["any_harmful_later_transition"]),
                percent_interval(existence["any_repair_later_transition"]),
            ]
        )
        pairwise = existence["pairwise_transitions"]
        for transition in ("1024_to_2048", "1024_to_4096", "2048_to_4096"):
            quadrants = pairwise[transition]["quadrant_rates"]
            pairwise_transition_rows.append(
                [
                    MODEL_TEX_SHORT[model],
                    DATASET_TEX[dataset],
                    transition.replace("_to_", "--"),
                    percent_interval(quadrants["CC"]),
                    percent_interval(quadrants["CI"]),
                    percent_interval(quadrants["IC"]),
                    percent_interval(quadrants["II"]),
                ]
            )
        accuracy_delta = exploitability["correct"]
        total_token_delta = exploitability["total_tokens"]
        utility_delta = exploitability["common_evaluation_utility"]
        positive_count = int(accuracy_delta["positive_seed_count"])
        negative_count = int(accuracy_delta["negative_seed_count"])
        zero_count = int(accuracy_delta["requested_seed_count"]) - positive_count - negative_count
        signs = f"{positive_count}/{negative_count}/{zero_count}"
        utility_positive_count = int(utility_delta["positive_seed_count"])
        utility_negative_count = int(utility_delta["negative_seed_count"])
        utility_zero_count = (
            int(utility_delta["requested_seed_count"])
            - utility_positive_count
            - utility_negative_count
        )
        utility_signs = (
            f"{utility_positive_count}/{utility_negative_count}/{utility_zero_count}"
        )
        utility_range = (
            f"[{float(utility_delta['min']):.3f}, "
            f"{float(utility_delta['max']):.3f}]"
        )
        for transition in ("1024_to_2048", "2048_to_4096"):
            metrics = predictability[transition]
            prediction_rows.append(
                [
                    MODEL_TEX_SHORT[model],
                    DATASET_TEX[dataset],
                    transition.replace("_to_", "--"),
                    mean_sd(metrics["prevalence"], digits=3),
                    mean_sd(metrics["auprc"], digits=3),
                    mean_sd(metrics["auroc"], digits=3),
                    mean_sd(metrics["brier"], digits=3),
                    mean_sd(metrics["ece_10_bin"], digits=3),
                ]
            )
        control_rows.append(
            [
                MODEL_TEX_SHORT[model],
                DATASET_TEX[dataset],
                mean_sd(accuracy_delta, scale=100.0, digits=2),
                mean_sd(total_token_delta, digits=1),
                signs,
                mean_sd(utility_delta, digits=3),
                utility_range,
                utility_signs,
            ]
        )
        normalized_jobs[job_name] = {
            "model": model,
            "dataset": dataset,
            "fixed_budget_accuracy": fixed,
            "any_harmful_later_transition": existence["any_harmful_later_transition"],
            "any_repair_later_transition": existence["any_repair_later_transition"],
            "pairwise_transitions": {
                transition: {
                    "harmful_absolute": pairwise[transition]["harmful_absolute"],
                    "repair_absolute": pairwise[transition]["repair_absolute"],
                    "quadrant_rates": pairwise[transition]["quadrant_rates"],
                }
                for transition in ("1024_to_2048", "1024_to_4096", "2048_to_4096")
            },
            "damage_auprc_five_seed_summary": {
                transition: predictability[transition]["auprc"]
                for transition in ("1024_to_2048", "2048_to_4096")
            },
            "damage_prediction_five_seed_summary": {
                transition: predictability[transition]
                for transition in ("1024_to_2048", "2048_to_4096")
            },
            "full_minus_damage_disabled_accuracy": accuracy_delta,
            "full_minus_damage_disabled_total_tokens": total_token_delta,
            "full_minus_damage_disabled_common_utility": utility_delta,
        }

    near_summary = near_report["summary"]
    near_metrics = (
        ("Accuracy", near_summary["accuracy"], 100.0, 1, r"\%"),
        ("Reasoning tokens", near_summary["reasoning_tokens"], 1.0, 1, ""),
        (
            "Cumulative probe-output tokens",
            near_report["cumulative_finalization_tokens"],
            1.0,
            1,
            "",
        ),
        ("Generated-output tokens", near_summary["total_tokens"], 1.0, 1, ""),
        ("Answer probes", near_report["answer_probe_count"], 1.0, 2, ""),
        (
            "Premature-stop error",
            near_summary["premature_stop_error_rate"],
            100.0,
            1,
            r"\%",
        ),
        (
            "Prevented full-budget damage",
            near_summary["prevented_full_budget_damage_rate"],
            100.0,
            1,
            r"\%",
        ),
    )
    near_rows = []
    for label, interval, scale, digits, suffix in near_metrics:
        estimate, bounds = estimate_and_bounds(
            interval, scale=scale, digits=digits, suffix=suffix
        )
        near_rows.append([label, estimate, bounds])
    near_rows.append(
        [
            "Threshold reached",
            f"{100 * float(near_report['threshold_reached_rate']):.1f}\\%",
            "--",
        ]
    )

    tables = {
        "table_long_budget_accuracy_v5.tex": (
            "\\begin{sidewaystable}\n"
            "\\centering\n\\small\n"
            "\\caption{Long-horizon fixed-budget accuracy. Values are percentages "
            "with item-clustered 95\\% bootstrap intervals; both decoder seeds are "
            "nested within item. A verified natural terminal state is carried forward "
            "to longer nominal horizons because additional tokens cannot be sampled "
            "after EOS. Qwen and DeepSeek denote Qwen3-8B and "
            "DeepSeek-R1-Distill-Llama-8B.}\n"
            "\\label{tab:long-budget-accuracy-v5}\n"
            "\\begin{tabular}{llccc}\n\\toprule\n"
            "Model & Dataset & 1024 & 2048 & 4096 \\\\\n"
            "\\midrule\n"
            f"{tex_rows(accuracy_rows)}\n"
            "\\bottomrule\n\\end{tabular}\n\\end{sidewaystable}\n"
        ),
        "table_long_budget_transition_v5.tex": (
            "\\begin{table}[t]\n"
            "\\centering\n\\small\n"
            "\\caption{Long-horizon transition existence. Values are percentages "
            "with item-clustered 95\\% bootstrap intervals across the prespecified "
            "1024/2048/4096-token horizons. Qwen and DeepSeek denote Qwen3-8B "
            "and DeepSeek-R1-Distill-Llama-8B.}\n"
            "\\label{tab:long-budget-transition-v5}\n"
            "\\begin{tabular}{llcc}\n\\toprule\n"
            "Model & Dataset & Any harmful & Any repair \\\\\n"
            "\\midrule\n"
            f"{tex_rows(transition_rows)}\n"
            "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        ),
        "table_long_budget_pairwise_transition_v5.tex": (
            "\\begin{sidewaystable}\n"
            "\\centering\n\\small\n"
            "\\caption{Pairwise long-horizon transition quadrants. C and I denote "
            "correct and incorrect forced-answer readouts at the start and end of "
            "each interval. Values are absolute trajectory percentages with "
            "item-clustered 95\\% bootstrap intervals; verified natural terminal "
            "states remain unchanged at later nominal horizons. Qwen denotes "
            "Qwen3-8B and DeepSeek denotes DeepSeek-R1-Distill-Llama-8B.}\n"
            "\\label{tab:long-budget-pairwise-transition-v5}\n"
            "\\resizebox{0.98\\textheight}{!}{%\n"
            "\\begin{tabular}{lllcccc}\n\\toprule\n"
            "Model & Dataset & Interval & C$\\to$C & C$\\to$I & I$\\to$C & I$\\to$I \\\\\n"
            "\\midrule\n"
            f"{tex_rows(pairwise_transition_rows)}\n"
            "\\bottomrule\n\\end{tabular}%\n}\n\\end{sidewaystable}\n"
        ),
        "table_long_budget_prediction_v5.tex": (
            "\\begin{sidewaystable}\n"
            "\\centering\n\\small\n"
            "\\caption{Long-horizon damage prediction across five frozen "
            "controller-training seeds. Values are mean $\\pm$ sample SD; NA marks "
            "a single-class label for which discrimination is undefined. Qwen "
            "denotes Qwen3-8B and DeepSeek denotes "
            "DeepSeek-R1-Distill-Llama-8B.}\n"
            "\\label{tab:long-budget-prediction-v5}\n"
            "\\resizebox{0.98\\textheight}{!}{%\n"
            "\\begin{tabular}{lllccccc}\n\\toprule\n"
            "Model & Dataset & Interval & Prev. & AUPRC & AUROC & Brier & ECE \\\\\n"
            "\\midrule\n"
            f"{tex_rows(prediction_rows)}\n"
            "\\bottomrule\n\\end{tabular}%\n}\n\\end{sidewaystable}\n"
        ),
        "table_long_budget_control_v5.tex": (
            "\\begin{table*}[t]\n"
            "\\centering\n\\small\n"
            "\\caption{Incremental long-horizon control value across five frozen "
            "controller-training seeds. Full-minus-damage-disabled accuracy is "
            "mean $\\pm$ sample SD in percentage points, and the token contrast "
            "is the corresponding mean $\\pm$ sample SD in generated-output "
            "tokens. $\\Delta U$ is mean $\\pm$ sample SD under the frozen common "
            "utility $U=\\mathrm{correct}-0.8\\,\\mathrm{tokens}/1024"
            "-0.5\\,\\mathrm{negative\\ flip}$; its fixed 1024 denominator preserves "
            "the original preference scale and is not a quality or service-cost "
            "guarantee. Qwen and DeepSeek denote Qwen3-8B and "
            "DeepSeek-R1-Distill-Llama-8B. Sign columns give positive/negative/zero "
            "counts across exactly five frozen seeds.}\n"
            "\\label{tab:long-budget-control-v5}\n"
            "\\resizebox{\\textwidth}{!}{%\n"
            "\\begin{tabular}{llcccccc}\n\\toprule\n"
            "Model & Dataset & $\\Delta$ acc. (pp) & $\\Delta$ tokens & Acc. $+/-/0$ "
            "& $\\Delta U$ & $U$ range & $U$ $+/-/0$ \\\\\n"
            "\\midrule\n"
            f"{tex_rows(control_rows)}\n"
            "\\bottomrule\n\\end{tabular}%\n}\n\\end{table*}\n"
        ),
        "table_answer_consistency_v5.tex": (
            "\\begin{table}[t]\n"
            "\\centering\n\\small\n"
            "\\caption{Rule-faithful Answer Consistency adaptation on 1,000 frozen "
            "Qwen MATH-500 trajectories. Intervals are item-clustered 95\\% bootstrap "
            "intervals where available. Every generated probe-output token through "
            "the decision is included in reported generated-output tokens; "
            "input/prefill tokens, caching, "
            "and online latency are not measured, so this is not service-cost "
            "accounting.}\n"
            "\\label{tab:answer-consistency-v5}\n"
            "\\begin{tabular}{lcc}\n\\toprule\n"
            "Metric & Estimate & 95\\% interval \\\\\n"
            "\\midrule\n"
            f"{tex_rows(near_rows)}\n"
            "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in tables.items():
        (output_dir / filename).write_text(content, encoding="utf-8", newline="\n")

    normalized = {
        "status": "ok",
        "inputs": {
            "long_manifest": long_manifest_path.name,
            "long_manifest_sha256": sha256_file(long_manifest_path),
            "long_report": long_report_path.name,
            "long_report_sha256": sha256_file(long_report_path),
            "near_native_report": near_native_report_path.name,
            "near_native_report_sha256": sha256_file(near_native_report_path),
        },
        "long_budget": normalized_jobs,
        "near_native": {
            "method": near_report["method"],
            "summary": near_summary,
            "answer_probe_count": near_report["answer_probe_count"],
            "cumulative_finalization_tokens": near_report[
                "cumulative_finalization_tokens"
            ],
            "threshold_reached_rate": near_report["threshold_reached_rate"],
            "premature_stop_error_rate": near_summary[
                "premature_stop_error_rate"
            ],
            "prevented_full_budget_damage_rate": near_summary[
                "prevented_full_budget_damage_rate"
            ],
            "implementation_fidelity": near_report["implementation_fidelity"],
        },
        "generated_tables": sorted(tables),
        "generated_table_sha256": {
            filename: sha256_file(output_dir / filename) for filename in sorted(tables)
        },
    }
    summary_path = summary_path or output_dir / "reviewer_v5_result_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(normalized, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return normalized


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--long-manifest", required=True, type=Path)
    parser.add_argument("--long-report", required=True, type=Path)
    parser.add_argument("--near-native-report", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--summary-path", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = build_tables(
        args.long_manifest.resolve(),
        args.long_report.resolve(),
        args.near_native_report.resolve(),
        args.output_dir.resolve(),
        args.summary_path.resolve() if args.summary_path is not None else None,
    )
    print(json.dumps({"status": result["status"], "tables": result["generated_tables"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
