"""Generate manuscript tables and LaTeX macros from frozen policy artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT_SPECS = (
    ("Qwen3-8B", "MATH-500", "math500-qwen3-8b", 500, "QwenMath"),
    ("Qwen3-8B", "AIME 2024--2025", "aime-2024-2025-qwen3-8b", 60, "QwenAime"),
    (
        "DeepSeek-R1-Distill-Llama-8B",
        "MATH-500",
        "math500-deepseek-r1-distill-llama-8b",
        500,
        "DeepSeekMath",
    ),
    (
        "DeepSeek-R1-Distill-Llama-8B",
        "AIME 2024--2025",
        "aime-2024-2025-deepseek-r1-distill-llama-8b",
        60,
        "DeepSeekAime",
    ),
)

METHOD_LABELS = {
    "murac-open-loop-v4": "MuRAC open-loop surrogate",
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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_policy_rows(root: Path) -> dict[str, list[dict[str, Any]]]:
    methods: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str, int]] = set()
    paths = sorted(root.glob("*/policy_rows.jsonl")) + sorted(root.glob("*/baseline_rows.jsonl"))
    if not paths:
        raise FileNotFoundError(f"no policy rows under {root}")
    for path in paths:
        for row in read_jsonl(path):
            method = str(row["method"])
            key = (method, str(row["item_id"]), int(row["trajectory_seed"]))
            if key in seen:
                continue
            seen.add(key)
            methods[method].append(row)
    return dict(methods)


def cluster_interval(
    rows: list[dict[str, Any]],
    metric: str,
    *,
    resamples: int = 10_000,
    seed: int = 20260804,
) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["item_id"])].append(float(row[metric]))
    if not grouped:
        raise ValueError("interval requires at least one item")
    item_means = np.asarray([np.mean(values) for values in grouped.values()])
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, len(item_means), size=(resamples, len(item_means)))
    samples = item_means[indexes].mean(axis=1)
    lower, upper = np.quantile(samples, (0.025, 0.975))
    return {
        "estimate": float(item_means.mean()),
        "lower": float(lower),
        "upper": float(upper),
    }


def item_any_exact_interval(
    rows: list[dict[str, Any]], metric: str, *, confidence: float = 0.95
) -> dict[str, Any]:
    """Two-sided Clopper--Pearson interval for any event in either item seed."""
    grouped: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        grouped[str(row["item_id"])].append(bool(row[metric]))
    if not grouped:
        raise ValueError("exact interval requires at least one item")
    item_any = [any(values) for values in grouped.values()]
    events = int(sum(item_any))
    items = len(item_any)
    alpha = 1.0 - confidence
    lower = 0.0 if events == 0 else _binomial_cdf_inverse(items, events - 1, 1.0 - alpha / 2.0)
    upper = 1.0 if events == items else _binomial_cdf_inverse(items, events, alpha / 2.0)
    return {
        "estimate": events / items,
        "lower": lower,
        "upper": upper,
        "event_count": events,
        "item_count": items,
        "confidence_level": confidence,
        "method": "two-sided Clopper--Pearson",
        "denominator_unit": "item_any_event_in_either_nested_decoder_seed",
    }


def _binomial_cdf(n: int, k: int, probability: float) -> float:
    """Evaluate P[X <= k] for X~Binomial(n, probability) without SciPy."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if probability <= 0.0:
        return 1.0
    if probability >= 1.0:
        return 0.0
    total = 0.0
    for count in range(k + 1):
        total += (
            math.comb(n, count)
            * probability**count
            * (1.0 - probability) ** (n - count)
        )
    return total


def _binomial_cdf_inverse(n: int, k: int, target: float) -> float:
    """Invert the binomial CDF in p by deterministic bisection."""
    low, high = 0.0, 1.0
    for _ in range(100):
        middle = (low + high) / 2.0
        if _binomial_cdf(n, k, middle) > target:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def format_interval(interval: dict[str, float], *, percent: bool = False) -> str:
    scale = 100.0 if percent else 1.0
    decimals = 1 if percent else 1
    return (
        f"{interval['estimate'] * scale:.{decimals}f} "
        f"[{interval['lower'] * scale:.{decimals}f}, "
        f"{interval['upper'] * scale:.{decimals}f}]"
    )


def tex_escape(text: str) -> str:
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
        "#": r"\#",
    }
    return "".join(replacements.get(character, character) for character in text)


def macro_component(method: str) -> str:
    label = METHOD_LABELS.get(method, method)
    component = "".join(part.title() for part in re.findall(r"[A-Za-z0-9]+", label))
    digit_words = {
        "0": "Zero",
        "1": "One",
        "2": "Two",
        "3": "Three",
        "4": "Four",
        "5": "Five",
        "6": "Six",
        "7": "Seven",
        "8": "Eight",
        "9": "Nine",
    }
    return "".join(digit_words.get(character, character) for character in component)


def validate_method_rows(
    rows: list[dict[str, Any]], expected_items: int, *, method: str, root: Path
) -> None:
    expected = expected_items * 2
    items = {str(row["item_id"]) for row in rows}
    seeds = {int(row["trajectory_seed"]) for row in rows}
    if len(rows) != expected or len(items) != expected_items or seeds != {0, 1}:
        raise RuntimeError(
            f"incomplete {method} rows in {root}: "
            f"rows={len(rows)}, items={len(items)}, seeds={seeds}"
        )


def collect_results(artifact_root: Path) -> list[dict[str, Any]]:
    result_rows: list[dict[str, Any]] = []
    for model, task, relative, expected_items, prefix in ROOT_SPECS:
        root = artifact_root / relative
        comparison_path = root / "primary_comparison.json"
        if not comparison_path.is_file():
            raise FileNotFoundError(comparison_path)
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        selected = [str(comparison["reference_method"]), *map(str, comparison["baseline_methods"])]
        available = load_policy_rows(root)
        for method in selected:
            if method not in available:
                raise RuntimeError(f"frozen method {method} is missing under {root}")
            rows = available[method]
            validate_method_rows(rows, expected_items, method=method, root=root)
            result_rows.append(
                {
                    "model": model,
                    "task": task,
                    "root_prefix": prefix,
                    "method": method,
                    "display_method": METHOD_LABELS.get(method, method),
                    "accuracy": cluster_interval(rows, "correct"),
                    "total_tokens": cluster_interval(rows, "total_tokens"),
                    "negative_flip": cluster_interval(rows, "negative_flip_incident"),
                    "negative_flip_exact": item_any_exact_interval(rows, "negative_flip_incident"),
                    "positive_flip": cluster_interval(rows, "positive_flip_capture"),
                    "positive_flip_exact": item_any_exact_interval(rows, "positive_flip_capture"),
                    "premature_stop": cluster_interval(rows, "premature_stop_error"),
                    "premature_stop_exact": item_any_exact_interval(rows, "premature_stop_error"),
                    "accuracy_exact": item_any_exact_interval(rows, "correct"),
                    "prevented_damage": cluster_interval(rows, "prevented_full_budget_damage"),
                    "prevented_damage_exact": item_any_exact_interval(
                        rows, "prevented_full_budget_damage"
                    ),
                    "items": expected_items,
                    "trajectories": len(rows),
                    "code_commit": comparison.get("code_commit"),
                }
            )
    return result_rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    flattened = []
    for row in rows:
        flat = {key: value for key, value in row.items() if not isinstance(value, dict)}
        for metric in (
            "accuracy",
            "accuracy_exact",
            "total_tokens",
            "negative_flip",
            "negative_flip_exact",
            "positive_flip",
            "positive_flip_exact",
            "premature_stop",
            "premature_stop_exact",
            "prevented_damage",
            "prevented_damage_exact",
        ):
            for field, value in row[metric].items():
                flat[f"{metric}_{field}"] = value
        flattened.append(flat)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(flattened[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(flattened)


def write_latex_table(
    rows: list[dict[str, Any]],
    path: Path,
    *,
    caption: str,
    label: str,
    include_task: bool,
    float_environment: str,
    placement: str,
    show_sparse_exact: bool = False,
) -> None:
    if show_sparse_exact and include_task:
        raise ValueError("sparse exact layout is only defined without a task column")
    column_spec = (
        "lllrrrr" if include_task else ("llrlrrlrl" if show_sparse_exact else "llrrrr")
    )
    header = (
        r"Model & Method & Accuracy (traj. \%) & Accuracy item exact & Generated-output tokens & "
        r"Negative flip (traj. \%) & Negative item exact & Premature stop (traj. \%) & "
        r"Premature item exact \\"
        if show_sparse_exact
        else
        r"Model & Task & Method & Accuracy (\%) & Generated-output tokens & "
        r"Negative flip (\%) & Premature stop (\%) \\"
        if include_task
        else r"Model & Method & Accuracy (\%) & Generated-output tokens & "
        r"Negative flip (\%) & Premature stop (\%) \\"
    )
    lines = [
        rf"\begin{{{float_environment}}}[{placement}]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{column_spec}}}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    previous: tuple[str, str] | None = None
    for row in rows:
        current = (str(row["model"]), str(row["task"]))
        if previous is not None and current != previous:
            lines.append(r"\addlinespace")
        method = tex_escape(str(row["display_method"]))
        if row["method"] in {"murac-action-value", "murac-open-loop-v4"}:
            method = rf"\textbf{{{method}}}"
        cells = [tex_escape(current[0])]
        if include_task:
            cells.append(tex_escape(current[1]))
        if show_sparse_exact:
            def exact_cell(exact: dict[str, Any]) -> str:
                return (
                    f"{exact['event_count']}/{exact['item_count']}; "
                    f"$U={exact['upper'] * 100:.1f}\\%$"
                )

            cells.extend(
                (
                    method,
                    format_interval(row["accuracy"], percent=True),
                    exact_cell(row["accuracy_exact"]),
                    format_interval(row["total_tokens"]),
                    format_interval(row["negative_flip"], percent=True),
                    exact_cell(row["negative_flip_exact"]),
                    format_interval(row["premature_stop"], percent=True),
                    exact_cell(row["premature_stop_exact"]),
                )
            )
        else:
            cells.extend(
                (
                    method,
                    format_interval(row["accuracy"], percent=True),
                    format_interval(row["total_tokens"]),
                    format_interval(row["negative_flip"], percent=True),
                    format_interval(row["premature_stop"], percent=True),
                )
            )
        lines.append(" & ".join(cells) + " \\\\")
        previous = current
    lines.extend(
        (
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            rf"\end{{{float_environment}}}",
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_macros(rows: list[dict[str, Any]], path: Path) -> None:
    lines = ["% Generated from frozen artifacts; do not edit by hand."]
    for row in rows:
        prefix = str(row["root_prefix"]) + macro_component(str(row["method"]))
        lines.extend(
            (
                rf"\newcommand{{\{prefix}Accuracy}}{{{row['accuracy']['estimate'] * 100:.1f}\%}}",
                rf"\newcommand{{\{prefix}Tokens}}{{{row['total_tokens']['estimate']:.1f}}}",
                (
                    rf"\newcommand{{\{prefix}NegativeFlip}}"
                    rf"{{{row['negative_flip']['estimate'] * 100:.1f}\%}}"
                ),
                (
                    rf"\newcommand{{\{prefix}PrematureStop}}"
                    rf"{{{row['premature_stop']['estimate'] * 100:.1f}\%}}"
                ),
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts/final"))
    parser.add_argument("--table-dir", type=Path, default=Path("paper/tables"))
    parser.add_argument("--source-dir", type=Path, default=Path("paper/source_data"))
    parser.add_argument("--macro-file", type=Path, default=Path("paper/result_macros.tex"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = collect_results(args.artifact_root)
    write_csv(rows, args.source_dir / "table_main_results.csv")
    write_latex_table(
        [row for row in rows if row["task"] == "MATH-500"],
        args.table_dir / "table_main_results.tex",
        caption=(
            "Frozen MATH-500 policy comparison. Values are means with "
            "item-clustered 95\\% confidence intervals. Reported generated-output "
            "tokens include reasoning and forced finalization."
        ),
        label="tab:main-results",
        include_task=False,
        float_environment="table*",
        placement="t",
    )
    write_latex_table(
        [row for row in rows if row["task"] == "AIME 2024--2025"],
        args.table_dir / "table_aime_results.tex",
        caption=(
            "Frozen AIME 2024--2025 policy comparison. Trajectory-rate columns "
            "show descriptive means and item-clustered 95\\% percentile-bootstrap "
            "intervals. Exact columns report the two-sided 95\\% "
            "Clopper--Pearson upper bound $U$ for the item-level estimand any "
            "event in either nested decoder seed ($n=60$). Thus an all-zero "
            "bootstrap interval is degenerate, whereas $0/60$ has "
            "$U=5.96\\%$; it is not a zero population upper bound. Holm adjustment "
            "applies to prespecified paired-difference families, not these "
            "pointwise intervals."
        ),
        label="tab:aime-results",
        include_task=False,
        float_environment="table",
        placement="H",
        show_sparse_exact=True,
    )
    write_macros(rows, args.macro_file)
    print(json.dumps({"status": "ok", "rows": len(rows)}, sort_keys=True))


if __name__ == "__main__":
    main()
