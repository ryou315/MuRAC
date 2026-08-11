"""Build manuscript tables from accepted reviewer-driven V6 reports."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

MODEL_LABELS = {
    "qwen3-8b": "Qwen3-8B",
    "deepseek-r1-distill-llama-8b": "DeepSeek-R1-Distill-Llama-8B",
}
COHORT_LABELS = {
    "math500": "MATH-500",
    "confirmation_corrected": "Locked MATH confirmation",
}


def _load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _summary(report: dict, key: str) -> dict:
    try:
        value = report["training_seed_effect_summaries"][key]
    except KeyError as error:
        raise RuntimeError(f"missing accepted matched-frontier summary: {key}") from error
    if value["defined_seed_count"] != 5:
        raise RuntimeError(f"expected five defined controller-training seeds for {key}")
    return value


def _effect(value: dict, scale: float, digits: int, force_sign: bool = True) -> str:
    sign = "+" if force_sign else ""
    mean = f"{value['mean'] * scale:{sign}.{digits}f}"
    lower = f"{value['min'] * scale:{sign}.{digits}f}"
    upper = f"{value['max'] * scale:{sign}.{digits}f}"
    return f"${mean}$ [${lower}$, ${upper}$]"


def _raw_matched_point(
    rows: list[dict], *, model: str, cohort: str, controller: str
) -> dict[str, float]:
    selected = [
        row
        for row in rows
        if str(row.get("model")) == model
        and str(row.get("cohort")) == cohort
        and str(row.get("controller")) == controller
        and str(row.get("target_name")) == "overlap_50_percent"
        and str(row.get("matched")).lower() == "true"
    ]
    if len(selected) != 5 or len({int(row["training_seed"]) for row in selected}) != 5:
        raise RuntimeError(
            f"expected five median-token rows for {model}/{cohort}/{controller}"
        )
    columns = {
        "accuracy": "accuracy",
        "tokens": "mean_total_tokens",
        "negative_flip": "negative_flip_incident_rate",
        "positive_flip": "positive_flip_capture_rate",
        "premature": "premature_stop_error_rate",
        "prevented": "prevented_full_budget_damage_rate",
    }
    result: dict[str, float] = {}
    for prefix, column in columns.items():
        values = [float(row[column]) for row in selected]
        result[f"{prefix}_mean"] = statistics.fmean(values)
        result[f"{prefix}_min"] = min(values)
        result[f"{prefix}_max"] = max(values)
    utilities = [
        float(row["accuracy"])
        - 0.8 * float(row["mean_total_tokens"]) / 1024.0
        - 0.5 * float(row["negative_flip_incident_rate"])
        for row in selected
    ]
    result.update(
        {
            "utility_mean": statistics.fmean(utilities),
            "utility_min": min(utilities),
            "utility_max": max(utilities),
        }
    )
    return result


def _raw_range(value: dict[str, float], prefix: str, scale: float, digits: int) -> str:
    return (
        f"${value[f'{prefix}_mean'] * scale:.{digits}f}$ "
        f"[${value[f'{prefix}_min'] * scale:.{digits}f}$, "
        f"${value[f'{prefix}_max'] * scale:.{digits}f}$]"
    )


def build_matched_table(report: dict, matched_token_rows: list[dict]) -> str:
    token_contrast_rows = []
    accuracy_contrast_rows = []
    damage_source_rows = []
    specifications = [
        ("qwen3-8b", "math500", 581.342, "0.35"),
        ("qwen3-8b", "confirmation_corrected", 580.42125, "0.35"),
        ("deepseek-r1-distill-llama-8b", "math500", 506.787, "0.3"),
        ("deepseek-r1-distill-llama-8b", "confirmation_corrected", 493.55125, "0.3"),
    ]
    for model, cohort, token_target, accuracy_target in specifications:
        token_prefix = f"matched_token/{model}/{cohort}/overlap_50_percent"
        accuracy_prefix = f"matched_accuracy/{model}/{cohort}/accuracy_{accuracy_target}"
        oracle_accuracy = _summary(
            report,
            f"{token_prefix}/murac-oracle-damage_minus_murac-damage-disabled/correct",
        )
        learned_accuracy = _summary(
            report,
            f"{token_prefix}/murac-full_minus_murac-damage-disabled/correct",
        )
        oracle_tokens = _summary(
            report,
            f"{accuracy_prefix}/murac-oracle-damage_minus_murac-damage-disabled/total_tokens",
        )
        learned_tokens = _summary(
            report,
            f"{accuracy_prefix}/murac-full_minus_murac-damage-disabled/total_tokens",
        )
        token_contrast_rows.append(
            " & ".join(
                [
                    "Qwen" if model == "qwen3-8b" else "DeepSeek",
                    "MATH-500" if cohort == "math500" else "Locked confirm.",
                    f"{token_target:.1f}",
                    _effect(oracle_accuracy, 100.0, 2),
                    _effect(learned_accuracy, 100.0, 2),
                ]
            )
            + r" \\"
        )
        accuracy_contrast_rows.append(
            " & ".join(
                [
                    "Qwen" if model == "qwen3-8b" else "DeepSeek",
                    "MATH-500" if cohort == "math500" else "Locked confirm.",
                    f"{float(accuracy_target):.2f}",
                    _effect(oracle_tokens, 1.0, 1),
                    _effect(learned_tokens, 1.0, 1),
                ]
            )
            + r" \\"
        )
        for controller, source in (
            ("murac-damage-disabled", "Disabled"),
            ("murac-full", "Learned"),
            ("murac-oracle-damage", "Oracle"),
        ):
            raw = _raw_matched_point(
                matched_token_rows,
                model=model,
                cohort=cohort,
                controller=controller,
            )
            damage_source_rows.append(
                " & ".join(
                    [
                        "Qwen" if model == "qwen3-8b" else "DeepSeek",
                        "MATH-500" if cohort == "math500" else "Locked confirm.",
                        source,
                        _raw_range(raw, "accuracy", 100.0, 2),
                        _raw_range(raw, "tokens", 1.0, 1),
                    ]
                )
                + r" \\"
            )

    return "\n".join(
        [
            r"\begin{table}[!tbp]",
            r"\centering",
            (
                r"\caption{Retrospective oracle and learned-controller contrasts "
                r"on exact observed operating curves. At the rule-defined median "
                r"token target within the observed common overlap, columns report "
                r"accuracy differences in percentage points; at the corresponding "
                r"rule-defined common-overlap accuracy target, they report generated-output-token "
                r"differences. Every contrast is method minus the same-seed "
                r"damage-disabled controller and is summarized as the mean [minimum, "
                r"maximum] across five frozen controller-training seeds. Brackets "
                r"summarize optimizer-seed variation; per-seed item-clustered "
                r"intervals are reported in the Supplement and compact reports. The oracle "
                r"is clairvoyant and diagnostic, not deployable. No interpolation or "
                r"extrapolation is used. Panel c additionally gives each damage "
                r"source's raw accuracy and generated-output-token mean [minimum, maximum] at "
                r"the median token target; panels a and b give the corresponding "
                r"contrasts against Disabled.}"
            ),
            r"\label{tab:oracle-matched-v6}",
            r"\begingroup",
            r"\setlength{\tabcolsep}{2.2pt}",
            r"\footnotesize",
            r"\textbf{a. Matched generated-output tokens}\par\smallskip",
            r"\begin{tabular}{@{}llrrr@{}}",
            r"\toprule",
            r"Model & Cohort & Tokens & Oracle $\Delta$pp & Learned $\Delta$pp \\",
            r"\midrule",
            *token_contrast_rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\medskip",
            r"\textbf{b. Matched accuracy}\par\smallskip",
            r"\begin{tabular}{@{}llrrr@{}}",
            r"\toprule",
            r"Model & Cohort & Accuracy & Oracle $\Delta$tokens & Learned $\Delta$tokens \\",
            r"\midrule",
            *accuracy_contrast_rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\medskip",
            r"\textbf{c. Damage-source operating points}\par\smallskip",
            r"\begin{tabular}{@{}lllrr@{}}",
            r"\toprule",
            r"Model & Cohort & Source & Accuracy (\%) & Tokens \\",
            r"\midrule",
            *damage_source_rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\endgroup",
            r"\end{table}",
            "",
        ]
    )


def build_oracle_metrics_table(matched_token_rows: list[dict]) -> str:
    operating_rows = []
    transition_rows = []
    for model, cohort in (
        ("qwen3-8b", "math500"),
        ("qwen3-8b", "confirmation_corrected"),
        ("deepseek-r1-distill-llama-8b", "math500"),
        ("deepseek-r1-distill-llama-8b", "confirmation_corrected"),
    ):
        for controller, source in (
            ("murac-damage-disabled", "Disabled"),
            ("murac-full", "Learned"),
            ("murac-oracle-damage", "Oracle"),
        ):
            raw = _raw_matched_point(
                matched_token_rows,
                model=model,
                cohort=cohort,
                controller=controller,
            )
            prefix = [
                "Qwen" if model == "qwen3-8b" else "DeepSeek",
                "MATH-500" if cohort == "math500" else "Locked confirm.",
                source,
            ]
            operating_rows.append(
                " & ".join(
                    [
                        *prefix,
                        _raw_range(raw, "accuracy", 100.0, 2),
                        _raw_range(raw, "tokens", 1.0, 1),
                        _raw_range(raw, "utility", 1.0, 4),
                    ]
                )
                + r" \\"
            )
            transition_rows.append(
                " & ".join(
                    [
                        *prefix,
                        _raw_range(raw, "negative_flip", 100.0, 2),
                        _raw_range(raw, "positive_flip", 100.0, 2),
                        _raw_range(raw, "premature", 100.0, 2),
                        _raw_range(raw, "prevented", 100.0, 2),
                    ]
                )
                + r" \\"
            )

    return "\n".join(
        [
            r"\begin{table}[p]",
            r"\centering",
            (
                r"\caption{Retrospective damage-source diagnostics at the median "
                r"common matched-token target. Every entry is the mean [minimum, "
                r"maximum] across five frozen controller-training seeds. Panel a "
                r"reports raw accuracy, declared generated-output tokens, and the "
                r"frozen preference utility $U=\mathrm{correct}-0.8\,"
                r"\mathrm{tokens}/1024-0.5\,\mathrm{negative\ flip}$. Panel b "
                r"reports correct-to-incorrect incidents, beneficial "
                r"incorrect-to-correct captures, premature-stop errors, and "
                r"prevented full-budget damage. The oracle sees the realized next "
                r"transition and is therefore clairvoyant, retrospective, and "
                r"nondeployable; these are diagnostic operating points, not a "
                r"service claim.}"
            ),
            r"\label{tab:oracle-operating-metrics-v6}",
            r"\begingroup",
            r"\setlength{\tabcolsep}{2.0pt}",
            r"\scriptsize",
            r"\textbf{a. Accuracy, generated output, and frozen utility}\par\smallskip",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{@{}lllrrr@{}}",
            r"\toprule",
            r"Model & Cohort & Source & Accuracy (\%) & Tokens & Utility \\",
            r"\midrule",
            *operating_rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            r"\par\medskip",
            r"\textbf{b. Transition and stopping diagnostics}\par\smallskip",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{@{}lllrrrr@{}}",
            r"\toprule",
            (
                r"Model & Cohort & Source & $C{\to}I$ (\%) & $I{\to}C$ (\%) & "
                r"Premature (\%) & Prevented (\%) \\"
            ),
            r"\midrule",
            *transition_rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            r"\endgroup",
            r"\end{table}",
            "",
        ]
    )


def _utility_summary(report: dict, key: str) -> dict:
    try:
        value = report["full_minus_damage_disabled_seed_summaries"][key]
    except KeyError as error:
        raise RuntimeError(f"missing accepted utility summary: {key}") from error
    if value["seed_count"] != 5:
        raise RuntimeError(f"expected five defined controller-training seeds for {key}")
    return value


def build_utility_table(report: dict) -> str:
    rows = []
    for model, cohort in [
        ("qwen3-8b", "math500"),
        ("qwen3-8b", "confirmation_corrected"),
        ("deepseek-r1-distill-llama-8b", "math500"),
        ("deepseek-r1-distill-llama-8b", "confirmation_corrected"),
    ]:
        cells = []
        for coefficient in (0.2, 0.4, 0.6, 0.8):
            value = _utility_summary(
                report,
                f"{model}/{cohort}/{coefficient}/frozen_primary_margin",
            )
            cells.append(
                f"${value['mean']:+.4f}$ "
                f"({value['positive_seed_count']}/"
                f"{value['negative_seed_count']}/"
                f"{value['zero_seed_count']})"
            )
        rows.append(" & ".join([MODEL_LABELS[model], COHORT_LABELS[cohort], *cells]) + r" \\")

    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            (
                r"\caption{Frozen-margin utility sensitivity. Each cell is the mean "
                r"full-minus-damage-disabled utility across five frozen "
                r"controller-training seeds, followed by positive/negative/zero seed "
                r"counts. Utility is accuracy minus $\lambda_c$ times total "
                r"generated-output tokens divided by 1024 minus 0.5 times the "
                r"harmful-transition indicator. Policies and margins are unchanged "
                r"across columns.}"
            ),
            r"\label{tab:utility-sensitivity-v6}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{llrrrr}",
            r"\toprule",
            (
                r"Model & Cohort & $\lambda_c=0.2$ & $\lambda_c=0.4$ & "
                r"$\lambda_c=0.6$ & $\lambda_c=0.8$ \\"
            ),
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ]
    )


def _horizon_job(report: dict, model: str, horizon: int) -> dict:
    key = f"{model}/horizon-{horizon}"
    try:
        value = report["jobs"][key]
    except KeyError as error:
        raise RuntimeError(f"missing accepted horizon-adaptation job: {key}") from error
    if len(value.get("per_seed", {})) != 5:
        raise RuntimeError(f"expected five controller-training seeds for {key}")
    return value


def _horizon_effect(value: dict, scale: float, digits: int) -> str:
    if value.get("seed_count") != 5:
        raise RuntimeError("expected five defined controller-training seed effects")
    return (
        f"${value['mean'] * scale:+.{digits}f}$ "
        f"[${value['min'] * scale:+.{digits}f}$, "
        f"${value['max'] * scale:+.{digits}f}$]"
    )


def _horizon_prediction(job: dict) -> str:
    value = job["five_seed_summary"]["damage_predictability"].get("auprc")
    if value is None:
        return r"-- ($n=0$)"
    count = int(value["seed_count"])
    if count == 0:
        return r"-- ($n=0$)"
    return f"${value['mean']:.3f}$ [${value['min']:.3f}$, ${value['max']:.3f}$] ($n={count}$)"


def _horizon_raw(value: dict, scale: float, digits: int) -> str:
    if value.get("seed_count") != 5:
        raise RuntimeError("expected five controller-training seeds for raw operating point")
    return (
        f"${value['mean'] * scale:.{digits}f}"
        rf"\mathbin{{\pm}}{value['sample_sd'] * scale:.{digits}f}$"
    )


def _horizon_matched_effect(
    report: dict, *, model: str, horizon: int
) -> str:
    key = (
        f"matched_token/{model}/horizon-{horizon}/overlap_50_percent/"
        "murac-full_minus_murac-damage-disabled/correct"
    )
    try:
        value = report["training_seed_effect_summaries"][key]
    except KeyError as error:
        raise RuntimeError(f"missing horizon matched-token summary: {key}") from error
    count = int(value["defined_seed_count"])
    if count == 0:
        return r"-- ($n=0$)"
    return (
        f"${value['mean'] * 100:+.2f}$ "
        f"[${value['min'] * 100:+.2f}$, ${value['max'] * 100:+.2f}$] "
        f"($n={count}$)"
    )


def _horizon_matched_target(report: dict, *, model: str, horizon: int) -> float:
    key = f"{model}/horizon-{horizon}"
    try:
        targets = report["overlap"][key]["token_targets"]
        value = next(
            row["value"] for row in targets if row["name"] == "overlap_50_percent"
        )
    except (KeyError, StopIteration) as error:
        raise RuntimeError(f"missing median horizon token target: {key}") from error
    return float(value)


def _horizon_matched_accuracy(
    report: dict, *, model: str, horizon: int
) -> tuple[float, str]:
    panel_key = f"{model}/horizon-{horizon}"
    try:
        targets = report["overlap"][panel_key]["accuracy_targets"]
        target = float(targets[len(targets) // 2])
        key = (
            f"matched_accuracy/{model}/horizon-{horizon}/accuracy_{target:g}/"
            "murac-full_minus_murac-damage-disabled/total_tokens"
        )
        value = report["training_seed_effect_summaries"][key]
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError(
            f"missing median horizon matched-accuracy summary: {panel_key}"
        ) from error
    count = int(value["defined_seed_count"])
    if count == 0:
        return target, r"-- ($n=0$)"
    effect = (
        f"${value['mean']:+.1f}$ "
        f"[${value['min']:+.1f}$, ${value['max']:+.1f}$] "
        f"($n={count}$)"
    )
    return target, effect


def _horizon_primary(job: dict) -> dict:
    frozen = job["five_seed_summary"].get("primary_operating_points")
    if frozen is not None:
        return frozen
    result = {}
    per_seed = job.get("per_seed", {})
    for variant in ("murac-full", "murac-damage-disabled"):
        result[variant] = {}
        for metric in ("correct", "total_tokens"):
            values = [
                float(seed["primary_operating_points"][variant][metric])
                for seed in per_seed.values()
            ]
            if len(values) != 5:
                raise RuntimeError("expected five raw horizon operating points")
            result[variant][metric] = {
                "mean": statistics.fmean(values),
                "sample_sd": statistics.stdev(values),
                "min": min(values),
                "max": max(values),
                "seed_count": len(values),
            }
    return result


def _full_budget_accuracy(
    job: dict,
    *,
    model: str,
    horizon: int,
    historical_long_budget: dict | None,
) -> float:
    embedded = job.get("full_budget_model_operating_point")
    if embedded is not None:
        return float(embedded["correct"])
    if historical_long_budget is None:
        raise RuntimeError("fixed-horizon full-budget evidence was not supplied")
    key = f"math500-{model}"
    try:
        value = historical_long_budget["existence"][key]["fixed_budget_accuracy"][
            str(horizon)
        ]
    except KeyError as error:
        raise RuntimeError(
            f"missing frozen full-budget accuracy for {model}/horizon-{horizon}"
        ) from error
    if (
        not value.get("defined")
        or value.get("trajectory_count") != 1000
        or value.get("item_count") != 500
    ):
        raise RuntimeError("full-budget accuracy does not use the frozen 500-item support")
    return float(value["estimate"])


def _horizon_pareto_seed_count(
    summary: dict, *, model: str, horizon: int, controller: str
) -> str:
    if summary.get("status") != "ok":
        raise RuntimeError("accepted horizon Pareto summary must have status=ok")
    prefix = f"{model}/horizon-{horizon}/seed-"
    panels = [
        panel
        for name, panel in summary.get("panels", {}).items()
        if str(name).startswith(prefix)
    ]
    if len(panels) != 5:
        raise RuntimeError(f"expected five Pareto panels for {model}/horizon-{horizon}")
    count = sum(
        int(panel.get("controller_frontier_contribution", {}).get(controller, 0)) > 0
        for panel in panels
    )
    return f"{count}/5"


def build_horizon_table(
    report: dict,
    historical_long_budget: dict | None = None,
    horizon_matched_frontier: dict | None = None,
    horizon_pareto: dict | None = None,
) -> str:
    if report.get("status") != "ok":
        raise RuntimeError("accepted horizon-adaptation report must have status=ok")
    phenomenon_rows = []
    operating_rows = []
    controller_rows = []
    matched_rows = []
    matched_accuracy_rows = []
    pareto_rows = []
    for model in MODEL_LABELS:
        short_label = "Qwen" if model == "qwen3-8b" else "DeepSeek"
        for horizon in (1024, 2048, 4096):
            job = _horizon_job(report, model, horizon)
            existence = job["existence"]
            if existence.get("trajectory_count") != 1000:
                raise RuntimeError("expected 1000 horizon-adaptation trajectories")
            if existence.get("item_count") != 500:
                raise RuntimeError("expected 500 horizon-adaptation items")
            effects = job["five_seed_summary"]["full_minus_damage_disabled"]
            primary = _horizon_primary(job)
            full_budget_accuracy = _full_budget_accuracy(
                job,
                model=model,
                horizon=horizon,
                historical_long_budget=historical_long_budget,
            )
            accuracy = effects["correct"]
            phenomenon_rows.append(
                " & ".join(
                    [
                        short_label,
                        str(horizon),
                        f"${full_budget_accuracy * 100:.2f}$",
                        f"${existence['trajectory_any_harmful_rate'] * 100:.2f}$",
                        f"${existence['harmful_adjacent_prevalence'] * 100:.3f}$",
                        _horizon_prediction(job),
                    ]
                )
                + r" \\"
            )
            operating_rows.append(
                " & ".join(
                    [
                        short_label,
                        str(horizon),
                        _horizon_raw(primary["murac-full"]["correct"], 100.0, 2),
                        _horizon_raw(primary["murac-full"]["total_tokens"], 1.0, 1),
                        _horizon_raw(
                            primary["murac-damage-disabled"]["correct"], 100.0, 2
                        ),
                        _horizon_raw(
                            primary["murac-damage-disabled"]["total_tokens"], 1.0, 1
                        ),
                    ]
                )
                + r" \\"
            )
            controller_rows.append(
                " & ".join(
                    [
                        short_label,
                        str(horizon),
                        _horizon_effect(accuracy, 100.0, 2),
                        _horizon_effect(effects["total_tokens"], 1.0, 1),
                        _horizon_effect(effects["common_evaluation_utility"], 1.0, 4),
                        (
                            f"{accuracy['positive_count']}/"
                            f"{accuracy['negative_count']}/"
                            f"{accuracy['zero_count']}"
                        ),
                    ]
                )
                + r" \\"
            )
            matched_target = (
                _horizon_matched_target(
                    horizon_matched_frontier,
                    model=model,
                    horizon=horizon,
                )
                if horizon_matched_frontier is not None
                else None
            )
            matched_rows.append(
                " & ".join(
                    [
                        short_label,
                        str(horizon),
                        (
                            f"${matched_target:.1f}$"
                            if matched_target is not None
                            else r"PENDING"
                        ),
                        (
                            _horizon_matched_effect(
                                horizon_matched_frontier,
                                model=model,
                                horizon=horizon,
                            )
                            if horizon_matched_frontier is not None
                            else r"PENDING"
                        ),
                    ]
                )
                + r" \\"
            )
            if horizon_matched_frontier is None:
                matched_accuracy_target, matched_accuracy_effect = None, r"PENDING"
            else:
                matched_accuracy_target, matched_accuracy_effect = (
                    _horizon_matched_accuracy(
                        horizon_matched_frontier,
                        model=model,
                        horizon=horizon,
                    )
                )
            matched_accuracy_rows.append(
                " & ".join(
                    [
                        short_label,
                        str(horizon),
                        (
                            f"${matched_accuracy_target:.2f}$"
                            if matched_accuracy_target is not None
                            else r"PENDING"
                        ),
                        matched_accuracy_effect,
                    ]
                )
                + r" \\"
            )
            pareto_rows.append(
                " & ".join(
                    [
                        short_label,
                        str(horizon),
                        (
                            _horizon_pareto_seed_count(
                                horizon_pareto,
                                model=model,
                                horizon=horizon,
                                controller="murac-full",
                            )
                            if horizon_pareto is not None
                            else "PENDING"
                        ),
                        (
                            _horizon_pareto_seed_count(
                                horizon_pareto,
                                model=model,
                                horizon=horizon,
                                controller="murac-damage-disabled",
                            )
                            if horizon_pareto is not None
                            else "PENDING"
                        ),
                        (
                            _horizon_pareto_seed_count(
                                horizon_pareto,
                                model=model,
                                horizon=horizon,
                                controller="fixed-full-budget",
                            )
                            if horizon_pareto is not None
                            else "PENDING"
                        ),
                    ]
                )
                + r" \\"
            )

    return "\n".join(
        [
            r"\begin{table}[!tbp]",
            r"\centering",
            (
                r"\caption{Horizon-adapted phenomenon and raw operating points "
                r"from controllers trained on the same "
                r"prospectively locked MATH-train development cohort. Qwen and "
                r"DeepSeek denote Qwen3-8B and DeepSeek-R1-Distill-Llama-8B. Panel a "
                r"reports controller-independent fixed-horizon model accuracy from "
                r"the identical frozen MATH-500 trajectories under the accepted "
                r"exact-checkpoint/carry-forward rule, and separates observed "
                r"harmful continuation from damage-head "
                r"predictability; AUPRC is the mean [minimum, maximum] over defined "
                r"frozen controller-training seeds, with the number defined shown "
                r"explicitly. Incidence and prevalence are point estimates; AUPRC "
                r"brackets summarize optimizer-seed variation, while per-seed "
                r"item-clustered intervals remain in the Supplement and compact "
                r"reports. Panel b gives raw primary operating points as "
                r"mean $\mathbin{\pm}$ sample SD across five seeds. Tokens follow "
                r"the declared generated-output-token ledger. These are "
                r"horizon-adapted estimands and are not pooled with the historical "
                r"V5 zero-shot transfer estimates.}"
            ),
            r"\label{tab:horizon-adapted-v6}",
            r"\begingroup",
            r"\setlength{\tabcolsep}{2.4pt}",
            r"\small",
            r"\textbf{a. Existence and predictability}\par\smallskip",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{@{}llrrrr@{}}",
            r"\toprule",
            (
                r"Model & Horizon & Full-budget acc. (\%) & Trajectory incidence (\%) & "
                r"Adjacent-transition prevalence (\%) & Damage AUPRC \\"
            ),
            r"\midrule",
            *phenomenon_rows,
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\par\medskip",
            r"\textbf{b. Primary operating points}\par\smallskip",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{@{}llrrrr@{}}",
            r"\toprule",
            (
                r"Model & Horizon & Learned acc. (\%) & Learned tokens & "
                r"Disabled acc. (\%) & Disabled tokens \\"
            ),
            r"\midrule",
            *operating_rows,
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\endgroup",
            r"\end{table}",
            "",
            r"\begin{table}[H]",
            r"\centering",
            (
                r"\caption{Horizon-adapted learned intervention. Panel c reports "
                r"full-minus-damage-disabled paired "
                r"contrasts as the mean [minimum, maximum] over five frozen "
                r"controller-training seeds at one development-selected common "
                r"margin. Signs are positive/negative/zero accuracy contrasts; "
                r"utility uses the frozen $\lambda_c=0.8$ coefficient.}"
            ),
            r"\label{tab:horizon-adapted-v6-effects}",
            r"\begingroup",
            r"\setlength{\tabcolsep}{2.4pt}",
            r"\small",
            r"\textbf{c. Learned intervention}\par\smallskip",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{@{}llrrrr@{}}",
            r"\toprule",
            (
                r"Model & Horizon & $\Delta$accuracy (pp) & $\Delta$tokens & "
                r"$\Delta$utility & Signs \\"
            ),
            r"\midrule",
            *controller_rows,
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\endgroup",
            r"\end{table}",
            "",
            r"\begin{table}[!tbp]",
            r"\centering",
            (
                r"\caption{Horizon-adapted exact matched-frontier diagnostics. "
                r"Panel d uses the rule-defined median matched-token target within "
                r"the observed common overlap on exact observed curves with the "
                r"strict caliper and reports the number of defined seeds. Panel e "
                r"uses the corresponding rule-defined common-overlap matched-accuracy "
                r"target and reports the generated-"
                r"output-token contrast. Panel f reports in how many of the five "
                r"training seeds each controller contributes at least one exact "
                r"nondominated operating point. Brackets summarize optimizer-seed "
                r"variation; per-seed item-clustered intervals are reported in the "
                r"Supplement and compact reports. No interpolation or extrapolation "
                r"is used.}"
            ),
            r"\label{tab:horizon-adapted-v6-matched}",
            r"\begingroup",
            r"\setlength{\tabcolsep}{2.4pt}",
            r"\small",
            r"\textbf{d. Matched-token learned intervention}\par\smallskip",
            r"\begin{tabular}{@{}llrr@{}}",
            r"\toprule",
            r"Model & Horizon & Target tokens & $\Delta$accuracy (pp) \\",
            r"\midrule",
            *matched_rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\medskip",
            r"\textbf{e. Matched-accuracy learned intervention}\par\smallskip",
            r"\begin{tabular}{@{}llrr@{}}",
            r"\toprule",
            r"Model & Horizon & Target accuracy & $\Delta$tokens \\",
            r"\midrule",
            *matched_accuracy_rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\medskip",
            r"\textbf{f. Exact Pareto contribution}\par\smallskip",
            r"\begin{tabular}{@{}llrrr@{}}",
            r"\toprule",
            (
                r"Model & Horizon & Learned seeds & Disabled seeds & "
                r"Full-budget seeds \\"
            ),
            r"\midrule",
            *pareto_rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\endgroup",
            r"\end{table}",
            "",
        ]
    )


def split_horizon_table_sections(table: str) -> tuple[str, str]:
    """Separate secondary common-margin diagnostics from primary horizon tables."""
    effects_label = r"\label{tab:horizon-adapted-v6-effects}"
    matched_label = r"\label{tab:horizon-adapted-v6-matched}"
    effects_label_index = table.index(effects_label)
    matched_label_index = table.index(matched_label)
    effects_start = table.rfind(r"\begin{table}", 0, effects_label_index)
    matched_start = table.rfind(r"\begin{table}", 0, matched_label_index)
    if effects_start < 0 or matched_start <= effects_start:
        raise RuntimeError("cannot split the generated horizon tables")
    primary = table[:effects_start] + table[matched_start:]
    secondary = table[effects_start:matched_start].rstrip()
    return primary, secondary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.repo_root.resolve()
    source = root / "paper" / "source_data" / "current" / "reviewer_v6"
    matched = _load_json(source / "matched_frontier" / "matched_frontier_report.json")
    matched_token_rows = _load_csv(
        source / "matched_frontier" / "matched_token_summary.csv"
    )
    utility = _load_json(source / "utility_sensitivity" / "utility_sensitivity_report.json")
    if matched.get("status") != "ok" or utility.get("status") != "ok":
        raise RuntimeError("accepted V6 reports must have status=ok")
    table_dir = root / "paper" / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    (table_dir / "table_oracle_matched_v6.tex").write_text(
        build_matched_table(matched, matched_token_rows),
        encoding="utf-8",
        newline="\n",
    )
    (table_dir / "table_oracle_operating_metrics_v6.tex").write_text(
        build_oracle_metrics_table(matched_token_rows),
        encoding="utf-8",
        newline="\n",
    )
    (table_dir / "table_utility_sensitivity_v6.tex").write_text(
        build_utility_table(utility), encoding="utf-8", newline="\n"
    )
    horizon_path = source / "horizon_adaptation" / "horizon_adaptation_report.json"
    if horizon_path.is_file():
        horizon = _load_json(horizon_path)
        historical_long_budget = _load_json(
            root
            / "paper"
            / "source_data"
            / "current"
            / "reviewer_v5"
            / "long_budget_report.json"
        )
        frontier_path = (
            source
            / "horizon_matched_frontier"
            / "horizon_matched_frontier_report.json"
        )
        if not frontier_path.is_file():
            raise RuntimeError("accepted horizon matched-frontier report is missing")
        horizon_matched_frontier = _load_json(frontier_path)
        if horizon_matched_frontier.get("status") != "ok":
            raise RuntimeError("accepted horizon matched-frontier report must have status=ok")
        pareto_path = (
            source
            / "horizon_matched_frontier"
            / "horizon_pareto_summary.json"
        )
        if not pareto_path.is_file():
            raise RuntimeError("accepted horizon Pareto summary is missing")
        horizon_pareto = _load_json(pareto_path)
        horizon_tables = build_horizon_table(
            horizon,
            historical_long_budget,
            horizon_matched_frontier,
            horizon_pareto,
        )
        horizon_primary, horizon_secondary = split_horizon_table_sections(
            horizon_tables
        )
        (table_dir / "table_horizon_adapted_v6.tex").write_text(
            horizon_primary,
            encoding="utf-8",
            newline="\n",
        )
        (table_dir / "table_horizon_adapted_v6_secondary.tex").write_text(
            horizon_secondary,
            encoding="utf-8",
            newline="\n",
        )


if __name__ == "__main__":
    main()
