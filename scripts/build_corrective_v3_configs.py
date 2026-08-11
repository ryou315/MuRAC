"""Build immutable configuration snapshots for the causal-feature corrective rerun."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

SOURCE_DIR = Path("configs/experiment")
OUTPUT_DIR = SOURCE_DIR / "corrective_v3"
MAXIMUM_REASONING_TOKENS = 1024

MODELS = {
    "qwen3-8b": {
        "development_source": (
            "artifacts/m3/features-minimal-qwen3-8b/merged/feature_manifest.jsonl"
        ),
    },
    "deepseek-r1-distill-llama-8b": {
        "development_source": (
            "artifacts/m3/features-minimal-deepseek-r1-distill-llama-8b/merged/"
            "feature_manifest.jsonl"
        ),
    },
}

FINAL_ROOTS = (
    "math500-qwen3-8b",
    "aime-2024-2025-qwen3-8b",
    "math500-deepseek-r1-distill-llama-8b",
    "aime-2024-2025-deepseek-r1-distill-llama-8b",
)


def _read(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"configuration root must be a mapping: {path}")
    return value


def _write(name: str, config: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    destination = OUTPUT_DIR / name
    destination.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


def _model_key(path: str) -> str:
    if "deepseek-r1-distill-llama-8b" in path:
        return "deepseek-r1-distill-llama-8b"
    if "qwen3-8b" in path:
        return "qwen3-8b"
    raise ValueError(f"cannot identify model from path: {path}")


def _causal_manifest(source: str) -> str:
    if source.startswith("artifacts/m3/features-minimal-"):
        model = _model_key(source)
        return f"artifacts/corrective-v3/features/development-{model}/feature_manifest.jsonl"
    for root in FINAL_ROOTS:
        expected = f"artifacts/final/{root}/features/merged/feature_manifest.jsonl"
        if source == expected:
            return f"artifacts/corrective-v3/features/{root}/feature_manifest.jsonl"
    raise ValueError(f"unregistered feature manifest: {source}")


def _training_output(source: str) -> str:
    name = Path(source).name
    return f"artifacts/corrective-v3/training/{name}"


def _replace_training_artifact(path: str) -> str:
    prefixes = (
        "artifacts/m3/controller-minimal-",
        "artifacts/m4/reforc-train-minimal-",
        "artifacts/m4/lynx-train-minimal-",
        "artifacts/m4/terminator-train-minimal-",
        "artifacts/m4/learnstop-train-minimal-",
    )
    for prefix in prefixes:
        if path.startswith(prefix):
            directory, filename = path.rsplit("/", 1)
            return f"{_training_output(directory)}/{filename}"
    raise ValueError(f"unregistered training artifact: {path}")


def _final_root_from_trajectory(path: str) -> str:
    for root in FINAL_ROOTS:
        if path == f"artifacts/final/{root}/merged/m1_records.jsonl":
            return root
    raise ValueError(f"unregistered final trajectory path: {path}")


def _build_feature_configs() -> None:
    for model, values in MODELS.items():
        source = str(values["development_source"])
        _write(
            f"features_development_{model}_causal_v3.yaml",
            {
                "run_id": f"murac-corrective-v3-features-development-{model}",
                "input_manifest": source,
                "maximum_reasoning_tokens": MAXIMUM_REASONING_TOKENS,
                "output_dir": str(Path(_causal_manifest(source)).parent),
            },
        )
    for root in FINAL_ROOTS:
        source = f"artifacts/final/{root}/features/merged/feature_manifest.jsonl"
        _write(
            f"features_{root}_causal_v3.yaml",
            {
                "run_id": f"murac-corrective-v3-features-{root}",
                "input_manifest": source,
                "maximum_reasoning_tokens": MAXIMUM_REASONING_TOKENS,
                "output_dir": str(Path(_causal_manifest(source)).parent),
            },
        )


def _build_training_configs() -> None:
    source_names = [
        "m3_controller_minimal_qwen.yaml",
        "m3_controller_minimal_deepseek_llama.yaml",
        *[
            f"m4_{method}_train_minimal_{suffix}.yaml"
            for method in ("reforc", "lynx", "terminator", "learnstop")
            for suffix in ("qwen", "deepseek_llama")
        ],
    ]
    for source_name in source_names:
        config = _read(SOURCE_DIR / source_name)
        config["run_id"] = f"{config['run_id']}-causal-v3"
        config["feature_manifest"] = _causal_manifest(str(config["feature_manifest"]))
        old_output = str(config["output_dir"])
        new_output = _training_output(old_output)
        config["output_dir"] = new_output
        _write(f"{Path(source_name).stem}_causal_v3.yaml", config)

    replay_source = SOURCE_DIR / "m4_replay_minimal_qwen.yaml"
    replay = _read(replay_source)
    replay["run_id"] = f"{replay['run_id']}-causal-v3"
    replay["feature_manifest"] = _causal_manifest(str(replay["feature_manifest"]))
    replay["training_report"] = _replace_training_artifact(
        str(replay["training_report"])
    )
    replay["controller_weights"] = _replace_training_artifact(
        str(replay["controller_weights"])
    )
    replay["output_dir"] = "artifacts/corrective-v3/development/replay-qwen3-8b"
    _write("m4_replay_minimal_qwen_causal_v3.yaml", replay)

    ablation_source = SOURCE_DIR / "m4_ablation_matrix_minimal_qwen.yaml"
    ablation = _read(ablation_source)
    ablation["run_id"] = f"{ablation['run_id']}-causal-v3"
    ablation["base_training_config"] = (
        "configs/experiment/corrective_v3/"
        "m3_controller_minimal_qwen_causal_v3.yaml"
    )
    ablation["base_evaluation_config"] = (
        "configs/experiment/corrective_v3/"
        "m4_replay_minimal_qwen_causal_v3.yaml"
    )
    ablation["output_dir"] = "artifacts/corrective-v3/ablation-matrix-qwen3-8b"
    _write("m4_ablation_matrix_minimal_qwen_causal_v3.yaml", ablation)


def _build_evaluation_configs() -> None:
    methods = (
        "replay",
        "reforc",
        "lynx",
        "terminator",
        "learnstop",
        "conformal_thinking",
        "baselines",
    )
    for method in methods:
        for source in sorted(SOURCE_DIR.glob(f"m4_{method}_final_*.yaml")):
            config = _read(source)
            config["run_id"] = f"{config['run_id']}-causal-v3"
            for key in (
                "feature_manifest",
                "calibration_feature_manifest",
                "evaluation_feature_manifest",
            ):
                if key in config:
                    config[key] = _causal_manifest(str(config[key]))
            for key in ("training_report", "controller_weights", "weights"):
                if key in config:
                    config[key] = _replace_training_artifact(str(config[key]))
            trajectory_key = (
                "evaluation_trajectory_records"
                if "evaluation_trajectory_records" in config
                else "trajectory_records"
            )
            root = _final_root_from_trajectory(str(config[trajectory_key]))
            method_dir = "murac" if method == "replay" else method.replace("_", "-")
            config["output_dir"] = (
                f"artifacts/corrective-v3/evaluation/{root}/{method_dir}"
            )
            _write(f"{source.stem}_causal_v3.yaml", config)


def _build_comparison_configs() -> None:
    for source in sorted(SOURCE_DIR.glob("m4_compare_final_*.yaml")):
        config = _read(source)
        config["run_id"] = f"{config['run_id']}-causal-v3"
        first = str(config["policy_files"][0])
        root = next(root for root in FINAL_ROOTS if f"/{root}/" in first)
        rewritten = []
        for path in config["policy_files"]:
            value = str(path)
            suffix = value.split(f"artifacts/final/{root}/", maxsplit=1)[1]
            rewritten.append(f"artifacts/corrective-v3/evaluation/{root}/{suffix}")
        config["policy_files"] = rewritten
        config["output_file"] = (
            f"artifacts/corrective-v3/evaluation/{root}/primary_comparison.json"
        )
        _write(f"{source.stem}_causal_v3.yaml", config)


def main() -> None:
    _build_feature_configs()
    _build_training_configs()
    _build_evaluation_configs()
    _build_comparison_configs()
    expected = 50
    actual = len(list(OUTPUT_DIR.glob("*.yaml")))
    if actual != expected:
        raise RuntimeError(f"expected {expected} v3 configs, found {actual}")


if __name__ == "__main__":
    main()
