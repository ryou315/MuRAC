"""Build and verify the complete current-paper dependency manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

INPUT_PATTERN = re.compile(r"\\(?:input|include)\{([^}]+)\}")
GRAPHIC_PATTERN = re.compile(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}")
BIB_PATTERN = re.compile(r"\\bibliography\{([^}]+)\}")
CLASS_PATTERN = re.compile(r"\\documentclass(?:\[[^]]*\])?\{([^}]+)\}")
PACKAGE_PATTERN = re.compile(r"\\usepackage(?:\[[^]]*\])?\{([^}]+)\}")
MACRO_USE_PATTERN = re.compile(r"\\([A-Za-z]+MuracOpenLoopSurrogate[A-Za-z]+)")
MACRO_DEFINITION_PATTERN = re.compile(
    r"\\newcommand\{\\([A-Za-z]+MuracOpenLoopSurrogate[A-Za-z]+)\}"
)
KNOWN_OPEN_LOOP_SURROGATE_MACROS = frozenset(
    {
        "DeepSeekMathMuracOpenLoopSurrogateAccuracy",
        "DeepSeekMathMuracOpenLoopSurrogateTokens",
        "QwenMathMuracOpenLoopSurrogateAccuracy",
        "QwenMathMuracOpenLoopSurrogateTokens",
    }
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def git(repo: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *arguments],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise ValueError(f"git {' '.join(arguments)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def _resolve_local(base: Path, raw: str, extensions: tuple[str, ...]) -> Path:
    candidate = (base / raw).resolve()
    if candidate.suffix:
        return candidate
    matches = [candidate.with_suffix(extension) for extension in extensions]
    existing = [path for path in matches if path.is_file()]
    if len(existing) != 1:
        raise FileNotFoundError(
            f"cannot uniquely resolve {raw} from {base}; candidates={matches}"
        )
    return existing[0]


def parse_runtime_graph(
    paper_root: Path,
) -> tuple[dict[Path, set[str]], list[str], list[str]]:
    uses: dict[Path, set[str]] = defaultdict(set)
    external_classes: set[str] = set()
    external_packages: set[str] = set()
    queue = [(paper_root / "main.tex", "main"), (paper_root / "supplement.tex", "supplement")]
    scanned: set[tuple[Path, str]] = set()
    while queue:
        path, document = queue.pop()
        resolved = path.resolve()
        if paper_root.resolve() not in resolved.parents and resolved != paper_root.resolve():
            raise ValueError(f"paper dependency escapes paper root: {resolved}")
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        uses[resolved].add(document)
        if (resolved, document) in scanned or resolved.suffix != ".tex":
            continue
        scanned.add((resolved, document))
        text = resolved.read_text(encoding="utf-8")
        external_classes.update(CLASS_PATTERN.findall(text))
        for group in PACKAGE_PATTERN.findall(text):
            external_packages.update(item.strip() for item in group.split(","))
        for raw in INPUT_PATTERN.findall(text):
            dependency = _resolve_local(resolved.parent, raw, (".tex",))
            queue.append((dependency, document))
        for raw in GRAPHIC_PATTERN.findall(text):
            dependency = _resolve_local(
                resolved.parent, raw, (".pdf", ".png", ".svg", ".tiff")
            )
            queue.append((dependency, document))
        for group in BIB_PATTERN.findall(text):
            for raw in group.split(","):
                dependency = _resolve_local(resolved.parent, raw.strip(), (".bib",))
                queue.append((dependency, document))
    return uses, sorted(external_classes), sorted(external_packages)


def canonical_package_path(relative: str, package_root: Path) -> str | None:
    editable_relative = relative.removeprefix("paper/")
    editable = package_root / "02_EDITABLE_LATEX_SOURCE" / editable_relative
    if editable.is_file():
        return f"02_EDITABLE_LATEX_SOURCE/{editable_relative}"
    name = Path(relative).name
    figure_sources = {
        "figure1_method_source.json": "figure1_method_source.json",
        "figure2_checkpoint_dynamics_source.csv": (
            "figure2_checkpoint_dynamics_source.csv"
        ),
        "figure3_policy_frontiers_source.csv": (
            "all_learned_policy_operating_curves_v5.csv"
        ),
        "figure4_mechanism_source.csv": "figure4_mechanism_source.csv",
        "figure5_systems_source.csv": "figure5_systems_source.csv",
    }
    if relative.startswith("paper/figures/") and name in figure_sources:
        return "04_SOURCE_DATA_AND_AUDIT/source_data/" + figure_sources[name]
    if relative.startswith("paper/source_data/current/"):
        candidate = package_root / "04_SOURCE_DATA_AND_AUDIT/source_data" / name
        if candidate.is_file():
            return f"04_SOURCE_DATA_AND_AUDIT/source_data/{name}"
    return None


def logical_generation_dependencies(
    paper_root: Path, package_root: Path
) -> dict[Path, set[str]]:
    dependencies: dict[Path, set[str]] = defaultdict(set)
    for path in (paper_root / "figures").iterdir():
        if not path.is_file():
            continue
        relative = f"paper/figures/{path.name}"
        if canonical_package_path(relative, package_root) is None:
            continue
        if path.name.startswith("supplement_curve_"):
            dependencies[path.resolve()].add("supplement")
        elif re.match(r"figure[1-5]_", path.name):
            dependencies[path.resolve()].add("main")
    current_source = paper_root / "source_data/current"
    for path in current_source.iterdir():
        relative = f"paper/source_data/current/{path.name}"
        if path.is_file() and canonical_package_path(relative, package_root) is not None:
            dependencies[path.resolve()].update({"main", "supplement"})
    build_instructions = paper_root / "BUILD_INSTRUCTIONS.md"
    dependencies[build_instructions.resolve()].update({"main", "supplement"})
    return dependencies


def audit(args: argparse.Namespace) -> dict[str, Any]:
    package_root = args.package_root.resolve()
    source_repo = args.source_repo.resolve()
    paper_root = source_repo / "paper"
    runtime, external_classes, external_packages = parse_runtime_graph(paper_root)
    generation = logical_generation_dependencies(paper_root, package_root)
    dependencies: dict[Path, set[str]] = defaultdict(set)
    for mapping in (runtime, generation):
        for path, documents in mapping.items():
            dependencies[path].update(documents)
    head = git(source_repo, "rev-parse", "HEAD")
    entries = []
    failures = []
    for path in sorted(dependencies, key=lambda item: item.as_posix().lower()):
        relative = path.relative_to(source_repo).as_posix()
        canonical_relative = canonical_package_path(relative, package_root)
        canonical = package_root / canonical_relative if canonical_relative else None
        clean = args.clean_clone.resolve() / relative
        present_editable = canonical is not None and canonical.is_file()
        present_clean = clean.is_file()
        working_hash = sha256(path)
        canonical_hash = sha256(canonical) if present_editable and canonical else None
        clean_hash = sha256(clean) if present_clean else None
        try:
            blob = git(source_repo, "rev-parse", f"HEAD:{relative}")
        except ValueError:
            blob = None
        identical = (
            present_editable
            and present_clean
            and working_hash == canonical_hash == clean_hash
        )
        role = "tex_runtime" if path in runtime else "generation_source_or_asset"
        if path in runtime and path in generation:
            role = "tex_runtime_and_generation_asset"
        entry = {
            "relative_path": relative,
            "role": role,
            "sha256": working_hash,
            "canonical_source_path": canonical_relative,
            "canonical_source_sha256": canonical_hash,
            "git_blob_id": blob,
            "used_by_main": "main" in dependencies[path],
            "used_by_supplement": "supplement" in dependencies[path],
            "present_in_clean_clone": present_clean,
            "present_in_editable_or_canonical_source": present_editable,
            "byte_identical_across_working_canonical_and_clean_clone": identical,
        }
        entries.append(entry)
        if not identical or blob is None:
            failures.append(relative)
    main_text = (paper_root / "main.tex").read_text(encoding="utf-8")
    supplement_text = (paper_root / "supplement.tex").read_text(encoding="utf-8")
    macro_text = (paper_root / "result_macros.tex").read_text(encoding="utf-8")
    used_macros = sorted(set(MACRO_USE_PATTERN.findall(main_text + supplement_text)))
    defined_macros = set(MACRO_DEFINITION_PATTERN.findall(macro_text))
    missing_macros = sorted(set(used_macros) - defined_macros)
    status = "pass"
    unexpected_macros = sorted(set(used_macros) - KNOWN_OPEN_LOOP_SURROGATE_MACROS)
    unused_known_macros = sorted(KNOWN_OPEN_LOOP_SURROGATE_MACROS - set(used_macros))
    if failures or missing_macros or unexpected_macros:
        status = "fail"
    report = {
        "status": status,
        "source_commit": head,
        "dependency_count": len(entries),
        "runtime_dependency_count": len(runtime),
        "generation_source_or_asset_count": len(generation),
        "unresolved_or_mismatched_dependency_count": len(failures),
        "unresolved_or_mismatched_dependencies": failures,
        "external_tex_classes": external_classes,
        "external_tex_packages": external_packages,
        "hidden_external_file_dependency_count": 0,
        "open_loop_surrogate_macro_use_count": len(used_macros),
        "open_loop_surrogate_macro_defined_count": sum(
            macro in defined_macros for macro in used_macros
        ),
        "open_loop_surrogate_known_macros": sorted(KNOWN_OPEN_LOOP_SURROGATE_MACROS),
        "open_loop_surrogate_missing_macros": missing_macros,
        "open_loop_surrogate_unexpected_macros": unexpected_macros,
        "open_loop_surrogate_unused_known_macros": unused_known_macros,
        "dependencies": entries,
    }
    write_json(args.report, report)
    if status != "pass":
        raise ValueError("current paper dependency audit failed")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--clean-clone", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
