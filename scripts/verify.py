"""Project verification script for HillAgri Advisor.

Checks:
(a) python -m compileall on src, app, scripts
(b) pytest -q
(c) scan all .py files for forbidden placeholders or pass-only functions
(d) check that referenced results/ files exist
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_TOKENS = [
    "TO" + "DO",
    "FIX" + "ME",
    "NotImplemented" + "Error",
    "lor" + "em",
]
SCAN_DIRS = ["src", "app", "scripts", "tests"]


def check_compileall() -> tuple[bool, str]:
    targets = [str(ROOT / d) for d in ["src", "app", "scripts"] if (ROOT / d).exists()]
    if not targets:
        return False, "No target directories found for compileall."
    proc = subprocess.run(
        [sys.executable, "-m", "compileall", "-q", *targets],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return False, f"compileall failed:\n{proc.stdout}\n{proc.stderr}"
    return True, "compileall passed on src, app, scripts."


def check_pytest() -> tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return False, f"pytest failed:\n{proc.stdout}\n{proc.stderr}"
    summary = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "ok"
    return True, f"pytest passed ({summary})."


def _is_pass_only_func(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    body = node.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    return len(body) == 1 and isinstance(body[0], ast.Pass)


def check_placeholders() -> tuple[bool, str]:
    issues: list[str] = []
    py_files: list[Path] = []
    for d in SCAN_DIRS:
        base = ROOT / d
        if base.exists():
            py_files.extend(sorted(base.rglob("*.py")))
    for root_py in ["config.py", "run.py"]:
        p = ROOT / root_py
        if p.exists():
            py_files.append(p)

    for path in py_files:
        rel = path.relative_to(ROOT)
        text = path.read_text(encoding="utf-8")
        for idx, line in enumerate(text.splitlines(), start=1):
            for token in FORBIDDEN_TOKENS:
                if re.search(rf"\b{re.escape(token)}\b", line, flags=re.IGNORECASE):
                    issues.append(f"{rel}:{idx} contains '{token}'")
        try:
            tree = ast.parse(text, filename=str(path))
        except SyntaxError as exc:
            issues.append(f"{rel}:{exc.lineno} SyntaxError: {exc.msg}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if _is_pass_only_func(node):
                    issues.append(f"{rel}:{node.lineno} function '{node.name}' body is only pass")

    if issues:
        return False, "Placeholder/pass scan failed:\n  " + "\n  ".join(issues)
    return True, f"Placeholder/pass scan passed ({len(py_files)} Python files checked)."


def check_results_references() -> tuple[bool, str]:
    results_dir = ROOT / "results"
    if not results_dir.exists():
        return False, "results/ directory does not exist."

    missing: list[str] = []
    checked = 0
    pattern = re.compile(r"results/([A-Za-z0-9_./-]+\.(?:csv|json|png))")
    docs_to_scan: list[Path] = []
    for folder in [ROOT / "docs" / "daily_logs", ROOT / "docs" / "final"]:
        if folder.exists():
            docs_to_scan.extend(folder.rglob("*.txt"))
            docs_to_scan.extend(folder.rglob("*.md"))

    for doc in docs_to_scan:
        content = doc.read_text(encoding="utf-8")
        for match in pattern.finditer(content):
            rel_path = "results/" + match.group(1)
            if "*" in rel_path:
                continue
            checked += 1
            if not (ROOT / rel_path).exists():
                missing.append(f"{rel_path} (referenced in {doc.relative_to(ROOT)})")

    if missing:
        return False, "Missing referenced results files:\n  " + "\n  ".join(missing)
    return True, f"Results references check passed ({checked} references verified)."


def main() -> int:
    checks = [
        ("compileall", check_compileall),
        ("pytest", check_pytest),
        ("placeholder_scan", check_placeholders),
        ("results_refs", check_results_references),
    ]
    all_ok = True
    print("=== HillAgri Advisor Verification ===")
    for name, fn in checks:
        ok, msg = fn()
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {msg}")
        if not ok:
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
