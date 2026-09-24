"""Keeps CLAUDE.md's "Finding code" index honest.

Every module under src/rsna must have a row in the index, and the modules the
Prep Env imports (data/, preprocess/) must not import torch at module level.
Rows pointing at files that do not exist yet are allowed: they say where new code goes.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "rsna"
INDEX = (ROOT / "CLAUDE.md").read_text(encoding="utf8")
# container_check.py: its renderer is tested in the Prep Env; only measure_cuda imports torch.
TORCH_FREE = ("data", "preprocess", "container_check.py")


def modules():
    return [p for p in SRC.rglob("*.py") if p.name != "__init__.py"]


def test_every_module_is_in_the_index():
    missing = []
    for path in modules():
        rel = path.relative_to(ROOT).as_posix()
        pkg = path.parent.relative_to(ROOT).as_posix() + "/"
        if f"`{rel}`" not in INDEX and f"`{pkg}`" not in INDEX:
            missing.append(rel)
    assert not missing, f"Add a row to the 'Finding code' index in CLAUDE.md for: {missing}"


def test_prep_env_modules_do_not_import_torch_at_module_level():
    offenders = []
    for path in modules():
        if path.relative_to(SRC).parts[0] not in TORCH_FREE:
            continue
        tree = ast.parse(path.read_text(encoding="utf8"))
        for node in tree.body:
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            if any(n == "torch" or n.startswith("torch.") for n in names):
                offenders.append(path.relative_to(ROOT).as_posix())
    assert not offenders, f"Import torch inside the function that needs it, not at module level: {offenders}"
