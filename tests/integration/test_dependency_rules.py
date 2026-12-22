"""Enforces the dependency rules in AGENTS.md."""

import ast
from pathlib import Path

import pytest

PACKAGES = Path(__file__).parents[2] / "packages"
ALLOWED = {
    "contracts": set(),
    "core": {"contracts"},
    "monitor": {"contracts"},
    "studio": {"contracts", "core", "monitor"},
}


@pytest.mark.parametrize("package", ALLOWED)
def test_package_imports_only_what_it_may(package: str) -> None:
    files = list((PACKAGES / package / "src").rglob("*.py"))
    assert files
    for path in files:
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
                if node.module == "neuroscope":
                    names = [f"neuroscope.{alias.name}" for alias in node.names]
            for name in names:
                parts = name.split(".")
                if parts[0] == "neuroscope":
                    assert parts[1] in ALLOWED[package] | {package}, f"{path}: {name}"


@pytest.mark.parametrize("package", ALLOWED)
def test_namespace_has_no_init(package: str) -> None:
    assert not (PACKAGES / package / "src/neuroscope/__init__.py").exists()
