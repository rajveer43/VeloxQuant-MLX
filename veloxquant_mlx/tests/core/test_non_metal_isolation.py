"""Guards the invariants that let tests/non_metal/ run on Linux without mlx.

See docs/CI_AND_TESTING.md#the-non_metal-subdirectory. These are structural
checks only; the real proof is the ``non-metal-unit`` workflow, which runs on a
runner where ``import mlx`` fails.
"""

from __future__ import annotations

from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parents[1]
_NON_METAL = _TESTS_DIR / "non_metal"
_WORKFLOW = _TESTS_DIR.parents[1] / ".github" / "workflows" / "non-metal-unit.yml"


def test_non_metal_dir_is_not_a_package():
    # An __init__.py would make pytest import these files as
    # veloxquant_mlx.tests.non_metal.*, executing veloxquant_mlx/__init__.py
    # (which imports mlx) and breaking the Linux job.
    assert _NON_METAL.is_dir()
    assert not (_NON_METAL / "__init__.py").exists()


def test_non_metal_files_never_import_the_package_directly():
    # Loading by file path is the contract; a plain import pulls in mlx.
    offenders = [
        f.name
        for f in _NON_METAL.glob("test_*.py")
        if any(
            line.startswith(("import veloxquant_mlx", "from veloxquant_mlx"))
            for line in f.read_text(encoding="utf-8").splitlines()
        )
    ]
    assert offenders == []


def test_linux_workflow_cuts_off_ancestor_package_imports():
    if not _WORKFLOW.is_file():
        pytest.skip("workflow not present (running from an sdist, not a checkout)")
    text = _WORKFLOW.read_text(encoding="utf-8")
    assert "veloxquant_mlx/tests/non_metal/" in text
    # Without this flag pytest imports veloxquant_mlx/__init__.py at setup.
    assert "--confcutdir=veloxquant_mlx/tests/non_metal" in text
