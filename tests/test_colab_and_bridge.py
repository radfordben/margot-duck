"""Tests for Google Colab notebook integrity and GPU bridge commands."""

from __future__ import annotations

import ast
import json

from margot_duck.contract import REPO_ROOT
from margot_duck.skills.base import list_skills
from margot_duck.training.mjlab_bridge import (
    colab_cli_command,
    colab_notebook_url,
    generate_mjlab_task_stub,
    mjlab_train_command,
)


def test_colab_notebook_is_valid_nbformat_and_parses() -> None:
    nb_path = REPO_ROOT / "notebooks" / "microduck_colab_train.ipynb"
    assert nb_path.exists()
    raw = nb_path.read_text(encoding="utf-8")
    assert "hf-jobs" not in raw.lower()
    assert "hf_jobs" not in raw.lower()

    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6

    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        # Every code cell must be valid Python (no stray shell magics or syntax errors)
        ast.parse(src, filename=f"microduck_colab_train.ipynb#cell_{idx}")


def test_colab_and_mjlab_commands_cover_all_skills() -> None:
    url = colab_notebook_url()
    assert "colab.research.google.com" in url
    assert url.endswith("notebooks/microduck_colab_train.ipynb")

    for spec in list_skills():
        cmd_mjlab = mjlab_train_command(spec.name)
        assert spec.mjlab_task_id in cmd_mjlab
        assert "--hf-jobs" not in cmd_mjlab

        cmd_colab_mj = colab_cli_command(spec.name, gpu="L4", mode="mjlab")
        assert "colab run --gpu L4 --timeout 0 scripts/colab_train.py" in cmd_colab_mj
        assert spec.mjlab_task_id in cmd_colab_mj

        cmd_colab_loc = colab_cli_command(spec.name, gpu="A100", mode="local")
        assert "colab run --gpu A100 --timeout 0 scripts/colab_train.py" in cmd_colab_loc
        assert f"--skill {spec.name}" in cmd_colab_loc

        stub = generate_mjlab_task_stub(spec)
        assert f"make_microduck_{spec.name}_env_cfg" in stub
        assert "hf-jobs" not in stub.lower()

    runner = REPO_ROOT / "scripts" / "colab_train.py"
    assert runner.exists()
    ast.parse(runner.read_text(encoding="utf-8"), filename=str(runner))
