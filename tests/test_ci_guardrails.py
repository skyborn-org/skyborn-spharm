"""Offline unit tests for workflow SHA-pinning guardrails in tools/check_ci_guardrails.py."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_guardrails():
    path = REPO_ROOT / "tools" / "check_ci_guardrails.py"
    spec = importlib.util.spec_from_file_location("check_ci_guardrails", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


guardrails = _load_guardrails()


def test_workflow_action_pins_accepts_sha_local_and_digest_docker() -> None:
    wf = (
        "name: CI\n"
        "jobs:\n"
        "  build:\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 15\n"
        "    steps:\n"
        "      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7\n"
        '      - uses: "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0" # v7\n'
        "      - uses: ./.github/actions/setup-env\n"
        f"      - uses: docker://alpine@sha256:{'a' * 64}\n"
        "      - run: |\n"
        "          uses: actions/checkout@v7\n"
        "  reusable:\n"
        "    uses: ./.github/workflows/shared.yml\n"
    )
    assert guardrails.check_workflow_action_pins_source(wf, ".github/workflows/ci.yml") == []


def test_workflow_action_pins_rejects_mutable_refs_and_unpinned_docker(tmp_path: pathlib.Path) -> None:
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "unpinned.yml").write_text(
        "name: Unpinned\n"
        "jobs:\n"
        "  publish:\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 10\n"
        "    steps:\n"
        "      - uses: actions/checkout@v7\n"
        "      - uses: pypa/gh-action-pypi-publish@release/v1\n"
        "      - uses: actions/setup-python@3D3C42E5AAC5BA805825DA76410C181273BA90B1\n"
        "      - uses: docker://alpine:3.20\n",
        encoding="utf-8",
    )
    (wf_dir / "extra.yaml").write_text(
        "name: Extra\njobs:\n  call:\n    uses: org/repo/.github/workflows/reusable.yml@main\n",
        encoding="utf-8",
    )
    errs = guardrails.scan_workflow_action_pins(tmp_path)
    assert len(errs) == 5, errs
    assert any(
        ".github/workflows/unpinned.yml:7:" in e
        and "actions/checkout@v7" in e
        and "<owner>/<repo>@<40-hex-sha> # <version>" in e
        for e in errs
    )
    assert any(".github/workflows/unpinned.yml:8:" in e and "release/v1" in e for e in errs)
    assert any(".github/workflows/unpinned.yml:9:" in e for e in errs)
    assert any(".github/workflows/unpinned.yml:10:" in e and "docker://alpine:3.20" in e for e in errs)
    assert any(".github/workflows/extra.yaml:4:" in e and "reusable.yml@main" in e for e in errs)
    assert guardrails.scan_workflow_action_pins(REPO_ROOT) == []
