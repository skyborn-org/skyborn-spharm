"""Offline unit tests for workflow SHA-pinning and supply-chain guardrails in tools/check_ci_guardrails.py."""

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


def test_workflow_supply_chain_guard_accepts_pinned_workflows(tmp_path: pathlib.Path) -> None:
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "pinned.yml").write_text(
        "name: Pinned\n"
        "jobs:\n"
        "  build:\n"
        "    runs-on: ubuntu-latest\n"
        "    timeout-minutes: 10\n"
        "    steps:\n"
        "      - run: |\n"
        "          IMAGE=quay.io/pypa/manylinux_2_28_x86_64@sha256:8b07e7e2\n"
        "          curl --proto '=https' --tlsv1.2 -sSfL -o /tmp/a.tgz https://example.com/a.tgz\n"
        "          printf '%s  %s\\n' \"$SHA\" /tmp/a.tgz | sha256sum -c -\n"
        "          gh release download v1.7.12 --repo rhysd/actionlint --pattern '*.tar.gz'\n",
        encoding="utf-8",
    )
    assert guardrails.scan_workflow_supply_chain(tmp_path) == []


def test_workflow_supply_chain_guard_rejects_unpinned_and_piped_downloads(tmp_path: pathlib.Path) -> None:
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "unsafe.yml").write_text(
        "name: Unsafe\n"
        "jobs:\n"
        "  build:\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 10\n"
        "    steps:\n"
        "      - run: |\n"
        "          docker pull quay.io/pypa/manylinux_2_28_x86_64:latest\n"
        "          curl --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y\n"
        "          wget -qO- https://example.com/install.sh \\\n"
        "            | bash\n"
        "          gh release download --repo rhysd/actionlint --pattern '*_linux_amd64.tar.gz'\n",
        encoding="utf-8",
    )
    errs = guardrails.scan_workflow_supply_chain(tmp_path)
    assert len(errs) == 4, errs
    assert any(":8:" in e and ":latest" in e for e in errs)
    assert any(":9:" in e and "curl/wget" in e for e in errs)
    assert any(":10:" in e and "curl/wget" in e for e in errs)
    assert any(":12:" in e and "gh release download" in e for e in errs)
