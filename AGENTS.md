# Agent Guidelines for skyborn-spharm

## Verification and CI Guardrails

Run the repository CI guardrails before committing or opening a pull request:

```bash
python3 -B tools/check_ci_guardrails.py
```

When checking against a base branch or running copy-paste duplication checks, match `.github/workflows/ci.yml`:

```bash
python3 -B tools/check_ci_guardrails.py --base-ref origin/main --cpd --cpd-threshold 0.5
```

The guardrail script uses only the Python standard library and verifies privacy/local-path hygiene, lazy import boundaries, `#[allow(dead_code)]` bans, test naming, PR-diff safety checks, and `.github/dependabot.yml` (`version: 2` with `cargo`, `pip`, and `github-actions` ecosystems).

## Python and Rust Checks

- Lint Python code with `ruff check --no-cache src tests tools`.
- Typecheck with `mypy --cache-dir=/dev/null --python-version 3.10 src/skybornspharm tools/fast_verify.py tools/check_ci_guardrails.py` (and `--python-version 3.12`).
- Use `python3 -B tools/fast_verify.py` for diff-aware verification routing.
