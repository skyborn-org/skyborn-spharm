# Agent & Contributor Verification Guide (`skyborn-spharm`)

This repository uses a unified Python + Rust quality toolchain enforced in `.github/workflows/ci.yml`.
Run the commands below locally to match CI checks before pushing.

## Style & Formatting Standards

- **Python**: Ruff is the single source of truth for linting, import sorting (`I`), and formatting at `line-length = 110` (configured in `pyproject.toml`, excluding `fortran_ref`).
- **Rust**: `cargo fmt` and `cargo clippy` (Tier 1 & Tier 2 across default, `--all-features`, and `--no-default-features`) are enforced on the workspace.

## Pre-Commit Hooks

Install and run pre-commit hooks locally:

```bash
pre-commit install
pre-commit run --all-files
```

## Python Checks (Matches `hygiene-check`)

### Ruff Lint & Format

```bash
# Check lint and import sorting (CI gate)
ruff check --no-cache src tests tools

# Check formatting (CI gate)
ruff format --check --no-cache src tests tools

# Auto-fix lint/imports and format in place
ruff check --fix src tests tools
ruff format src tests tools
```

### Static Type Checking (Mypy — Python 3.10 & 3.12)

```bash
mypy --cache-dir=/dev/null --python-version 3.10 src/skybornspharm tools/fast_verify.py tools/check_ci_guardrails.py
mypy --cache-dir=/dev/null --python-version 3.12 src/skybornspharm tools/fast_verify.py tools/check_ci_guardrails.py
```

### Repository Guardrails & Duplication Check

The guardrail script uses only the Python standard library and verifies privacy/local-path hygiene, lazy import boundaries, `#[allow(dead_code)]` bans, test naming, PR-diff safety checks, `.github/dependabot.yml` (`version: 2` with `cargo`, `pip`, and `github-actions` ecosystems), and workflow job `timeout-minutes` bounds.

```bash
# Privacy, lazy-import, architectural guardrails, and CPD (<= 0.5%)
python3 -B tools/check_ci_guardrails.py --cpd --cpd-threshold 0.5

# Include PR-diff checks against origin/main
python3 -B tools/check_ci_guardrails.py --base-ref origin/main --cpd --cpd-threshold 0.5
```

### Workflow Job Timeouts

- Every runnable GitHub Actions job under `.github/workflows/*.yml` and `.github/workflows/*.yaml` must declare an explicit positive integer `timeout-minutes` value of `60` or less.
- Reusable workflow caller jobs that declare `uses:` without `runs-on:` are exempt because GitHub Actions forbids `timeout-minutes` on caller jobs.
- Keep `src/`, `tests/`, and `tools/` free of `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.ruff_cache/`, and `.mypy_cache/`.

### GitHub Actions Workflow Lint

```bash
actionlint
```

## Rust Checks (Matches `rust-quality` & `rust-test`)

```bash
# Formatting
cargo fmt --all -- --check

# Rustdoc with warnings denied
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps

# Clippy Tier 1 & Tier 2 across default, --all-features, and --no-default-features
TIER1_FLAGS=(
  -A clippy::all -D clippy::correctness -D clippy::suspicious
  -D clippy::todo -D clippy::unimplemented -D clippy::disallowed_methods
  -D clippy::undocumented_unsafe_blocks -D warnings
)
TIER2_FLAGS=(
  -A clippy::all -D clippy::correctness -D clippy::suspicious
  -D clippy::perf -D clippy::panic -D clippy::panic_in_result_fn
  -D clippy::unwrap_used -D clippy::expect_used
  -D clippy::checked_conversions -D clippy::undocumented_unsafe_blocks
  -D clippy::todo -D clippy::unimplemented -D clippy::disallowed_methods
  -D warnings
)
cargo clippy --workspace --all-targets --profile fast-test -- "${TIER1_FLAGS[@]}"
cargo clippy --workspace --lib --bins --profile fast-test -- "${TIER2_FLAGS[@]}"
cargo clippy --workspace --all-features --all-targets --profile fast-test -- "${TIER1_FLAGS[@]}"
cargo clippy --workspace --all-features --lib --bins --profile fast-test -- "${TIER2_FLAGS[@]}"
cargo clippy --workspace --no-default-features --all-targets --profile fast-test -- "${TIER1_FLAGS[@]}"
cargo clippy --workspace --no-default-features --lib --bins --profile fast-test -- "${TIER2_FLAGS[@]}"

# Rust unit tests
cargo nextest run --cargo-profile fast-test --no-fail-fast --workspace
```

## Python Tests (Matches `python-test`)

Build the extension with `maturin` and run `pytest`:

```bash
maturin develop --release
python3 -B -m pytest -o addopts= -p no:cacheprovider -q tests
```

## Diff-Aware Fast Verification

Run the diff-aware local verification planner (automatically selects Rust/Python checks based on changed files):

```bash
python3 -B tools/fast_verify.py
```
