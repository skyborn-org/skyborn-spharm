#!/usr/bin/env python3
"""Repository guardrails for skyborn-spharm: privacy, lazy imports, dead_code/allow bans,
test naming, oversized-file advisory, PR-diff hygiene, and pure-Python CPD.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import os
import pathlib
import re
import shlex
import subprocess
import sys
import time
import zlib
from bisect import bisect_right
from dataclasses import dataclass

sys.dont_write_bytecode = True

LOCAL_PATH_PREFIXES = ("/" + "Users/", "/" + "Volumes/")
PRIVACY_PATTERNS: tuple[str, ...] = (
    "/" + "Users/",
    "/" + "Volumes/",
    "gdou" + "_sugon",
    "gdou" + "_GPU",
    "gdou" + "_liuclei",
    "qy" + "su",
    "/data" + "3/",
    "/data" + "4/",
)
PRIVACY_REGEXES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b" + "comp" + r"ute\d+\b"),
    re.compile(r"\b" + "su" + r"qianye\b"),
)
PRIVACY_ROOTS = ("rust", "src", "tests", "tools", ".github", "docs")
BINARY_SUFFIXES = frozenset(
    {
        ".nc",
        ".h5",
        ".zst",
        ".mp4",
        ".gif",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".ico",
        ".woff2",
        ".svg",
        ".so",
        ".pyd",
        ".dylib",
        ".dll",
    }
)

FORBIDDEN_HEAVY_TOP_IMPORTS = frozenset({"xarray", "dask", "pandas", "matplotlib", "scipy"})

DEAD_CODE_RE = re.compile(r"allow\([^)]*dead_code")
ALLOW_SAFETY_CLIPPY_RE = re.compile(
    r"allow\([^)]*clippy::(?:"
    r"panic|panic_in_result_fn|unwrap_used|expect_used|undocumented_unsafe_blocks|"
    r"arithmetic_side_effects|indexing_slicing|checked_conversions|"
    r"cast_possible_truncation|cast_sign_loss|cast_possible_wrap|"
    r"todo|unimplemented|disallowed_methods"
    r")\b"
)

OVERSIZED_FILE_LINE_THRESHOLD = 3000

TEST_ISSUE_SUFFIX_RE = re.compile(r"^test_.*_[0-9]+\.(?:py|rs)$", re.IGNORECASE)
TEST_FILENAME_BAD_RE = re.compile(
    r"(?:^|[_-])(?:issues?|milestones?|audits?|waves?|regressions?)(?:[_.-]|\d|$)"
    r"|(?:^|[_-])batch(?:[_-]?\d+[a-z]?|_(?:fix|cleanup|audit|refactor))(?:[_.-]|$)"
    r"|(?:^|[_-])(?:phase|stage)[_-]?\d+[a-z]?(?:[_.-]|$)"
    r"|(?:^|[_-])(?:phase|stage)_(?:fix|cleanup|audit|refactor)(?:[_.-]|$)"
    r"|(?:^|[_-])(?:pr|bug)[_-]?\d+(?:[_.-]|$)"
    r"|(?:^|[_-])(?:p[0-2]|w\d+)(?:[_.-]|$)",
    re.IGNORECASE,
)
TEST_IDENT_BAD_RE = re.compile(
    r"(?:^|_)(?:issues?|milestones?|audits?|waves?|regressions?)(?:_|\d|$)"
    r"|(?:^|_)batch(?:[_-]?\d+[a-z]?|_(?:fix|cleanup|audit|refactor))(?:_|$)"
    r"|(?:^|_)(?:phase|stage)[_-]?\d+[a-z]?(?:_|$)"
    r"|(?:^|_)(?:phase|stage)_(?:fix|cleanup|audit|refactor)(?:_|$)"
    r"|(?:^|_)(?:pr|bug)[_-]?\d+(?:_|$)"
    r"|(?:^|_)(?:p[0-2]|w\d+)(?:_|$)",
    re.IGNORECASE,
)
PY_TEST_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(")
PY_TEST_CLASS_RE = re.compile(r"^\s*class\s+(Test[A-Za-z0-9_]+)\b")
RS_FN_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z0-9_]+)\s*[<(]")
RS_MOD_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z0-9_]+)\b")
RS_TEST_ATTR_RE = re.compile(r"^\s*#\[(?:[A-Za-z0-9_:]+\s*::\s*)?test(?:\(|\])")

INTERNAL_LIB_NAME_RE = re.compile(r"(?:^|_)(?:numpy|np|xarray|xr|dask)(?:_|$)", re.IGNORECASE)
APPROVED_INTERNAL_LIB_SHIMS = frozenset(
    {
        "_loaded_xarray",
        "_xarray_types",
        "_has_dask_array",
        "_as_dask_array",
    }
)
DEPENDABOT_CONFIG_REL_PATH = ".github/dependabot.yml"
REQUIRED_DEPENDABOT_ECOSYSTEMS: tuple[str, ...] = ("cargo", "pip", "github-actions")
DEPENDABOT_VERSION_RE = re.compile(r"^version\s*:\s*2\s*$")
DEPENDABOT_ECOSYSTEM_RE = re.compile(r"^\s*-?\s*package-ecosystem\s*:\s*['\"]?([A-Za-z0-9_-]+)['\"]?\s*$")

MAX_WORKFLOW_JOB_TIMEOUT_MINUTES = 60
WORKFLOW_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
WORKFLOW_DOCKER_DIGEST_RE = re.compile(r"^docker://[^@\s]+@sha256:[0-9a-f]{64}$")
_YAML_KEY_RE = re.compile(r"""^(?:'([^']+)'|"([^"]+)"|([A-Za-z0-9_.-]+))\s*:(?:\s*(.*))?$""")
_YAML_BLOCK_SCALAR_RE = re.compile(r"^[|>](?:[+-]?\d+|\d+[+-]?|[+-])?$")
_INT_LITERAL_RE = re.compile(r"^[+-]?\d+$")
_MUTABLE_LATEST_IMAGE_RE = re.compile(
    r"(?<![A-Za-z0-9._/@:-])"
    r"(?:[A-Za-z0-9.-]+(?::\d+)?/)?"
    r"[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*:latest(?![A-Za-z0-9._-])"
)
_PIPE_TO_SHELL_RE = re.compile(
    r"\b(?:curl|wget)\b[^;&\n]*\|\s*(?:sudo\s+)?"
    r"(?:(?:/usr)?/bin/)?(?:env\s+)?(?:ba|da|z|a|k)?sh\b"
)
_GH_RELEASE_DOWNLOAD_RE = re.compile(r"\bgh\s+release\s+download\b([^|;&\n]*)")
_GH_RELEASE_DOWNLOAD_VALUE_FLAGS = frozenset(
    {
        "-A",
        "--archive",
        "-D",
        "--dir",
        "-O",
        "--output",
        "-p",
        "--pattern",
        "-R",
        "--repo",
    }
)

CPD_SKIP_DIRS = {"tests", "target", "tools", "fortran_ref", "assets"}
PYTHON_TOKEN_RE = re.compile(
    r"#[^\n]*"
    r"|(?:[rRbBfFuU]{0,2}(?:\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'))"
    r"|[A-Za-z_][A-Za-z0-9_]*"
    r"|[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
    r"|[+\-*/%&|^~<>!=]=?|//=?|\*\*=?|<<=?|>>=?|:=|->|[()\[\]{},.:;@]"
)
RUST_TOKEN_RE = re.compile(
    r"//[^\n]*"
    r"|/\*[\s\S]*?\*/"
    r"|r#*\"[\s\S]*?\"#*"
    r"|b?\"(?:\\.|[^\"\\])*\""
    r"|'(?:\\.|[^'\\\s]|[^\s']+(?='))'"
    r"|[A-Za-z_][A-Za-z0-9_]*"
    r"|[0-9][0-9_]*(?:\.[0-9_]+)?(?:[eE][+-]?[0-9_]+)?(?:[iu](?:8|16|32|64|128|size)|f(?:32|64))?"
    r"|::|->|=>|\.\.=|\.\.|&&|\|\||<<=?|>>=?|[+\-*/%&|^!<>]=?|[()\[\]{},.;:?@#~$]"
)
ROLLING_BASE = 1_000_000_007
ROLLING_MASK = (1 << 64) - 1


def _iter_tracked_files(root: pathlib.Path, roots: tuple[str, ...]) -> list[pathlib.Path]:
    """Return tracked and non-ignored workspace files under roots via git ls-files."""
    if (root / ".git").exists():
        try:
            out = subprocess.check_output(
                ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *roots],
                cwd=root,
                stderr=subprocess.DEVNULL,
            )
            paths = [root / item.decode("utf-8", errors="ignore") for item in out.split(b"\x00") if item]
            return sorted(p for p in paths if p.is_file())
        except (OSError, subprocess.CalledProcessError):
            pass
    found: list[pathlib.Path] = []
    for sub in roots:
        base = root / sub
        if base.exists():
            found.extend(p for p in base.rglob("*") if p.is_file())
    return sorted(found)


def scan_privacy(root: pathlib.Path) -> list[str]:
    """Fail if tracked source, test, tool, workflow, or doc files leak local/private strings."""
    errors: list[str] = []
    paths = _iter_tracked_files(root, PRIVACY_ROOTS)
    paths.extend(sorted(p for p in root.glob("*.md") if p.is_file()))
    paths.extend(sorted(p for p in root.glob("*.toml") if p.is_file()))
    seen: set[pathlib.Path] = set()
    for path in paths:
        if path in seen or path.suffix.lower() in BINARY_SUFFIXES:
            continue
        seen.add(path)
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat in PRIVACY_PATTERNS:
                if pat in line:
                    if rel == "tools/with_ramdisk.sh" and pat == "/" + "Volumes/":
                        continue
                    errors.append(f"privacy leak [{pat}] at {rel}:{lineno}")
            for rx in PRIVACY_REGEXES:
                if rx.search(line):
                    errors.append(f"privacy leak [{rx.pattern}] at {rel}:{lineno}")
    return errors


def check_lazy_imports_source(source: str, label: str) -> list[str]:
    """Reject module-level imports of heavy optional libraries in runtime modules."""
    errors: list[str] = []
    tree = ast.parse(source, filename=label)
    for node in tree.body:
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules = [node.module]
        for mod in modules:
            if mod.split(".")[0] in FORBIDDEN_HEAVY_TOP_IMPORTS:
                errors.append(f"{label}:{node.lineno}: eager top-level import of {mod!r} (must be lazy)")
    return errors


def scan_lazy_imports(root: pathlib.Path) -> list[str]:
    """Enforce lazy optional/heavy imports across src/skybornspharm/*.py."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("src/skybornspharm",)):
        if path.suffix != ".py":
            continue
        rel = path.relative_to(root).as_posix()
        errors.extend(check_lazy_imports_source(path.read_text(encoding="utf-8"), rel))
    return errors


def check_internal_lib_helper_names_source(source: str, label: str) -> list[str]:
    """Flag private helpers carrying third-party library names outside allowlisted shims."""
    errors: list[str] = []
    tree = ast.parse(source, filename=label)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        name = node.name
        if not name.startswith("_") or (name.startswith("__") and name.endswith("__")):
            continue
        if name in APPROVED_INTERNAL_LIB_SHIMS:
            continue
        if INTERNAL_LIB_NAME_RE.search(name):
            errors.append(
                f"internal lib-named helper: {label}:{node.lineno}: def {name} "
                "(use neutral semantic/container naming instead of library names)"
            )
    return errors


def scan_internal_lib_helper_names(root: pathlib.Path) -> list[str]:
    """Enforce library-neutral internal helper naming across src/skybornspharm/."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("src/skybornspharm",)):
        if path.suffix != ".py":
            continue
        rel = path.relative_to(root).as_posix()
        errors.extend(check_internal_lib_helper_names_source(path.read_text(encoding="utf-8"), rel))
    return errors


def scan_dead_code_allows(root: pathlib.Path) -> list[str]:
    """Reject #[allow(dead_code)] anywhere in Rust source files."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("rust",)):
        if path.suffix != ".rs":
            continue
        rel = path.relative_to(root).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            code = line.split("//", 1)[0]
            if DEAD_CODE_RE.search(code):
                errors.append(f"#[allow(dead_code)] forbidden: {rel}:{lineno}: {line.strip()}")
    return errors


def check_test_filename(name: str) -> str | None:
    """Return an error message if a test filename uses banned dump/milestone naming."""
    if TEST_ISSUE_SUFFIX_RE.match(name):
        return f"issue-numbered test filename forbidden: {name}"
    if TEST_FILENAME_BAD_RE.search(name):
        return (
            f"milestone/issue/wave/batch/regression-dump test filename forbidden: {name} "
            "(name test files after the domain feature or contract)"
        )
    return None


def check_test_identifier(ident: str) -> str | None:
    """Return an error message if a test function/class/module name uses banned naming."""
    if TEST_IDENT_BAD_RE.search(ident):
        return (
            f"forbidden milestone/issue/wave/batch/regression token in test name {ident!r} "
            "(describe the domain behavior instead)"
        )
    return None


def scan_test_naming(root: pathlib.Path) -> list[str]:
    """Enforce domain-based naming on all Python and Rust test files and test items."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("tests", "rust")):
        rel_parts = path.relative_to(root).parts
        rel = path.relative_to(root).as_posix()
        is_py_test = rel_parts[0] == "tests" and path.suffix == ".py"
        is_rs_integ = rel_parts[0] == "rust" and "tests" in rel_parts and path.suffix == ".rs"
        is_rs_file = rel_parts[0] == "rust" and path.suffix == ".rs"

        if is_py_test or is_rs_integ:
            msg = check_test_filename(path.name)
            if msg:
                errors.append(f"{rel}: {msg}")

        if is_py_test:
            for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                m = PY_TEST_DEF_RE.match(line) or PY_TEST_CLASS_RE.match(line)
                if m:
                    err = check_test_identifier(m.group(1))
                    if err:
                        errors.append(f"{rel}:{lineno}: {err}")
        elif is_rs_file:
            saw_test_attr = False
            for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                stripped = line.strip()
                if RS_TEST_ATTR_RE.match(line):
                    saw_test_attr = True
                    continue
                if stripped.startswith("#[") or not stripped or stripped.startswith("//"):
                    continue
                m_fn = RS_FN_RE.match(line)
                if m_fn:
                    fn_name = m_fn.group(1)
                    if is_rs_integ or saw_test_attr or fn_name.startswith("test_"):
                        err = check_test_identifier(fn_name)
                        if err:
                            errors.append(f"{rel}:{lineno}: {err}")
                    saw_test_attr = False
                    continue
                m_mod = RS_MOD_RE.match(line)
                if m_mod:
                    mod_name = m_mod.group(1)
                    if is_rs_integ or mod_name.startswith("test_"):
                        err = check_test_identifier(mod_name)
                        if err:
                            errors.append(f"{rel}:{lineno}: {err}")
                    saw_test_attr = False
                    continue
                saw_test_attr = False
    return errors


def check_dependabot_config_text(
    text: str,
    rel_path: str = DEPENDABOT_CONFIG_REL_PATH,
) -> list[str]:
    """Verify .github/dependabot.yml declares version: 2 and all required ecosystems."""
    errors: list[str] = []
    has_version_2 = False
    found_ecosystems: set[str] = set()
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line:
            continue
        if DEPENDABOT_VERSION_RE.match(line):
            has_version_2 = True
            continue
        match = DEPENDABOT_ECOSYSTEM_RE.match(line)
        if match:
            found_ecosystems.add(match.group(1))
    if not has_version_2:
        errors.append(f"{rel_path}: must declare 'version: 2'")
    missing = [eco for eco in REQUIRED_DEPENDABOT_ECOSYSTEMS if eco not in found_ecosystems]
    if missing:
        errors.append(f"{rel_path}: missing required package-ecosystem entries: {', '.join(missing)}")
    return errors


def scan_dependabot_config(root: pathlib.Path) -> list[str]:
    """Ensure .github/dependabot.yml exists and covers required ecosystems."""
    config_path = root / DEPENDABOT_CONFIG_REL_PATH
    if not config_path.is_file():
        return [f"missing {DEPENDABOT_CONFIG_REL_PATH}"]
    text = config_path.read_text(encoding="utf-8", errors="ignore")
    return check_dependabot_config_text(text, rel_path=DEPENDABOT_CONFIG_REL_PATH)


def check_diff_added_line(path_str: str, lineno: str, line: str) -> str | None:
    """Validate one newly added PR-diff line against privacy and safety rules."""
    if path_str != "tools/with_ramdisk.sh":
        for prefix in LOCAL_PATH_PREFIXES:
            if prefix in line:
                return f"local path leak in PR diff: {path_str}:{lineno}: {line.strip()}"
    for pat in PRIVACY_PATTERNS:
        if pat in line and not (path_str == "tools/with_ramdisk.sh" and pat == "/" + "Volumes/"):
            return f"privacy leak [{pat}] in PR diff: {path_str}:{lineno}"
    for rx in PRIVACY_REGEXES:
        if rx.search(line):
            return f"privacy leak [{rx.pattern}] in PR diff: {path_str}:{lineno}"
    if path_str.startswith("rust/") and path_str.endswith(".rs"):
        code = line.split("//", 1)[0]
        if DEAD_CODE_RE.search(code):
            return f"new #[allow(dead_code)] in PR diff: {path_str}:{lineno}: {line.strip()}"
        if ALLOW_SAFETY_CLIPPY_RE.search(code):
            return (
                "new bare #[allow(clippy::...)] safety suppression in PR diff (fix the site or use "
                f'#[expect(clippy::..., reason = "...")]): {path_str}:{lineno}: {line.strip()}'
            )
    return None


def scan_pr_diff(root: pathlib.Path, base_ref: str) -> list[str]:
    """Scan added lines in git diff <base_ref>...HEAD for regressions."""
    diff = subprocess.check_output(
        ["git", "diff", "--unified=0", "--no-color", f"{base_ref}...HEAD"],
        cwd=root,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    errors: list[str] = []
    current: str | None = None
    line_num = 0
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    for raw in diff.splitlines():
        if raw.startswith("+++ b/"):
            current = raw[6:]
            continue
        if raw.startswith("+++ "):
            current = None
            continue
        m = hunk_re.match(raw)
        if m:
            line_num = int(m.group(1))
            continue
        if raw.startswith("+") and current is not None:
            err = check_diff_added_line(current, str(line_num), raw[1:])
            if err:
                errors.append(err)
            line_num += 1
    return errors


def check_oversized_file_growth(
    rel_path: str,
    base_lines: int,
    current_lines: int,
    threshold: int = OVERSIZED_FILE_LINE_THRESHOLD,
) -> str | None:
    """Return a non-blocking advisory when a PR grows a file past the LOC threshold."""
    if current_lines > threshold and current_lines > base_lines:
        return (
            f"oversized file grew beyond {threshold} lines: "
            f"{rel_path} ({base_lines} -> {current_lines} lines)"
        )
    return None


def collect_oversized_file_advisories(
    root: pathlib.Path,
    base_ref: str,
    threshold: int = OVERSIZED_FILE_LINE_THRESHOLD,
) -> list[str]:
    """Check modified Python/Rust implementation files in PR diff for >threshold growth."""
    diff = subprocess.run(
        ["git", "diff", "--name-only", f"{base_ref}...HEAD"],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    if diff.returncode != 0:
        return []
    advisories: list[str] = []
    for raw in diff.stdout.splitlines():
        rel = raw.strip()
        if not rel:
            continue
        if not (
            (rel.startswith("src/") and rel.endswith(".py"))
            or (rel.startswith("rust/") and rel.endswith(".rs"))
        ):
            continue
        cur_path = root / rel
        if not cur_path.is_file():
            continue
        current_lines = len(cur_path.read_text(encoding="utf-8", errors="ignore").splitlines())
        base_proc = subprocess.run(
            ["git", "show", f"{base_ref}:{rel}"],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        )
        base_lines = len(base_proc.stdout.splitlines()) if base_proc.returncode == 0 else 0
        adv = check_oversized_file_growth(rel, base_lines, current_lines, threshold=threshold)
        if adv is not None:
            advisories.append(adv)
    return advisories


@dataclass(frozen=True)
class TokenizedFile:
    """Token stream and rolling-window digests for one source file."""

    rel_path: str
    lang: str
    line_count: int
    tokens: tuple[str, ...]
    lines: tuple[int, ...]
    window_hashes: tuple[int, ...]


@dataclass(frozen=True)
class CloneMatch:
    """One verified duplicated block pair exceeding line and token thresholds."""

    lang: str
    file_a: str
    start_a: int
    end_a: int
    file_b: str
    start_b: int
    end_b: int
    tok_start_b: int
    token_count: int


@dataclass(frozen=True)
class LangCpdSummary:
    """Per-language copy-paste duplication summary metrics."""

    label: str
    files: int
    lines: int
    tokens: int
    clones: int
    dup_lines: int
    dup_tokens: int

    @property
    def lines_pct(self) -> float:
        return 100.0 * self.dup_lines / max(self.lines, 1)

    @property
    def tokens_pct(self) -> float:
        return 100.0 * self.dup_tokens / max(self.tokens, 1)


def _collect_cpd_targets(root: pathlib.Path) -> list[tuple[pathlib.Path, str, str]]:
    """Collect tracked non-test Rust and Python implementation files for CPD."""
    targets: list[tuple[pathlib.Path, str, str]] = []
    for path in _iter_tracked_files(root, ("src", "rust")):
        rel = path.relative_to(root)
        if set(rel.parts) & CPD_SKIP_DIRS:
            continue
        if rel.parts[0] == "src" and path.suffix == ".py":
            targets.append((path, rel.as_posix(), "python"))
        elif rel.parts[0] == "rust" and path.suffix == ".rs" and path.name != "tests.rs":
            targets.append((path, rel.as_posix(), "rust"))
    return targets


def _tokenize_and_hash_worker(task: tuple[str, str, str, int]) -> TokenizedFile:
    """Worker entrypoint: lex one source file and compute rolling W-token hashes."""
    abs_path, rel_path, lang, min_tokens = task
    text = pathlib.Path(abs_path).read_text(encoding="utf-8", errors="ignore")
    line_count = len(text.splitlines())
    pattern = PYTHON_TOKEN_RE if lang == "python" else RUST_TOKEN_RE

    newlines = [idx for idx, ch in enumerate(text) if ch == "\n"]
    toks: list[str] = []
    tok_lines: list[int] = []
    digests: list[int] = []
    for match in pattern.finditer(text):
        lexeme = match.group(0)
        toks.append(lexeme)
        tok_lines.append(bisect_right(newlines, match.start()) + 1)
        raw = lexeme.encode("utf-8")
        digests.append(((zlib.crc32(raw) & 0xFFFFFFFF) << 32) | (zlib.adler32(raw) & 0xFFFFFFFF))

    window_hashes: list[int] = []
    if len(digests) >= min_tokens:
        pow_base = pow(ROLLING_BASE, min_tokens - 1, 1 << 64)
        rolling = 0
        for d in digests[:min_tokens]:
            rolling = (rolling * ROLLING_BASE + d) & ROLLING_MASK
        window_hashes.append(rolling)
        for idx in range(min_tokens, len(digests)):
            rolling = (
                (rolling - digests[idx - min_tokens] * pow_base) * ROLLING_BASE + digests[idx]
            ) & ROLLING_MASK
            window_hashes.append(rolling)

    return TokenizedFile(
        rel_path=rel_path,
        lang=lang,
        line_count=line_count,
        tokens=tuple(toks),
        lines=tuple(tok_lines),
        window_hashes=tuple(window_hashes),
    )


def _tokenize_parallel(
    tasks: list[tuple[str, str, str, int]],
    workers: int,
    t0: float,
) -> list[TokenizedFile]:
    """Run file tokenization across worker processes with sequential fallback."""
    if workers <= 1 or len(tasks) < 4:
        return [_tokenize_and_hash_worker(t) for t in tasks]
    try:
        results: list[TokenizedFile | None] = [None] * len(tasks)
        step = max(1, len(tasks) // 4)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            future_to_idx = {
                pool.submit(_tokenize_and_hash_worker, task): idx for idx, task in enumerate(tasks)
            }
            done_count = 0
            for fut in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[fut]
                results[idx] = fut.result()
                done_count += 1
                if done_count % step == 0 or done_count == len(tasks):
                    print(
                        f"[cpd]   tokenized {done_count}/{len(tasks)} files ({time.perf_counter() - t0:.2f}s)",
                        flush=True,
                    )
        return [item for item in results if item is not None]
    except (OSError, PermissionError):
        return [_tokenize_and_hash_worker(t) for t in tasks]


def _find_language_clones(
    files: list[TokenizedFile],
    min_lines: int,
    min_tokens: int,
) -> list[CloneMatch]:
    """Find maximal verified clones among files of the same language."""
    index: dict[int, list[tuple[int, int]]] = {}
    for file_idx, tf in enumerate(files):
        for pos, hval in enumerate(tf.window_hashes):
            index.setdefault(hval, []).append((file_idx, pos))

    seen_spans: set[tuple[int, int, int, int, int]] = set()
    matches: list[CloneMatch] = []
    for postings in index.values():
        if len(postings) < 2 or len(postings) > 64:
            continue
        for i, (fa_idx, pa) in enumerate(postings):
            for fb_idx, pb in postings[i + 1 :]:
                if fa_idx == fb_idx and abs(pb - pa) < min_tokens:
                    continue
                if fa_idx > fb_idx or (fa_idx == fb_idx and pa > pb):
                    fa_i, pa_i, fb_i, pb_i = fb_idx, pb, fa_idx, pa
                else:
                    fa_i, pa_i, fb_i, pb_i = fa_idx, pa, fb_idx, pb
                t_a = files[fa_i]
                t_b = files[fb_i]
                if pa_i > 0 and pb_i > 0 and t_a.tokens[pa_i - 1] == t_b.tokens[pb_i - 1]:
                    continue
                if t_a.tokens[pa_i : pa_i + min_tokens] != t_b.tokens[pb_i : pb_i + min_tokens]:
                    continue
                length = min_tokens
                max_len = min(len(t_a.tokens) - pa_i, len(t_b.tokens) - pb_i)
                if fa_i == fb_i:
                    max_len = min(max_len, pb_i - pa_i)
                while length < max_len and t_a.tokens[pa_i + length] == t_b.tokens[pb_i + length]:
                    length += 1
                span_key = (fa_i, pa_i, fb_i, pb_i, length)
                if span_key in seen_spans:
                    continue
                sa, ea = t_a.lines[pa_i], t_a.lines[pa_i + length - 1]
                sb, eb = t_b.lines[pb_i], t_b.lines[pb_i + length - 1]
                if (ea - sa + 1) < min_lines or (eb - sb + 1) < min_lines:
                    continue
                seen_spans.add(span_key)
                matches.append(
                    CloneMatch(
                        lang=t_a.lang,
                        file_a=t_a.rel_path,
                        start_a=sa,
                        end_a=ea,
                        file_b=t_b.rel_path,
                        start_b=sb,
                        end_b=eb,
                        tok_start_b=pb_i,
                        token_count=length,
                    )
                )
    return matches


def _count_duplication_coverage(
    matches: list[CloneMatch],
) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    """Count duplicated lines and tokens by marking each N-1 duplicate span."""
    covered_lines: dict[str, set[int]] = {}
    covered_tokens: dict[str, set[int]] = {}
    for m in matches:
        covered_lines.setdefault(m.file_b, set()).update(range(m.start_b, m.end_b + 1))
        covered_tokens.setdefault(m.file_b, set()).update(range(m.tok_start_b, m.tok_start_b + m.token_count))
    return covered_lines, covered_tokens


def _format_cpd_console_table(
    rows: list[LangCpdSummary],
    total: LangCpdSummary,
) -> list[str]:
    """Render a 7-column Unicode summary table."""
    headers = (
        "Format",
        "Files analyzed",
        "Total lines",
        "Total tokens",
        "Clones found",
        "Duplicated lines",
        "Duplicated tokens",
    )
    table_rows = [
        (
            r.label,
            str(r.files),
            str(r.lines),
            str(r.tokens),
            str(r.clones),
            f"{r.dup_lines} ({r.lines_pct:.2f}%)",
            f"{r.dup_tokens} ({r.tokens_pct:.2f}%)",
        )
        for r in (*rows, total)
    ]
    widths = [max(len(headers[c]), *(len(row[c]) for row in table_rows)) for c in range(7)]

    def _rule(left: str, mid: str, right: str) -> str:
        return left + mid.join("─" * (w + 2) for w in widths) + right

    def _fmt(row: tuple[str, ...]) -> str:
        return "│" + "│".join(f" {row[c].ljust(widths[c])} " for c in range(7)) + "│"

    sep = _rule("├", "┼", "┤")
    out = [_rule("┌", "┬", "┐"), _fmt(headers)]
    for r in table_rows:
        out.append(sep)
        out.append(_fmt(r))
    out.append(_rule("└", "┴", "┘"))
    return out


def _write_cpd_markdown_summary(
    summary_path: str,
    rows: list[LangCpdSummary],
    total: LangCpdSummary,
    top_matches: list[CloneMatch],
    *,
    total_clones: int,
    threshold: float,
    elapsed: float,
) -> None:
    """Append a Markdown summary table and structured duplicate report to GITHUB_STEP_SUMMARY."""
    status = "PASS" if total.lines_pct <= threshold else "FAIL"
    lines = [
        f"### Copy-Paste Duplication Guard ({status}: {total.lines_pct:.2f}% <= {threshold:.2f}% in {elapsed:.3f}s)",
        "",
        "| Format | Files analyzed | Total lines | Total tokens | Clones found | Duplicated lines | Duplicated tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in (*rows, total):
        name = f"**{r.label}**" if r is total else r.label
        lines.append(
            f"| {name} | {r.files} | {r.lines} | {r.tokens} | {r.clones} "
            f"| {r.dup_lines} ({r.lines_pct:.2f}%) | {r.dup_tokens} ({r.tokens_pct:.2f}%) |"
        )
    if top_matches:
        lines.extend(
            [
                "",
                f"<details><summary>Duplicate clone report (top {len(top_matches)} of {total_clones})</summary>",
                "",
                "| # | Format | Lines | Tokens | Location A | Location B |",
                "| ---: | --- | ---: | ---: | --- | --- |",
            ]
        )
        for idx, m in enumerate(top_matches, 1):
            span_lines = max(m.end_a - m.start_a + 1, m.end_b - m.start_b + 1)
            lines.append(
                f"| {idx} | {m.lang} | {span_lines} | {m.token_count} "
                f"| `{m.file_a}:{m.start_a}-{m.end_a}` | `{m.file_b}:{m.start_b}-{m.end_b}` |"
            )
        lines.extend(["", "</details>", ""])
    with pathlib.Path(summary_path).open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def run_cpd(
    root: pathlib.Path,
    *,
    min_lines: int = 30,
    min_tokens: int = 120,
    threshold: float = 2.0,
    workers: int | None = None,
    summary_path: str | None = None,
) -> tuple[bool, list[str]]:
    """Run multiprocess rolling-hash copy-paste detection across src/ and rust/."""
    t0 = time.perf_counter()
    targets = _collect_cpd_targets(root)
    py_count = sum(1 for _, _, lang in targets if lang == "python")
    rs_count = sum(1 for _, _, lang in targets if lang == "rust")
    n_workers = workers if workers and workers > 0 else min(os.cpu_count() or 2, 8)
    print(
        f"[cpd] Stage 1/3: tokenizing {len(targets)} files "
        f"({py_count} python, {rs_count} rust) with {n_workers} worker(s)...",
        flush=True,
    )

    tasks = [(str(path), rel, lang, min_tokens) for path, rel, lang in targets]
    tokenized = _tokenize_parallel(tasks, n_workers, t0)

    print(
        f"[cpd] Stage 2/3: matching {min_tokens}-token windows (min {min_lines} lines)...",
        flush=True,
    )
    by_lang: dict[str, list[TokenizedFile]] = {"python": [], "rust": []}
    for tf in tokenized:
        by_lang.setdefault(tf.lang, []).append(tf)

    all_matches: list[CloneMatch] = []
    rows: list[LangCpdSummary] = []
    for lang in ("python", "rust"):
        group = by_lang.get(lang, [])
        matches = _find_language_clones(group, min_lines=min_lines, min_tokens=min_tokens)
        cov_lines, cov_tokens = _count_duplication_coverage(matches)
        rows.append(
            LangCpdSummary(
                label=lang,
                files=len(group),
                lines=sum(tf.line_count for tf in group),
                tokens=sum(len(tf.tokens) for tf in group),
                clones=len(matches),
                dup_lines=sum(len(s) for s in cov_lines.values()),
                dup_tokens=sum(len(s) for s in cov_tokens.values()),
            )
        )
        all_matches.extend(matches)

    total = LangCpdSummary(
        label="Total:",
        files=sum(r.files for r in rows),
        lines=sum(r.lines for r in rows),
        tokens=sum(r.tokens for r in rows),
        clones=sum(r.clones for r in rows),
        dup_lines=sum(r.dup_lines for r in rows),
        dup_tokens=sum(r.dup_tokens for r in rows),
    )
    elapsed = time.perf_counter() - t0
    sorted_matches = sorted(all_matches, key=lambda m: (-m.token_count, m.file_a, m.start_a))
    console_clones = sorted_matches[:20]
    summary_clones = sorted_matches[:25]

    print(
        f"[cpd] Stage 3/3: clone report (showing top {len(console_clones)} of {total.clones}):",
        flush=True,
    )
    for m in console_clones:
        span_lines = max(m.end_a - m.start_a + 1, m.end_b - m.start_b + 1)
        print(f"Clone found ({m.lang}):", flush=True)
        print(
            f" - {m.file_a} [{m.start_a} - {m.end_a}] ({span_lines} lines, {m.token_count} tokens)",
            flush=True,
        )
        print(f"   {m.file_b} [{m.start_b} - {m.end_b}]", flush=True)
    if total.clones > len(console_clones):
        print(
            f"... ({total.clones - len(console_clones)} additional smaller clones omitted)",
            flush=True,
        )

    for table_line in _format_cpd_console_table(rows, total):
        print(table_line, flush=True)
    print(f"Found {total.clones} clones.", flush=True)
    print(
        f"Detection time:: {elapsed:.3f}s (threshold <= {threshold:.2f}%)",
        flush=True,
    )

    if summary_path:
        _write_cpd_markdown_summary(
            summary_path,
            rows,
            total,
            summary_clones,
            total_clones=total.clones,
            threshold=threshold,
            elapsed=elapsed,
        )

    if total.lines_pct > threshold:
        return False, [
            f"CPD duplication {total.lines_pct:.2f}% exceeds threshold {threshold:.2f}% "
            f"({total.dup_lines}/{total.lines} lines across {total.clones} clones)"
        ]
    return True, []


def _strip_yaml_inline_comment(value: str) -> str:
    """Strip trailing unquoted YAML `# ...` comment and surrounding whitespace."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(value):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or value[idx - 1].isspace():
                return value[:idx].strip()
    return value.strip()


def check_workflow_job_timeouts_source(source: str, label: str) -> list[str]:
    """Require every runnable GitHub Actions job to set timeout-minutes in 1..60."""
    errors: list[str] = []
    in_jobs = False
    job_indent: int | None = None
    prop_indent: int | None = None
    block_indent: int | None = None

    cur_job_id: str | None = None
    cur_job_line = 0
    cur_has_uses = False
    cur_has_runs_on = False
    cur_timeout: tuple[int, str] | None = None

    def _flush_job() -> None:
        if cur_job_id is None:
            return
        if cur_has_uses and not cur_has_runs_on:
            return
        if cur_timeout is None:
            errors.append(
                f"{label}:{cur_job_line}: workflow job '{cur_job_id}' must declare "
                f"'timeout-minutes' (1..{MAX_WORKFLOW_JOB_TIMEOUT_MINUTES})"
            )
            return
        timeout_line, raw_val = cur_timeout
        if not _INT_LITERAL_RE.fullmatch(raw_val):
            errors.append(
                f"{label}:{timeout_line}: workflow job '{cur_job_id}' has invalid "
                f"timeout-minutes={raw_val!r} "
                f"(expected integer 1..{MAX_WORKFLOW_JOB_TIMEOUT_MINUTES})"
            )
            return
        minutes = int(raw_val)
        if minutes <= 0 or minutes > MAX_WORKFLOW_JOB_TIMEOUT_MINUTES:
            errors.append(
                f"{label}:{timeout_line}: workflow job '{cur_job_id}' has invalid "
                f"timeout-minutes={minutes} "
                f"(expected integer 1..{MAX_WORKFLOW_JOB_TIMEOUT_MINUTES})"
            )

    for lineno, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if block_indent is not None:
            if indent > block_indent:
                continue
            block_indent = None

        if indent == 0:
            if stripped in ("---", "..."):
                continue
            match = _YAML_KEY_RE.match(stripped)
            key = (match.group(1) or match.group(2) or match.group(3)) if match else None
            if in_jobs:
                _flush_job()
                cur_job_id = None
                in_jobs = False
                job_indent = None
                prop_indent = None
            if key == "jobs":
                in_jobs = True
            continue

        if not in_jobs:
            continue

        if job_indent is None:
            job_indent = indent

        if indent == job_indent:
            _flush_job()
            match = _YAML_KEY_RE.match(stripped)
            if match:
                cur_job_id = match.group(1) or match.group(2) or match.group(3)
                cur_job_line = lineno
                cur_has_uses = False
                cur_has_runs_on = False
                cur_timeout = None
                prop_indent = None
            else:
                cur_job_id = None
                prop_indent = None
            continue

        if cur_job_id is None or indent < job_indent:
            continue

        if prop_indent is None:
            prop_indent = indent

        if indent == prop_indent:
            match = _YAML_KEY_RE.match(stripped)
            if not match:
                continue
            key = match.group(1) or match.group(2) or match.group(3)
            raw_val = _strip_yaml_inline_comment(match.group(4) or "")
            if _YAML_BLOCK_SCALAR_RE.fullmatch(raw_val):
                block_indent = prop_indent
            if key == "uses":
                cur_has_uses = True
            elif key == "runs-on":
                cur_has_runs_on = True
            elif key == "timeout-minutes":
                cur_timeout = (lineno, raw_val)

    if in_jobs:
        _flush_job()
    return errors


def scan_workflow_job_timeouts(root: pathlib.Path) -> list[str]:
    """Fail if any runnable workflow job omits or misconfigures timeout-minutes."""
    workflows_dir = root / ".github" / "workflows"
    if not workflows_dir.is_dir():
        return []
    errors: list[str] = []
    for path in _iter_tracked_files(root, (".github/workflows",)):
        if path.parent != workflows_dir or path.suffix.lower() not in {".yml", ".yaml"}:
            continue
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        errors.extend(check_workflow_job_timeouts_source(text, rel))
    return errors


def _unquote_yaml_scalar(value: str) -> str:
    """Strip matching surrounding single or double quotes from a YAML scalar."""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def check_workflow_action_pins_source(source: str, label: str) -> list[str]:
    """Require non-local GitHub Actions uses: refs to pin a 40-hex commit SHA."""
    errors: list[str] = []
    block_indent: int | None = None

    for lineno, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if block_indent is not None:
            if indent > block_indent:
                continue
            block_indent = None

        item = stripped[2:].lstrip(" ") if stripped.startswith("- ") else stripped
        match = _YAML_KEY_RE.match(item)
        if not match:
            continue
        key = match.group(1) or match.group(2) or match.group(3)
        raw_val = _strip_yaml_inline_comment(match.group(4) or "")
        if _YAML_BLOCK_SCALAR_RE.fullmatch(raw_val):
            block_indent = indent
            continue
        if key != "uses":
            continue

        ref = _unquote_yaml_scalar(raw_val)
        if not ref or ref.startswith("./"):
            continue
        if ref.startswith("docker://"):
            if not WORKFLOW_DOCKER_DIGEST_RE.fullmatch(ref):
                errors.append(
                    f"{label}:{lineno}: unpinned container action reference {ref!r} "
                    "(pin to docker://<image>@sha256:<64-hex-digest>)"
                )
            continue
        if "@" not in ref or not WORKFLOW_COMMIT_SHA_RE.fullmatch(ref.rsplit("@", 1)[1]):
            errors.append(
                f"{label}:{lineno}: unpinned GitHub Actions reference {ref!r} "
                "(pin to <owner>/<repo>@<40-hex-sha> # <version>)"
            )

    return errors


def scan_workflow_action_pins(root: pathlib.Path) -> list[str]:
    """Fail if any workflow uses: reference is not pinned to a 40-hex commit SHA."""
    workflows_dir = root / ".github" / "workflows"
    if not workflows_dir.is_dir():
        return []
    errors: list[str] = []
    for path in _iter_tracked_files(root, (".github/workflows",)):
        if path.parent != workflows_dir or path.suffix.lower() not in {".yml", ".yaml"}:
            continue
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        errors.extend(check_workflow_action_pins_source(text, rel))
    return errors


def _iter_logical_workflow_lines(source: str) -> list[tuple[int, str]]:
    """Join backslash-continued lines while preserving each command's starting line number."""
    logical: list[tuple[int, str]] = []
    start_lineno: int | None = None
    parts: list[str] = []
    for lineno, raw_line in enumerate(source.splitlines(), 1):
        stripped = raw_line.strip()
        if not parts and (not stripped or stripped.startswith("#")):
            continue
        cleaned = _strip_yaml_inline_comment(raw_line)
        if not cleaned and not parts:
            continue
        if start_lineno is None:
            start_lineno = lineno
        if cleaned.endswith("\\"):
            parts.append(cleaned[:-1].rstrip())
            continue
        parts.append(cleaned)
        logical.append((start_lineno, " ".join(part for part in parts if part)))
        start_lineno = None
        parts = []
    if parts and start_lineno is not None:
        logical.append((start_lineno, " ".join(part for part in parts if part)))
    return logical


def _gh_release_download_has_pinned_tag(args_str: str) -> bool:
    """Return True if a `gh release download` invocation specifies a non-latest release tag."""
    try:
        tokens = shlex.split(args_str)
    except ValueError:
        tokens = args_str.split()
    positional: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--":
            positional.extend(tokens[idx + 1 :])
            break
        if tok in _GH_RELEASE_DOWNLOAD_VALUE_FLAGS:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        positional.append(tok)
        idx += 1
    return bool(positional) and all(tag.lower() != "latest" for tag in positional)


def check_workflow_supply_chain_source(source: str, label: str) -> list[str]:
    """Reject mutable :latest container images, curl/wget | sh, and unpinned gh release downloads."""
    errors: list[str] = []
    for lineno, line in _iter_logical_workflow_lines(source):
        for img_match in _MUTABLE_LATEST_IMAGE_RE.finditer(line):
            errors.append(
                f"{label}:{lineno}: mutable ':latest' container image reference "
                f"is forbidden ({img_match.group(0)}); pin by '@sha256:...' digest"
            )
        if _PIPE_TO_SHELL_RE.search(line):
            errors.append(
                f"{label}:{lineno}: piping curl/wget directly into a shell "
                "is forbidden; download a pinned artifact and verify SHA-256 first"
            )
        for gh_match in _GH_RELEASE_DOWNLOAD_RE.finditer(line):
            if not _gh_release_download_has_pinned_tag(gh_match.group(1)):
                errors.append(
                    f"{label}:{lineno}: unpinned 'gh release download' is forbidden; "
                    "specify an explicit release tag and verify checksums"
                )
    return errors


def scan_workflow_supply_chain(root: pathlib.Path) -> list[str]:
    """Fail if any GitHub Actions workflow uses mutable :latest images or unverified downloads."""
    workflows_dir = root / ".github" / "workflows"
    if not workflows_dir.is_dir():
        return []
    errors: list[str] = []
    for path in _iter_tracked_files(root, (".github/workflows",)):
        if path.parent != workflows_dir or path.suffix.lower() not in {".yml", ".yaml"}:
            continue
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        errors.extend(check_workflow_supply_chain_source(text, rel))
    return errors


BARE_RAYON_ALLOWLIST = frozenset({"rust/spharm-math/src/parallel.rs"})
BARE_RAYON_RE = re.compile(
    r"(?:\brayon(?:_core)?::|\.(?:into_par_iter|par_iter(?:_mut)?|par_chunks(?:_exact)?(?:_mut)?|par_slices(?:_mut)?|par_lines|par_bridge)\s*\()"
)
CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")


def _strip_rust_line_comments_and_strings(line: str, in_block_comment: bool) -> tuple[str, bool]:
    """Mask out Rust comments and simple string literals while preserving brace structure."""
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if in_block_comment:
            end = line.find("*/", i)
            if end == -1:
                return "".join(out), True
            i = end + 2
            in_block_comment = False
            continue
        ch = line[i]
        nxt = line[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            break
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == '"':
            i += 1
            while i < n:
                if line[i] == "\\":
                    i += 2
                    continue
                if line[i] == '"':
                    i += 1
                    break
                i += 1
            out.append('""')
            continue
        out.append(ch)
        i += 1
    return "".join(out), in_block_comment


def scan_bare_rayon_usage(root: pathlib.Path) -> list[str]:
    """Fail if non-test Rust code outside the centralized dispatcher uses bare Rayon APIs."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("rust",)):
        if path.suffix != ".rs":
            continue
        rel = path.relative_to(root).as_posix()
        if rel in BARE_RAYON_ALLOWLIST:
            continue
        in_block_comment = False
        pending_cfg_test = False
        test_brace_depth: int | None = None
        brace_depth = 0
        for lineno, raw in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            code, in_block_comment = _strip_rust_line_comments_and_strings(raw, in_block_comment)
            if test_brace_depth is None and CFG_TEST_RE.search(code):
                pending_cfg_test = True
            if pending_cfg_test and "{" in code:
                test_brace_depth = brace_depth
                pending_cfg_test = False
            in_test = test_brace_depth is not None or pending_cfg_test
            if not in_test and BARE_RAYON_RE.search(code):
                errors.append(
                    f"bare Rayon usage outside {sorted(BARE_RAYON_ALLOWLIST)[0]}: "
                    f"{rel}:{lineno}: {raw.strip()}"
                )
            brace_depth += code.count("{") - code.count("}")
            if test_brace_depth is not None and brace_depth <= test_brace_depth:
                test_brace_depth = None
    return errors


def run_all(root: pathlib.Path, base_ref: str | None = None) -> list[str]:
    """Run all non-CPD guardrail checks and return diagnostic messages."""
    errors: list[str] = []
    errors.extend(scan_privacy(root))
    errors.extend(scan_lazy_imports(root))
    errors.extend(scan_internal_lib_helper_names(root))
    errors.extend(scan_dead_code_allows(root))
    errors.extend(scan_bare_rayon_usage(root))
    errors.extend(scan_test_naming(root))
    errors.extend(scan_dependabot_config(root))
    errors.extend(scan_workflow_job_timeouts(root))
    errors.extend(scan_workflow_action_pins(root))
    errors.extend(scan_workflow_supply_chain(root))
    if base_ref:
        errors.extend(scan_pr_diff(root, base_ref))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-ref",
        default=None,
        help="Optional git base ref (e.g. origin/main) for PR-diff added-line checks.",
    )
    parser.add_argument(
        "--strict-oversized",
        action="store_true",
        help="Promote oversized-file PR growth advisories (>3000 LOC) to errors.",
    )
    parser.add_argument(
        "--cpd",
        action="store_true",
        help="Run built-in pure-Python rolling-hash copy-paste detection on src/ and rust/.",
    )
    parser.add_argument("--cpd-threshold", type=float, default=2.0, help="Max allowed duplication %%.")
    parser.add_argument("--cpd-min-lines", type=int, default=30, help="Minimum lines per clone.")
    parser.add_argument("--cpd-min-tokens", type=int, default=120, help="Minimum tokens per clone.")
    parser.add_argument("--cpd-workers", type=int, default=0, help="Worker processes (0 = auto).")
    parser.add_argument("--cpd-summary", default=None, help="Optional Markdown summary output file.")
    args = parser.parse_args(argv)
    root = pathlib.Path(__file__).resolve().parent.parent

    errors = run_all(root, base_ref=args.base_ref)
    if args.base_ref:
        for advisory in collect_oversized_file_advisories(root, args.base_ref):
            if args.strict_oversized:
                errors.append(advisory)
            else:
                print(f"ADVISORY: {advisory}")
    if args.cpd:
        _, cpd_errors = run_cpd(
            root,
            min_lines=args.cpd_min_lines,
            min_tokens=args.cpd_min_tokens,
            threshold=args.cpd_threshold,
            workers=args.cpd_workers or None,
            summary_path=args.cpd_summary,
        )
        errors.extend(cpd_errors)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    suffix = f" (diff base={args.base_ref})" if args.base_ref else ""
    print(f"CI_GUARDRAILS_OK{suffix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
