#!/usr/bin/env python3
"""Zero-rebuild ELF section, symbol-prefix, and wheel-size guardrail for skyborn-spharm."""

from __future__ import annotations

import argparse
import base64
import hashlib
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter

sys.dont_write_bytecode = True

TRACKED_SECTIONS = (".text", ".rodata", ".eh_frame", ".gcc_except_table", ".data.rel.ro")
SIZE_LINE_RE = re.compile(r"^(\S+)\s+(\d+)\s+\d+$")


def parse_size_sections(output: str) -> dict[str, int]:
    """Parse `size -A` output into `{section_name: bytes}`."""
    sections: dict[str, int] = {}
    for raw in output.splitlines():
        match = SIZE_LINE_RE.match(raw.strip())
        if match:
            sections[match.group(1)] = int(match.group(2))
    return sections


def parse_nm_symbols(output: str) -> tuple[int, int, int, int, list[tuple[str, int, int]]]:
    """Summarize `nm -S --defined-only --demangle --size-sort -t d` output.

    Returns `(total_syms, total_bytes, rayon_syms, rayon_bytes, top_prefixes)`.
    """
    totals: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    rayon_syms = 0
    rayon_bytes = 0
    for line in output.splitlines():
        parts = line.strip().split(None, 3)
        if len(parts) < 4:
            continue
        try:
            size = int(parts[1])
        except ValueError:
            continue
        sym = parts[3]
        if "rayon" in sym:
            rayon_syms += 1
            rayon_bytes += size
        head = sym.split("<", 1)[0]
        if "::" in head:
            prefix = "::".join(head.split("::")[:2])
        else:
            prefix = head[:48]
        totals[prefix] += size
        counts[prefix] += 1
    top = [(k, v, counts[k]) for k, v in totals.most_common(10)]
    return sum(counts.values()), sum(totals.values()), rayon_syms, rayon_bytes, top


def _run_tool_verbose(cmd: list[str]) -> tuple[str | None, str]:
    exe = shutil.which(cmd[0])
    if exe is None:
        return None, f"{cmd[0]} not found in PATH"
    proc = subprocess.run([exe, *cmd[1:]], check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        msg = detail[0] if detail else f"exit={proc.returncode}"
        return None, f"{cmd[0]} exit={proc.returncode}: {msg}"
    return proc.stdout, ""


def _run_tool(cmd: list[str]) -> str | None:
    out, _ = _run_tool_verbose(cmd)
    return out


def extract_so_bytes_from_wheel(whl: pathlib.Path, out_path: pathlib.Path) -> pathlib.Path | None:
    """Extract the first `_spharm_rs*.so` member from `whl` to `out_path`."""
    with zipfile.ZipFile(whl) as zf:
        for name in zf.namelist():
            if "_spharm_rs" in name and name.endswith(".so"):
                out_path.write_bytes(zf.read(name))
                return out_path
    return None


def strip_wheel_extension(whl: pathlib.Path) -> None:
    """Strip `_spharm_rs*.so` inside `whl` in-place and update `dist-info/RECORD`."""
    strip_bin = shutil.which("strip")
    if strip_bin is None:
        raise RuntimeError("`strip` binary not found in PATH")
    updated_hashes: dict[str, tuple[str, int]] = {}
    with tempfile.TemporaryDirectory(prefix="whl_strip_") as tmp_dir:
        tmp_root = pathlib.Path(tmp_dir)
        tmp_whl = tmp_root / whl.name
        with zipfile.ZipFile(whl, "r") as zin, zipfile.ZipFile(tmp_whl, "w") as zout:
            for info in zin.infolist():
                data = zin.read(info.filename)
                if "_spharm_rs" in info.filename and info.filename.endswith(".so"):
                    so_tmp = tmp_root / pathlib.Path(info.filename).name
                    so_tmp.write_bytes(data)
                    subprocess.run([strip_bin, "--strip-all", str(so_tmp)], check=True)
                    data = so_tmp.read_bytes()
                    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
                    updated_hashes[info.filename] = (f"sha256={digest}", len(data))
                    zout.writestr(info, data)
                elif info.filename.endswith(".dist-info/RECORD"):
                    lines = []
                    for line in data.decode("utf-8").splitlines():
                        parts = line.split(",", 2)
                        if len(parts) == 3 and parts[0] in updated_hashes:
                            h, sz = updated_hashes[parts[0]]
                            lines.append(f"{parts[0]},{h},{sz}")
                        else:
                            lines.append(line)
                    zout.writestr(info, ("\n".join(lines) + "\n").encode("utf-8"))
                else:
                    zout.writestr(info, data)
        shutil.move(str(tmp_whl), str(whl))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--so", type=pathlib.Path, default=None, help="Path to ELF .so binary.")
    parser.add_argument("--wheel", type=pathlib.Path, default=None, help="Path to built .whl file.")
    parser.add_argument("--max-wheel-mib", type=float, default=10.0, help="Maximum allowed wheel MiB.")
    parser.add_argument("--max-so-mib", type=float, default=8.0, help="Maximum allowed stripped .so MiB.")
    parser.add_argument(
        "--max-rayon-syms",
        type=int,
        default=250,
        help="Maximum allowed Rayon symbol count when symbol table is present.",
    )
    parser.add_argument(
        "--require-symbols",
        action="store_true",
        help="Fail loudly if `nm` is unavailable or returns zero defined symbols.",
    )
    parser.add_argument(
        "--strip-wheel",
        action="store_true",
        help="Strip `_spharm_rs*.so` inside `--wheel` in-place (updating RECORD) before checking wheel size.",
    )
    parser.add_argument("--summary", type=pathlib.Path, default=None, help="Optional Markdown summary path.")
    args = parser.parse_args(argv)

    errors: list[str] = []
    md: list[str] = ["### ELF & Wheel Size Profile", ""]

    if args.strip_wheel and args.wheel is not None:
        strip_wheel_extension(args.wheel)

    so_path: pathlib.Path | None = args.so
    temp_so: pathlib.Path | None = None

    if args.wheel is not None:
        whl = args.wheel
        whl_mib = whl.stat().st_size / (1024 * 1024)
        md.append(f"- Wheel `{whl.name}`: **{whl_mib:.2f} MiB** (cap: {args.max_wheel_mib:.2f} MiB)")
        print(f"Wheel {whl.name}: {whl_mib:.2f} MiB (cap: {args.max_wheel_mib:.2f} MiB)")
        if whl_mib > args.max_wheel_mib:
            errors.append(f"wheel {whl.name} is {whl_mib:.2f} MiB, exceeds cap {args.max_wheel_mib:.2f} MiB")
        if so_path is None:
            candidate = whl.parent / f".{whl.stem}.ext.so"
            extracted = extract_so_bytes_from_wheel(whl, candidate)
            if extracted is not None:
                so_path = extracted
                temp_so = extracted

    try:
        if so_path is not None and so_path.is_file():
            so_mib = so_path.stat().st_size / (1024 * 1024)
            md.append(f"- Extension `{so_path.name}`: **{so_mib:.2f} MiB** (cap: {args.max_so_mib:.2f} MiB)")
            print(f"Extension {so_path.name}: {so_mib:.2f} MiB (cap: {args.max_so_mib:.2f} MiB)")
            if so_mib > args.max_so_mib:
                errors.append(
                    f"extension {so_path.name} is {so_mib:.2f} MiB, exceeds cap {args.max_so_mib:.2f} MiB"
                )

            size_out = _run_tool(["size", "-A", str(so_path)])
            if size_out:
                secs = parse_size_sections(size_out)
                md.append("")
                md.append("| Section | Size |")
                md.append("| --- | ---: |")
                for sec in TRACKED_SECTIONS:
                    if sec in secs:
                        kib = secs[sec] / 1024.0
                        md.append(f"| `{sec}` | {kib:,.1f} KiB |")
                        print(f"  {sec:18s} {kib:8.1f} KiB")

            nm_cmd = "nm" if shutil.which("nm") else "llvm-nm"
            nm_out, nm_err = _run_tool_verbose(
                [nm_cmd, "-S", "--defined-only", "--demangle", "--size-sort", "-t", "d", str(so_path)]
            )
            if nm_out is not None:
                total_syms, total_bytes, rayon_syms, rayon_bytes, top = parse_nm_symbols(nm_out)
                if total_syms > 0:
                    md.append("")
                    md.append(
                        f"- Symbols: **{total_syms}** ({total_bytes / 1024.0:,.1f} KiB); "
                        f"Rayon symbols: **{rayon_syms}** ({rayon_bytes / 1024.0:,.1f} KiB, "
                        f"cap: {args.max_rayon_syms})"
                    )
                    print(
                        f"  Symbols: {total_syms} ({total_bytes / 1024.0:.1f} KiB), "
                        f"Rayon: {rayon_syms} ({rayon_bytes / 1024.0:.1f} KiB, cap: {args.max_rayon_syms})"
                    )
                    if rayon_syms > args.max_rayon_syms:
                        errors.append(f"Rayon symbol count {rayon_syms} exceeds cap {args.max_rayon_syms}")
                    if top:
                        md.append("")
                        md.append("| Prefix | Size | Syms |")
                        md.append("| --- | ---: | ---: |")
                        for prefix, sz, cnt in top:
                            md.append(f"| `{prefix}` | {sz / 1024.0:,.1f} KiB | {cnt} |")
                elif args.require_symbols:
                    errors.append(
                        f"expected defined symbols in {so_path.name} but `{nm_cmd}` returned 0 symbols"
                    )
                else:
                    print("  Symbols: stripped (skipping Rayon symbol-count check)")
            elif args.require_symbols:
                errors.append(f"`{nm_cmd}` failed while inspecting {so_path.name}: {nm_err}")
    finally:
        if temp_so is not None and temp_so.exists():
            temp_so.unlink()

    if args.summary is not None:
        with args.summary.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(md) + "\n\n")

    if errors:
        for err in errors:
            print(f"ELF_PROFILE_ERROR: {err}", file=sys.stderr)
        return 1
    print("ELF_PROFILE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
