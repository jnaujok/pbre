"""pbfix: diagnose and fix damaged protobuf captures in bulk.

For every file matching the given wildcards, pbfix first scans the bytes with
pbre's own checks to work out what (if anything) is wrong, then applies only
the fixes that file needs, in the right order:

1. **Double UTF-8 encoding** (bytes read as Latin-1 and written as UTF-8,
   so every byte >= 0x80 became a C2/C3 pair): undone exactly with
   ``.decode("utf-8").encode("latin-1")``.
2. **EF BF BD damage** (a UTF-8 decode replaced invalid bytes with U+FFFD,
   which shifts every later offset and breaks the length prefixes): the
   structure is rebuilt with :func:`pbre.repair.repair`, recovering the
   lengths it determines. Values that contain lost bytes stay uncertain and
   are listed in the report.
3. **Extra bytes around the message** (optional, ``--trim``): the most
   plausible message span from :func:`pbre.scan.find_start` is kept.

Step 1 has to come before step 2: replacement characters that went through a
double encoding show up as ``C3 AF C2 BF C2 BD``, not ``EF BF BD``.

A file that already parses as a protobuf message is left alone. Fixed files
are written to the ``--out-dir`` folder; originals are never modified.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePath
from typing import List, Optional, Sequence

from . import __version__
from .inputs import fix_mojibake, looks_double_encoded
from .repair import RepairTooHard, count_replacements, repair
from .scan import LOW_CONFIDENCE, find_start, scan
from .wire import DecodeError, parse_message

_WILDCARD_CHARS = set("*?[")
# --trim only keeps a span that covers at least this much of the file; a
# small span that happens to parse inside a large blob isn't a recovery.
_MIN_TRIM_COVERAGE = 0.5


@dataclass
class Step:
    name: str  # "double-encoding", "repair" or "trim"
    detail: str


@dataclass
class FileResult:
    path: str
    status: str  # "ok", "fixed", "needs-fixing", "failed"
    size_in: int
    size_out: Optional[int] = None
    found: List[str] = field(default_factory=list)  # what the scan found
    steps: List[Step] = field(default_factory=list)  # fixes applied (or planned)
    lost_bytes: List[dict] = field(default_factory=list)  # from repair
    output: Optional[str] = None
    error: Optional[str] = None


def _parses(data: bytes) -> bool:
    try:
        parse_message(data)
        return True
    except DecodeError:
        return False


def _pipeline(data: bytes, undo_double: bool, trim: bool) -> dict:
    """Run the fixes on ``data``, optionally starting by undoing double
    encoding. Returns a result dict including ``fixed`` (bytes or None) and
    ``kept`` (fraction of the post-fix bytes kept by --trim, 1.0 if none)."""
    found: List[str] = []
    steps: List[Step] = []
    lost: List[dict] = []
    work = data

    # 1. Double UTF-8 encoding.
    if undo_double:
        found.append("double UTF-8 encoding (C2/C3 pairs that undo cleanly)")
        try:
            undone = fix_mojibake(work)
        except ValueError as e:
            return {"status": "failed", "found": found, "error": str(e), "fixed": None, "kept": 0.0, "steps": steps}
        steps.append(Step("double-encoding", f"undo double UTF-8 encoding ({len(work)} -> {len(undone)} bytes)"))
        work = undone

    # 2. EF BF BD damage. If the repair can't find a structure, carry on with
    # the bytes unchanged: they may be a valid message with a literal U+FFFD
    # in a string, wrapped in extra bytes that --trim can handle.
    replacements = count_replacements(work)
    if replacements and not _parses(work):
        found.append(
            f"{replacements} EF BF BD replacement character{'s' if replacements != 1 else ''} "
            "(bytes lost to a UTF-8 decode; later lengths are off)"
        )
        try:
            result = repair(work)
            why = "found no consistent structure"
        except RepairTooHard as e:
            result, why = None, f"gave up: {e}"
        if result is None:
            found.append(f"repair {why}; continuing with the bytes unchanged")
        else:
            exact = sum(b.status == "exact" for b in result.lost)
            guess = sum(b.status == "guess" for b in result.lost)
            unknown = sum(b.status == "unknown" for b in result.lost)
            steps.append(
                Step(
                    "repair",
                    f"rebuild the structure around {len(result.lost)} lost byte{'s' if len(result.lost) != 1 else ''}: "
                    f"{exact} recovered exactly, {guess} guessed, {unknown} unknown "
                    f"({len(work)} -> {len(result.data)} bytes)",
                )
            )
            lost = [
                {"offset": b.offset, "value": f"0x{b.value:02x}" if b.status != "unknown" else None,
                 "status": b.status, "what": b.what}
                for b in result.lost
            ]
            work = result.data

    # 3. Extra bytes around the message.
    kept = 1.0
    trimmable = False
    if not _parses(work):
        result = scan(work, top=1)
        found.extend(f"scan: {h}" for h in result.hints)
        best = result.best
        if best is not None and (best.leading or best.trailing):
            coverage = (best.end - best.start) / len(work)
            trimmable = coverage >= _MIN_TRIM_COVERAGE and best.confidence >= LOW_CONFIDENCE
            found.append(
                f"best message span is bytes {best.start}..{best.end} of {len(work)} "
                f"({best.leading} leading, {best.trailing} trailing extra; "
                f"confidence {best.confidence:.2f})"
                + ("" if trimmable else "; too small or uncertain to trust")
            )
            if trim and trimmable:
                c = find_start(work)
                steps.append(
                    Step("trim", f"trim to bytes {c.start}..{c.end} (drop {c.leading} leading, {c.trailing} trailing)")
                )
                kept = (c.end - c.start) / len(work)
                work = work[c.start : c.end]

    common = {"found": found, "steps": steps, "lost_bytes": lost, "kept": kept}
    if not _parses(work):
        if not trim and trimmable:
            error = "the message has extra bytes around it; use --trim to cut them away"
        elif steps:
            error = "still not a valid protobuf message after the fixes above"
        else:
            error = "no known damage pattern found, and it is not a valid protobuf message"
        return {"status": "failed", "error": error, "fixed": None, **common}
    return {"status": "fixed", "fixed": work, **common}


def _rank(r: dict, undid_double: bool):
    """Prefer: a fix over a failure; no trimming over trimming; keeping more
    of the data; and, all else equal, leaving the bytes' encoding alone."""
    trimmed = any(s.name == "trim" for s in r["steps"])
    return (r["status"] == "fixed", not trimmed, r["kept"], not undid_double)


def diagnose_and_fix(data: bytes, trim: bool = False, force_mojibake: bool = False):
    """Work out what is wrong with ``data`` and fix it.

    Returns ``(result_fields, fixed_bytes)``; ``fixed_bytes`` is None when no
    fix was needed or the data couldn't be fixed (``error`` says why).

    A clean Latin-1 round trip doesn't prove the data was double-encoded: a
    valid message with ordinary UTF-8 text (an "é" is C3 A9) round-trips too.
    So when double encoding is suspected, both readings are tried, and the
    one that yields a message with the least guessing wins (see _rank).
    """
    if _parses(data) and not force_mojibake:
        return {"status": "ok", "found": ["already a valid protobuf message"]}, None

    if force_mojibake:
        choice = _pipeline(data, True, trim)
    elif looks_double_encoded(data):
        with_undo = _pipeline(data, True, trim)
        without = _pipeline(data, False, trim)
        if _rank(with_undo, True) >= _rank(without, False):
            choice = with_undo
        else:
            choice = without
            choice["found"].insert(
                0,
                "C2/C3 pairs look like double UTF-8 encoding, but undoing it doesn't give a "
                "better result; treating them as ordinary UTF-8 text",
            )
    else:
        choice = _pipeline(data, False, trim)
    fixed = choice.pop("fixed")
    choice.pop("kept")
    return choice, fixed


def expand_patterns(patterns: Sequence[str]) -> List[str]:
    """Expand wildcards ourselves (so quoted patterns and Windows shells
    work), including ``**`` for recursion. Plain paths are kept as given."""
    seen = set()
    out = []
    for pattern in patterns:
        if any(c in pattern for c in _WILDCARD_CHARS):
            matches = sorted(glob.glob(pattern, recursive=True))
        else:
            matches = [pattern]
        for m in matches:
            if os.path.isdir(m):
                continue
            key = os.path.realpath(m)
            if key not in seen:
                seen.add(key)
                out.append(m)
    return out


def _output_path(src: str, out_dir: Path, flavour=PurePath) -> Path:
    """Keep relative paths under the output folder; use the bare name for
    anything anchored or climbing out with '..'.

    "Anchored" is stricter than "absolute": on Windows ``\\caps\\a.bin``
    (root-relative) and ``C:a.bin`` (drive-relative) aren't absolute, but
    joining either onto the output folder would discard the folder."""
    p = flavour(src)
    if not p.anchor and ".." not in p.parts:
        return out_dir.joinpath(*p.parts)
    return out_dir / p.name


def _same_file(a, b) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.realpath(a) == os.path.realpath(b)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pbfix",
        description="Scan protobuf captures for encoding damage and write fixed copies. "
        "Each file is diagnosed first; only the fixes it needs are applied.",
    )
    parser.add_argument("--version", action="version", version=f"pbfix (pbre) {__version__}")
    parser.add_argument(
        "patterns",
        nargs="+",
        metavar="PATTERN",
        help="files or wildcards, e.g. 'captures/*.bin' or 'data/**/*.pb' (quote them to let "
        "pbfix expand them, which also works on Windows and with '**' for subfolders)",
    )
    parser.add_argument("-o", "--out-dir", metavar="DIR", help="folder to write fixed files to (created if needed)")
    parser.add_argument("--check", action="store_true", help="only diagnose and report; write nothing")
    parser.add_argument("--trim", action="store_true", help="also cut away extra bytes around the message (uses pbre's scan)")
    parser.add_argument(
        "--force-mojibake",
        action="store_true",
        help="undo double encoding even when the file already parses or doesn't look double encoded",
    )
    parser.add_argument("--copy-unchanged", action="store_true", help="also copy files that needed no fixing into --out-dir")
    parser.add_argument("--overwrite", action="store_true", help="replace files that already exist in --out-dir")
    parser.add_argument("--report", metavar="FILE", help="also write a JSON report of every file to FILE")
    parser.add_argument("-v", "--verbose", action="store_true", help="list every lost byte from repairs")
    parser.add_argument("-q", "--quiet", action="store_true", help="only print problems and the summary")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.check and not args.out_dir:
        print("pbfix: give an output folder with -o DIR, or use --check to only diagnose", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir) if args.out_dir else None

    files = expand_patterns(args.patterns)
    if out_dir is not None and out_dir.exists():
        inside = os.path.realpath(out_dir) + os.sep
        files = [f for f in files if not os.path.realpath(f).startswith(inside)]
    if not files:
        print("pbfix: no files matched " + " ".join(repr(p) for p in args.patterns), file=sys.stderr)
        return 2
    if args.report:
        clashes = [f for f in files if _same_file(args.report, f)]
        if out_dir is not None:
            clashes += [str(_output_path(f, out_dir)) for f in files if _same_file(args.report, _output_path(f, out_dir))]
        if clashes:
            print(
                f"pbfix: --report {args.report} would overwrite {clashes[0]}; choose another report path",
                file=sys.stderr,
            )
            return 2

    results: List[FileResult] = []
    for path in files:
        try:
            data = Path(path).read_bytes()
        except OSError as e:
            results.append(FileResult(path, "failed", 0, error=str(e)))
            _print(results[-1], args)
            continue
        fields, fixed = diagnose_and_fix(data, trim=args.trim, force_mojibake=args.force_mojibake)
        res = FileResult(path, fields["status"], len(data))
        res.found = fields.get("found", [])
        res.steps = fields.get("steps", [])
        res.lost_bytes = fields.get("lost_bytes", [])
        res.error = fields.get("error")
        if args.check:
            if res.status == "fixed":
                res.status = "needs-fixing"
                res.size_out = len(fixed)
        else:
            payload = fixed if res.status == "fixed" else (data if res.status == "ok" and args.copy_unchanged else None)
            if payload is not None:
                dest = _output_path(path, out_dir)
                if any(_same_file(dest, f) for f in files):
                    res.status, res.error = "failed", f"{dest} is an input file; refusing to overwrite it"
                elif dest.exists() and not args.overwrite:
                    res.status, res.error = "failed", f"{dest} already exists (use --overwrite)"
                else:
                    try:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(payload)
                        res.output, res.size_out = str(dest), len(payload)
                    except OSError as e:
                        res.status, res.error = "failed", f"could not write {dest}: {e}"
        results.append(res)
        _print(res, args)

    counts = {s: sum(r.status == s for r in results) for s in ("ok", "fixed", "needs-fixing", "failed")}
    parts = [f"{len(results)} file{'s' if len(results) != 1 else ''}"]
    labels = {"ok": "already valid", "fixed": "fixed", "needs-fixing": "need fixing", "failed": "failed"}
    parts += [f"{n} {labels[s]}" for s, n in counts.items() if n]
    print("pbfix: " + ", ".join(parts))
    if args.report:
        try:
            Path(args.report).write_text(
                json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            print(f"pbfix: wrote report to {args.report}")
        except OSError as e:
            print(f"pbfix: could not write report {args.report}: {e}", file=sys.stderr)
            return 1
    return 1 if counts["failed"] else 0


def _print(r: FileResult, args) -> None:
    if args.quiet and r.status in ("ok", "fixed"):
        return
    if r.status == "ok":
        head = "ok, already valid" + (f" (copied to {r.output})" if r.output else "")
    elif r.status == "fixed":
        head = f"fixed -> {r.output} ({r.size_in} -> {r.size_out} bytes)"
    elif r.status == "needs-fixing":
        head = f"needs fixing ({r.size_in} -> {r.size_out} bytes after fixes)"
    else:
        head = f"FAILED: {r.error}"
    print(f"{r.path}: {head}")
    if r.status == "ok":
        return
    for f in r.found:
        print(f"  found: {f}")
    for s in r.steps:
        print(f"  {'fix' if r.status != 'needs-fixing' else 'would fix'}: {s.detail}")
    uncertain = [b for b in r.lost_bytes if b["status"] != "exact"]
    if uncertain and r.status in ("fixed", "needs-fixing"):
        print(
            f"  note: {len(uncertain)} lost byte{'s' if len(uncertain) != 1 else ''} could not be "
            "fully recovered; their values are placeholders (see -v or --report)"
        )
    if args.verbose:
        for b in r.lost_bytes:
            print(f"    offset {b['offset']:>6}: {b['value'] or '0x??'}  {b['status']:<7}  {b['what']}")


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
