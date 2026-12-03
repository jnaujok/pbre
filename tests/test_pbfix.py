"""Tests for the pbfix bulk diagnose-and-fix tool."""

import json
import os

import pytest

from helpers import message_class
from pbre.pbfix import diagnose_and_fix, expand_patterns, main
from test_repair import SRC, make, mangle


def double(data: bytes) -> bytes:
    return data.decode("latin-1").encode("utf-8")


@pytest.fixture(scope="module")
def orig():
    return make(message_class(SRC, "Envelope"))


@pytest.fixture
def caps(tmp_path, orig, monkeypatch):
    """A folder of captures with every kind of damage; cwd is tmp_path."""
    (tmp_path / "caps" / "sub").mkdir(parents=True)
    files = {
        "caps/valid.bin": orig,
        "caps/double.bin": double(orig),
        "caps/mangled.bin": mangle(orig),
        "caps/sub/both.bin": double(mangle(orig)),
        "caps/header.bin": b"HDR\x00\x07" + orig,
        "caps/hopeless.bin": bytes(range(256)) * 3,
        "caps/notes.txt": b"not a capture",
    }
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    monkeypatch.chdir(tmp_path)
    return tmp_path


# --- diagnosis -------------------------------------------------------------


def test_valid_file_is_left_alone(orig):
    fields, fixed = diagnose_and_fix(orig)
    assert fields["status"] == "ok" and fixed is None


def test_double_encoding_is_undone_exactly(orig):
    fields, fixed = diagnose_and_fix(double(orig))
    assert fields["status"] == "fixed" and fixed == orig
    assert [s.name for s in fields["steps"]] == ["double-encoding"]


def test_replacement_damage_is_repaired(orig):
    fields, fixed = diagnose_and_fix(mangle(orig))
    assert fields["status"] == "fixed" and len(fixed) == len(orig)
    assert [s.name for s in fields["steps"]] == ["repair"]
    assert fields["lost_bytes"]  # reported, with offsets and roles
    uncertain = {b["offset"] for b in fields["lost_bytes"] if b["status"] != "exact"}
    assert {i for i in range(len(orig)) if orig[i] != fixed[i]} <= uncertain


def test_both_kinds_of_damage_are_fixed_in_order(orig):
    fields, fixed = diagnose_and_fix(double(mangle(orig)))
    assert [s.name for s in fields["steps"]] == ["double-encoding", "repair"]
    assert fixed == diagnose_and_fix(mangle(orig))[1]


def test_trim_is_opt_in_and_guarded(orig):
    fields, fixed = diagnose_and_fix(b"HDR\x00\x07" + orig)
    assert fields["status"] == "failed" and "--trim" in fields["error"]
    fields, fixed = diagnose_and_fix(b"HDR\x00\x07" + orig, trim=True)
    assert fixed == orig
    # a small parseable fragment inside random data is not a recovery
    fields, fixed = diagnose_and_fix(bytes(range(256)) * 3, trim=True)
    assert fields["status"] == "failed" and fixed is None
    assert any("too small or uncertain" in f for f in fields["found"])


# --- wildcards -------------------------------------------------------------


def test_expand_patterns(caps):
    assert expand_patterns(["caps/*.bin"]) == [
        "caps/double.bin", "caps/header.bin", "caps/hopeless.bin", "caps/mangled.bin", "caps/valid.bin",
    ]
    assert "caps/sub/both.bin" in expand_patterns(["caps/**/*.bin"])
    # duplicates and directories are dropped; plain paths are kept as given
    assert expand_patterns(["caps/valid.bin", "caps/*.bin", "caps"]).count("caps/valid.bin") == 1
    assert expand_patterns(["caps/nothing*.bin"]) == []


# --- CLI -------------------------------------------------------------------


def run(capsys, *args):
    rc = main(list(args))
    out = capsys.readouterr()
    return rc, out.out, out.err


def test_check_writes_nothing(caps, capsys):
    rc, out, _ = run(capsys, "--check", "caps/**/*.bin")
    assert rc == 1  # hopeless.bin fails
    assert "caps/double.bin: needs fixing" in out
    assert "would fix: undo double UTF-8 encoding" in out
    assert "caps/valid.bin: ok, already valid" in out
    assert "6 files, 1 already valid, 3 need fixing, 2 failed" in out
    assert not (caps / "fixed").exists()


def test_fix_into_out_dir(caps, capsys, orig):
    rc, out, _ = run(capsys, "--trim", "-o", "fixed", "caps/**/*.bin")
    assert rc == 1
    assert (caps / "fixed/caps/double.bin").read_bytes() == orig
    assert (caps / "fixed/caps/header.bin").read_bytes() == orig
    assert len((caps / "fixed/caps/sub/both.bin").read_bytes()) == len(orig)
    assert not (caps / "fixed/caps/valid.bin").exists()  # unchanged files aren't copied by default
    assert not (caps / "fixed/caps/hopeless.bin").exists()
    assert (caps / "caps/double.bin").read_bytes() == double(orig)  # originals untouched
    assert "4 fixed, 1 failed" in out


def test_out_dir_required_unless_check(caps, capsys):
    rc, _, err = run(capsys, "caps/*.bin")
    assert rc == 2 and "-o DIR" in err


def test_no_matches(caps, capsys):
    rc, _, err = run(capsys, "--check", "caps/*.nope")
    assert rc == 2 and "no files matched" in err


def test_existing_outputs_not_overwritten_and_not_reprocessed(caps, capsys):
    run(capsys, "-o", "fixed", "caps/double.bin")
    rc, out, _ = run(capsys, "-o", "fixed", "caps/double.bin")
    assert rc == 1 and "already exists (use --overwrite)" in out
    rc, out, _ = run(capsys, "-o", "fixed", "--overwrite", "caps/double.bin")
    assert rc == 0
    # files inside the output folder are never picked up as inputs
    rc, out, _ = run(capsys, "--check", "-o", "fixed", "**/double.bin")
    assert "fixed/caps/double.bin" not in out


def test_copy_unchanged_report_and_exit_code(caps, capsys):
    rc, out, _ = run(
        capsys, "-o", "out", "--copy-unchanged", "--report", "report.json", "caps/valid.bin", "caps/mangled.bin"
    )
    assert rc == 0
    assert (caps / "out/caps/valid.bin").exists()
    report = json.loads((caps / "report.json").read_text())
    by_path = {r["path"]: r for r in report}
    assert by_path["caps/valid.bin"]["status"] == "ok"
    mangled = by_path["caps/mangled.bin"]
    assert mangled["status"] == "fixed" and mangled["output"] == os.path.join("out", "caps", "mangled.bin")
    assert mangled["lost_bytes"][0]["what"].startswith("length of field 8")


def test_verbose_lists_lost_bytes(caps, capsys):
    rc, out, _ = run(capsys, "--check", "-v", "caps/mangled.bin")
    assert "offset      1:" in out and "length of field 8" in out


def test_entry_point_declared():
    import pathlib
    import tomllib

    meta = tomllib.loads((pathlib.Path(__file__).parent.parent / "pyproject.toml").read_text())
    assert meta["project"]["scripts"]["pbfix"] == "pbre.pbfix:main"


# --- regressions from review -----------------------------------------------


def test_valid_utf8_text_is_not_mistaken_for_double_encoding():
    """C3 A9 ("é") round-trips through Latin-1, but here it's real text: the
    file is a valid message behind one junk byte."""
    msg = b"\x0a\x02\xc3\xa9" + b"\x10\x01" * 20
    fields, fixed = diagnose_and_fix(b"\x00" + msg, trim=True)
    assert fixed == msg
    assert [s.name for s in fields["steps"]] == ["trim"]
    assert "treating them as ordinary UTF-8 text" in fields["found"][0]


def test_real_double_encoding_still_wins(orig):
    fields, fixed = diagnose_and_fix(double(orig), trim=True)
    assert fixed == orig and [s.name for s in fields["steps"]] == ["double-encoding"]


def test_failed_repair_falls_through_to_trim():
    """A valid message with a literal U+FFFD in a string, behind a junk byte."""
    fields, fixed = diagnose_and_fix(bytes.fromhex("000a03efbfbd"), trim=True)
    assert fixed == bytes.fromhex("0a03efbfbd")
    assert any("continuing with the bytes unchanged" in f for f in fields["found"])


def test_anchored_windows_paths_stay_inside_out_dir():
    from pathlib import Path, PureWindowsPath

    from pbre.pbfix import _output_path

    out = Path("fixed")
    assert _output_path(r"caps\a.bin", out, PureWindowsPath) == out / "caps" / "a.bin"
    for src in (r"\caps\a.bin", "C:a.bin", r"C:\caps\a.bin", r"..\a.bin"):
        assert _output_path(src, out, PureWindowsPath) == out / "a.bin"


def test_report_cannot_overwrite_inputs_or_outputs(caps, capsys, orig):
    before = (caps / "caps/valid.bin").read_bytes()
    rc, _, err = run(capsys, "--check", "--report", "caps/valid.bin", "caps/valid.bin")
    assert rc == 2 and "would overwrite caps/valid.bin" in err
    assert (caps / "caps/valid.bin").read_bytes() == before
    rc, _, err = run(capsys, "-o", "out", "--report", "out/caps/double.bin", "caps/double.bin")
    assert rc == 2 and "would overwrite" in err


def test_write_errors_fail_one_file_and_continue(caps, capsys, orig):
    (caps / "ro").mkdir()
    (caps / "ro" / "caps").write_bytes(b"")  # a file where a folder is needed
    rc, out, _ = run(capsys, "-o", "ro", "--report", "r.json", "caps/double.bin", "caps/mangled.bin")
    assert rc == 1
    assert "could not write" in out
    report = json.loads((caps / "r.json").read_text())  # still written
    assert {r["status"] for r in report} == {"failed"}
