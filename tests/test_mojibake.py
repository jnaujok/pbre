"""Tests for --fix-mojibake: undoing a double UTF-8 encoding."""

import base64

import pytest

from pbre.cli import main
from pbre.inputs import fix_mojibake, looks_double_encoded
from pbre.scan import scan

# varint 150, string "testing", nested {1: 150}, float 1.5: several bytes >= 0x80
ORIG = bytes.fromhex("089601120774657374696e671a03089601250000c03f")


def double_encode(data: bytes) -> bytes:
    return data.decode("latin-1").encode("utf-8")


def test_fix_mojibake_is_exact_inverse():
    assert fix_mojibake(double_encode(ORIG)) == ORIG
    every_byte = bytes(range(256))
    assert fix_mojibake(double_encode(every_byte)) == every_byte


def test_plain_ascii_is_unchanged():
    assert fix_mojibake(b"\x08\x01\x12\x02hi") == b"\x08\x01\x12\x02hi"


def test_not_utf8_is_rejected():
    with pytest.raises(ValueError, match="not valid UTF-8"):
        fix_mojibake(b"\x08\x96\x01")


def test_cp1252_double_encoding_is_explained():
    # 0x80 read as Windows-1252 is the euro sign, which Latin-1 can't hold
    data = b"\x80".decode("cp1252").encode("utf-8")
    with pytest.raises(ValueError, match="Windows-1252"):
        fix_mojibake(data)


def test_detector():
    assert looks_double_encoded(double_encode(ORIG))
    assert not looks_double_encoded(ORIG)  # not valid UTF-8
    assert not looks_double_encoded(b"\x08\x01")  # nothing to undo


def test_scan_hint():
    assert any("--fix-mojibake" in h for h in scan(double_encode(ORIG)).hints)


def run(capsys, *args):
    rc = main(list(args))
    out = capsys.readouterr()
    return rc, out.out, out.err


def test_cli_decode_suggests_and_fixes(tmp_path, capsys):
    p = tmp_path / "double.bin"
    p.write_bytes(double_encode(ORIG))
    with pytest.raises(SystemExit) as e:
        main(["decode", str(p), "--no-prompt"])
    assert "try --fix-mojibake" in str(e.value)
    rc, out, err = run(capsys, "decode", "--fix-mojibake", str(p), "--no-prompt")
    assert rc == 0
    assert '2 field_2: string = "testing"' in out
    assert "4 field_4: float = 1.5" in out
    assert f"{len(double_encode(ORIG))} bytes -> {len(ORIG)} bytes" in err


def test_cli_applies_after_format_and_before_skip(tmp_path, capsys):
    p = tmp_path / "double.b64"
    p.write_text(base64.b64encode(b"\xc3\xbf\xc3\xbf" + double_encode(ORIG)).decode())
    rc, out, _ = run(capsys, "decode", "-f", "base64", "--fix-mojibake", "--skip", "2", str(p), "--no-prompt")
    assert '"testing"' in out  # two U+00FF chars collapse to 2 bytes, then get skipped


def test_cli_proto_and_scan_accept_flag(tmp_path, capsys):
    p = tmp_path / "double.bin"
    p.write_bytes(double_encode(ORIG))
    rc, out, _ = run(capsys, "proto", "--fix-mojibake", str(p))
    assert "float field_4 = 4;" in out
    rc, out, _ = run(capsys, "scan", "--fix-mojibake", str(p))
    assert "  1        0       22" in out


def test_cli_rejects_input_that_is_not_double_encoded(tmp_path):
    p = tmp_path / "plain.bin"
    p.write_bytes(ORIG)
    with pytest.raises(SystemExit) as e:
        main(["decode", "--fix-mojibake", str(p), "--no-prompt"])
    assert "not valid UTF-8" in str(e.value)
