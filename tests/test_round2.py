"""Round 2: the CLI turns library errors into a one-line message, not a traceback."""

import json

from ctxfit.cli import main


def _write(tmp_path, obj):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(obj), encoding="utf-8")
    return str(p)


def test_non_dict_messages_give_clean_error(tmp_path, capsys):
    assert main(["analyze", _write(tmp_path, [1, 2])]) == 1
    assert "ctxfit: error:" in capsys.readouterr().err


def test_strict_overflow_gives_clean_error(tmp_path, capsys):
    msgs = [{"role": "system", "content": "x " * 2000}, {"role": "user", "content": "hi"}]
    assert main(["--budget", "10", "--strict", "fit", _write(tmp_path, msgs)]) == 1
    assert "ctxfit: error:" in capsys.readouterr().err


def test_unwritable_output_gives_clean_error(tmp_path, capsys):
    msgs = [{"role": "user", "content": "hi"}]
    out = str(tmp_path / "no" / "such" / "dir" / "f.json")
    assert main(["fit", _write(tmp_path, msgs), "--out", out]) == 1
    assert "ctxfit: error:" in capsys.readouterr().err
