"""Tests for the ctxfit CLI."""

import json

import pytest

from ctxfit.cli import build_parser, main


@pytest.fixture
def convo_file(tmp_path):
    msgs = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello " * 500},
    ]
    p = tmp_path / "convo.json"
    p.write_text(json.dumps(msgs), encoding="utf-8")
    return str(p)


def test_analyze_table(convo_file, capsys):
    rc = main(["--budget", "128000", "analyze", convo_file])
    assert rc == 0  # under budget
    out = capsys.readouterr().out
    assert "system" in out and "history" in out
    assert "est. tokens" in out


def test_analyze_json(convo_file, capsys):
    rc = main(["analyze", convo_file, "--format", "json"])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["message_count"] == 3
    assert info["over_budget"] is False
    assert "usage_est" in info and "top_consumers" in info


def test_analyze_over_budget_exit_code(convo_file, capsys):
    rc = main(["--budget", "10", "analyze", convo_file, "--format", "json"])
    assert rc == 2
    info = json.loads(capsys.readouterr().out)
    assert info["over_budget"] is True
    assert info["warnings"]


def test_fit_writes_files(convo_file, tmp_path, capsys):
    out = str(tmp_path / "fitted.json")
    rep = str(tmp_path / "report.json")
    rc = main(["--budget", "100", "fit", convo_file, "--out", out, "--report", rep])
    assert rc == 2  # tiny budget: strategies can't shrink prose -> warns
    fitted = json.loads(open(out, encoding="utf-8").read())
    assert isinstance(fitted, list)
    report = json.loads(open(rep, encoding="utf-8").read())
    assert "total_before" in report
    assert "est. tokens" in capsys.readouterr().out


def test_fit_over_budget_exit_code(tmp_path, capsys):
    msgs = [{"role": "user", "content": "x" * 50_000}]
    p = tmp_path / "big.json"
    p.write_text(json.dumps(msgs), encoding="utf-8")
    rc = main(["--budget", "50", "fit", str(p)])
    assert rc == 2  # warns, can't fully fit


def test_estimate_text(capsys):
    rc = main(["estimate", "hello world"])
    assert rc == 0
    assert "est. tokens" in capsys.readouterr().out


def test_estimate_file(tmp_path, capsys):
    p = tmp_path / "t.txt"
    p.write_text("a" * 400, encoding="utf-8")
    rc = main(["estimate", "--file", str(p)])
    assert rc == 0
    assert "100" in capsys.readouterr().out  # 400 chars / 4


def test_missing_file_errors_cleanly(capsys):
    rc = main(["analyze", "/does/not/exist.json"])
    assert rc == 1
    assert "error" in capsys.readouterr().err


def test_bad_budgets_flag_errors(capsys):
    rc = main(["--budgets", "bogus", "analyze", "/does/not/exist.json"])
    assert rc == 1


def test_parser_has_subcommands():
    p = build_parser()
    for cmd in ("analyze", "fit", "estimate"):
        assert cmd in p._subparsers._group_actions[0].choices


def test_flags_work_after_subcommand(convo_file, capsys):
    main(["analyze", convo_file, "--budget", "1000", "--format", "json"])
    after = json.loads(capsys.readouterr().out)
    main(["--budget", "1000", "analyze", convo_file, "--format", "json"])
    before = json.loads(capsys.readouterr().out)
    assert after["total_budget"] == before["total_budget"] == 1000


def test_top_level_flag_not_clobbered_by_subparser_default(convo_file, capsys):
    main(
        ["--budget", "1000", "--estimator", "heuristic", "analyze", convo_file, "--format", "json"]
    )
    info = json.loads(capsys.readouterr().out)
    assert info["total_budget"] == 1000


def test_readme_cli_examples_run(convo_file, tmp_path, capsys):
    out, rep = str(tmp_path / "fitted.json"), str(tmp_path / "report.json")
    examples = [
        ["analyze", convo_file, "--budget", "128000"],
        ["analyze", convo_file, "--format", "json", "--top", "20"],
        ["fit", convo_file, "--out", out, "--report", rep, "--aggressive"],
        [
            "--budget",
            "64000",
            "--budgets",
            "retrieved=0.6,history=0.2",
            "--strict",
            "fit",
            convo_file,
        ],
        ["estimate", "some text"],
    ]
    for argv in examples:
        assert main(argv) == 0, argv


def test_version_flag(capsys):
    from ctxfit import __version__

    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_analyze_by_tool(tmp_path, capsys):
    def call(cid, name):
        return {"id": cid, "type": "function", "function": {"name": name, "arguments": "{}"}}

    msgs = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [call("a1", "grep"), call("b1", "read"), call("c1", "ls")],
        },
        {"role": "tool", "tool_call_id": "a1", "content": "g" * 400},
        {"role": "tool", "tool_call_id": "b1", "content": "r" * 2000},
        {"role": "tool", "tool_call_id": "c1", "content": "l" * 40},
        {"role": "assistant", "content": None, "tool_calls": [call("b2", "read")]},
        {"role": "tool", "tool_call_id": "b2", "content": "r" * 1000},
    ]
    p = tmp_path / "tools.json"
    p.write_text(json.dumps(msgs), encoding="utf-8")
    main(["analyze", str(p), "--by-tool", "--format", "json", "--top", "100"])
    info = json.loads(capsys.readouterr().out)
    per_msg = {}
    for t in info["top_consumers"]:
        if t["kind"] == "tool_result":
            per_msg[t["index"]] = t["est_tokens"]
    by_tool = info["by_tool"]
    assert [row["tool"] for row in by_tool] == ["read", "grep", "ls"]
    assert sum(r["est_tokens"] for r in by_tool) == sum(per_msg.values())
    read = next(r for r in by_tool if r["tool"] == "read")
    assert read["results"] == 2

    main(["analyze", str(p), "--by-tool"])
    out = capsys.readouterr().out
    assert "by tool" in out and "read" in out


def test_python_dash_m_runs(tmp_path):
    import subprocess
    import sys

    r = subprocess.run(
        [sys.executable, "-m", "ctxfit", "--version"], capture_output=True, text=True
    )
    assert r.returncode == 0 and "ctxfit" in r.stdout


def test_demo_shows_savings_without_any_file(capsys):
    rc = main(["demo"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "est. tokens" in out and "demo" in out.lower()
    assert "-" in out  # a reduction line


def test_input_from_stdin(monkeypatch, capsys):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO('[{"role":"user","content":"hi"}]'))
    rc = main(["analyze", "-", "--format", "json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["message_count"] == 1


def test_bom_file_is_accepted(tmp_path, capsys):
    p = tmp_path / "bom.json"
    p.write_bytes(b"\xef\xbb\xbf" + b'[{"role":"user","content":"hi"}]')  # PowerShell '>' output
    assert main(["analyze", str(p), "--format", "json"]) == 0


def test_missing_file_is_a_plain_error(capsys):
    rc = main(["analyze", "no-such-file.json"])
    err = capsys.readouterr().err
    assert rc == 1 and "no-such-file.json" in err and "Traceback" not in err


def test_bad_json_names_the_file(tmp_path, capsys):
    p = tmp_path / "bad.json"
    p.write_text("{not json", encoding="utf-8")
    rc = main(["analyze", str(p)])
    err = capsys.readouterr().err
    assert rc == 1 and "bad.json" in err
