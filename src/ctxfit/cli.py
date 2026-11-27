"""ctxfit CLI: analyze and fit saved conversations."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import __version__
from .budgets import Budget, BudgetOverflow
from .pipeline import FitPipeline, PairingBroken


def _load(path: str) -> list[Any]:
    """Read messages from a JSON file, or from stdin when path is '-'."""
    try:
        if path == "-":
            data = json.loads(sys.stdin.read())
        else:
            # utf-8-sig: PowerShell's '>' writes a BOM that plain utf-8 rejects.
            with open(path, encoding="utf-8-sig") as fh:
                data = json.load(fh)
    except FileNotFoundError:
        raise ValueError(f"{path}: file not found") from None
    except UnicodeDecodeError:
        raise ValueError(f"{path}: not UTF-8 text (re-save it as UTF-8 JSON)") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: not valid JSON ({exc})") from None
    if isinstance(data, dict) and "messages" in data:
        data = data["messages"]
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON array of messages")
    return data


def _parse_budgets(spec: str | None) -> dict[str, float] | None:
    if not spec:
        return None
    out: dict[str, float] = {}
    for part in spec.split(","):
        k, _, v = part.partition("=")
        k, v = k.strip(), v.strip()
        if not k or not v:
            raise ValueError(f"bad --budgets entry: {part!r} (expected section=fraction)")
        out[k] = float(v)
    return out


def _build_pipeline(args: argparse.Namespace) -> FitPipeline:
    return FitPipeline(
        estimator=args.estimator,
        budget=Budget.from_overrides(total=args.budget, overrides=_parse_budgets(args.budgets)),
        strict=args.strict,
        aggressive=args.aggressive,
    )


def cmd_analyze(args: argparse.Namespace) -> int:
    raw = _load(args.input)
    pipeline = _build_pipeline(args)
    info = pipeline.analyze(raw, flavor=args.flavor, top_n=args.top, by_tool=args.by_tool)
    if args.format == "json":
        print(json.dumps(info, indent=2))
    else:
        _print_table(info)
    return 2 if info["over_budget"] else 0


def _print_table(info: dict[str, Any]) -> None:
    print(f"ctxfit analyze  [{info['estimator']}]  budget {info['total_budget']:,} est. tokens")
    print(f"messages: {info['message_count']}   total used: {info['total_used_est']:,} est. tokens")
    print()
    print(f"{'section':10s} {'used (est)':>11s} {'budget':>11s} {'status':>8s}")
    for s in ("system", "retrieved", "history", "scratchpad"):
        used = info["usage_est"].get(s, 0)
        allowed = info["allowances"][s]
        status = "OVER" if used > allowed else "ok"
        print(f"{s:10s} {used:>11,} {allowed:>11,} {status:>8s}")
    print()
    if info["warnings"]:
        print("warnings:")
        for w in info["warnings"]:
            print(f"  ! {w}")
        print()
    print(f"top {len(info['top_consumers'])} messages by est. tokens:")
    for t in info["top_consumers"]:
        print(
            f"  #{t['index']:<4d} {t['est_tokens']:>8,}  {t['role']}/{t['kind']} "
            f"[{t['section']}]  {t['preview']}"
        )
    if "by_tool" in info:
        print()
        print("est. tokens by tool (tool results):")
        for row in info["by_tool"]:
            print(f"  {row['est_tokens']:>8,}  {row['tool']}  ({row['results']} result(s))")


def cmd_fit(args: argparse.Namespace) -> int:
    raw = _load(args.input)
    pipeline = _build_pipeline(args)
    fitted, report = pipeline.fit(raw, flavor=args.flavor)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(fitted, fh, indent=2, ensure_ascii=False)
        print(f"wrote {args.out}")
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump(report.to_dict(), fh, indent=2)
        print(f"wrote {args.report}")
    print(report.summary())
    return 2 if report.over_budget else 0


def _demo_messages() -> list[dict[str, Any]]:
    """A synthetic tool-heavy agent run: big repeated search output plus old tool results."""
    rows = [{"id": i, "name": f"item-{i}", "status": "ok", "score": i * 3} for i in range(300)]
    big_json = json.dumps(rows)
    log = "\n".join(f"line {i}: processing step finished without errors" for i in range(1500))
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a careful ops agent."},
        {"role": "user", "content": "Audit the records and report problems."},
    ]
    for n, payload in enumerate([big_json, log, big_json, log, big_json]):
        cid = f"call_{n}"
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": "fetch", "arguments": json.dumps({"n": n})},
                    }
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": cid, "content": payload})
    msgs.append({"role": "user", "content": "Summarize what you found."})
    return msgs


def cmd_demo(args: argparse.Namespace) -> int:
    """Compress a built-in sample so a first run shows a result with no input file."""
    print("ctxfit demo: a synthetic 5-tool-call agent run, squeezed into a 6,000-token budget.\n")
    pipeline = FitPipeline(estimator=args.estimator, budget=Budget(total=6_000), aggressive=True)
    _, report = pipeline.fit(_demo_messages(), flavor="openai")
    print(report.summary())
    print("\nNext: ctxfit analyze your-convo.json   (JSON array of messages; '-' reads stdin)")
    return 0


def cmd_estimate(args: argparse.Namespace) -> int:
    from .estimate import get_estimator

    est = get_estimator(args.estimator)
    text = args.text
    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            text = fh.read()
    print(f"{est.count(text):,} est. tokens [{getattr(est, 'name', '?')}] ({len(text):,} chars)")
    return 0


def _add_common(p: argparse.ArgumentParser, suppress: bool = False) -> None:
    """Shared options. Subparser copies use SUPPRESS so a value given before
    the subcommand is not clobbered by the subparser's default."""

    def d(value: Any) -> Any:
        return argparse.SUPPRESS if suppress else value

    p.add_argument(
        "--budget",
        type=int,
        default=d(128_000),
        help="total context budget in est. tokens (default 128000)",
    )
    p.add_argument(
        "--budgets", default=d(None), help="section overrides, e.g. 'retrieved=0.6,history=0.2'"
    )
    p.add_argument(
        "--estimator",
        default=d("auto"),
        help="'auto' (tiktoken if installed, else heuristic), 'heuristic', 'tiktoken'",
    )
    p.add_argument(
        "--flavor", default=d("auto"), help="'auto', 'openai', 'anthropic', 'langchain', 'generic'"
    )
    p.add_argument(
        "--aggressive",
        action="store_true",
        default=d(False),
        help="enable last-resort drop-oldest-unpinned strategy",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        default=d(False),
        help="raise on surviving budget overflow instead of warning",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ctxfit",
        description="Drop-in context-window optimizer: fit any message list within budget.",
        epilog=(
            "examples:\n"
            "  ctxfit demo                            see it work, no file needed\n"
            "  ctxfit analyze convo.json --budget 128000   breakdown, exit 2 if over budget\n"
            "  ctxfit fit convo.json --out fitted.json     compress to fit"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"ctxfit {__version__}")
    _add_common(p)
    common = argparse.ArgumentParser(add_help=False)
    _add_common(common, suppress=True)

    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser(
        "analyze", parents=[common], help="token breakdown by section; no changes made"
    )
    a.add_argument("input", help="JSON file: array of messages ('-' = stdin)")
    a.add_argument("--format", choices=("table", "json"), default="table")
    a.add_argument("--top", type=int, default=10, help="top-N consumers to list")
    a.add_argument(
        "--by-tool", action="store_true", help="also total est. tokens of tool results per tool"
    )
    a.set_defaults(func=cmd_analyze)

    f = sub.add_parser("fit", parents=[common], help="compress the conversation to fit the budget")
    f.add_argument("input", help="JSON file: array of messages ('-' = stdin)")
    f.add_argument("--out", default=None, help="write fitted messages here (JSON)")
    f.add_argument("--report", default=None, help="write FitReport JSON here")
    f.set_defaults(func=cmd_fit)

    d = sub.add_parser("demo", help="see ctxfit work on a built-in sample (no file needed)")
    d.add_argument("--estimator", default="auto", help="'auto', 'heuristic', 'tiktoken'")
    d.set_defaults(func=cmd_demo)

    e = sub.add_parser("estimate", help="quick token estimate for text")
    e.add_argument("text", nargs="?", default="", help="text to estimate")
    e.add_argument("--file", default=None, help="read text from file instead")
    e.set_defaults(func=cmd_estimate)
    return p


def main(argv: list[str] | None = None) -> int:
    # Windows pipes/redirects default to cp1252, which can't encode the
    # report glyphs or message previews; emit UTF-8 instead of crashing.
    for stream in (sys.stdout, sys.stderr):
        enc = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if enc != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, TypeError, OSError, ImportError, BudgetOverflow, PairingBroken) as exc:
        print(f"ctxfit: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
