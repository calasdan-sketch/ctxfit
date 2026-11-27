# Changelog

## 0.1.3 - 2026-11-27

- Fix: the CLI now prints a one-line `ctxfit: error:` message instead of a Python traceback
  for a JSON list that is not messages, for `--strict` budget overflow, for a broken
  tool-call pair, and for an output file that cannot be written. Exit code is 1.
- Code style only: ran `ruff format` (the README's development steps already require it).

## 0.1.2 - 2026-11-27

- New: `ctxfit demo` runs on built-in sample data.
- New: `python -m ctxfit` works, and `ctxfit analyze -` reads from stdin.
- Files saved by PowerShell `>` (with a BOM) are now read correctly.
- Error messages now name the file that failed.
