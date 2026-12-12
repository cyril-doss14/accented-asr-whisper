"""Refresh the README using measured run artifacts."""
import json
import re
from pathlib import Path


def update_section(text, marker, body):
    start, end = (f"<!-- {marker}:{edge} -->" for edge in ("START", "END"))
    if start not in text or end not in text:
        return text
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{start}\n{body.strip()}\n{end}{tail}"


def put_results(markdown, readme=Path("README.md")):
    if not readme.exists():
        return
    metrics = readme.parent / "results" / "metrics.json"
    s = readme.read_text(encoding="utf-8")
    detail = re.sub(r"^### (Results[^\n]*|Decision memo:[^\n]*)\n+", "", markdown.strip())
    detail = re.sub(r"^!\[[^\n]*\]\(results/[^\n]+\)\s*$", "", detail, flags=re.MULTILINE)
    if metrics.exists():
        m = json.loads(metrics.read_text(encoding="utf-8"))
        rows = [("Quick-run test clips" if m.get("is_quick",m["segments"]==80) else "Test clips", f"{m['segments']:,}"), ("Base WER", f"{m['overall_wer']['base']:.1%}"), ("Fine-tuned WER", f"{m['overall_wer']['tuned']:.1%}" if m['overall_wer']['tuned'] is not None else "Pending")]
        table = "| Metric | Value |\n|---|---:|\n" + "\n".join(f"| {key} | {value} |" for key, value in rows)
        s = update_section(s, "KEY", table)
    if metrics.exists():
        scope = ("Bounded quick run. Sample accent counts are shown below. Full Colab results are pending."
                 if m.get("is_quick", m["segments"] == 80)
                 else "EdAcc test-split run. Segments with no transcript or longer than the configured input limit are excluded.")
        detail = scope + "\n\n" + detail
    readme.write_text(update_section(s, "RESULTS", detail), encoding="utf-8")
