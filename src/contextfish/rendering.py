"""Render original source and verify complete-file provenance."""
import hashlib
from pathlib import Path
import re

HEADER = "# Contextfish source context\n\nPaths and line ranges refer to the repository. Partial spans are labeled.\n\n"


def render_snippet(snippet):
    text = snippet["text"]
    longest = max((len(s) for s in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    language = "python" if snippet["path"].endswith(".py") else "text"
    partial = " (partial)" if snippet.get("partial") or snippet.get("kind") == "signature" else ""
    symbol = f" — {snippet['qualified_name']}" if snippet.get("qualified_name") else ""
    return (f"## {snippet['path']}:{snippet['start_line']}-{snippet['end_line']}{symbol}{partial}\n\n"
            f"{fence}{language}\n{text}" + ("" if text.endswith("\n") else "\n") + f"{fence}\n\n")


def render(snippets):
    return HEADER + "".join(render_snippet(s) for s in sorted(snippets, key=lambda s: (s["path"], s["start_line"], s["id"])))


def verify_sources(repo, snippets):
    root = Path(repo).resolve()
    checked = {}
    for snippet in snippets:
        path = (root / snippet["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"source path escapes repository: {snippet['path']}")
        if snippet["path"] not in checked:
            try:
                raw = path.read_bytes()
            except OSError as exc:
                raise ValueError(f"stale source: {snippet['path']}: {exc}") from exc
            checked[snippet["path"]] = (hashlib.sha256(raw).hexdigest(), raw.decode("utf-8").splitlines(keepends=True))
        sha, lines = checked[snippet["path"]]
        actual = "".join(lines[snippet["start_line"] - 1:snippet["end_line"]])
        if sha != snippet["sha256"] or actual != snippet["text"]:
            raise ValueError(f"stale source: {snippet['path']}")
