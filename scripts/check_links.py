"""Fail if a relative link or image in a Markdown file points to a file that does not exist."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
SKIP_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "dist",
    "coverage",
    "playwright-report",
    "test-results",
    "data",
    "runs",
}


def main() -> int:
    bad: list[str] = []
    for md in ROOT.rglob("*.md"):
        if SKIP_DIRS & set(md.relative_to(ROOT).parts):
            continue
        in_fence = False
        for n, line in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("```"):
                in_fence = not in_fence
            if in_fence:
                continue
            for target in LINK.findall(line):
                if re.match(r"^(https?:|mailto:|#)", target):
                    continue
                path = unquote(target.split("#")[0])
                if path and not (md.parent / path).resolve().exists():
                    bad.append(f"{md.relative_to(ROOT)}:{n}: broken link -> {target}")
    print("\n".join(bad) or "all relative links resolve")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
