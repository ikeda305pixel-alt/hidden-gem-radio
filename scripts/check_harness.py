#!/usr/bin/env python3
"""ハーネス自体の決定論的検査スクリプト（最小版）.

検査項目:
1. AGENTS.md が存在し、200行未満であること
2. AGENTS.md および docs/wiki/ 配下の全 Markdown ファイル内のローカルリンク・ファイルパスにリンク切れが 0 件であること
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

MAX_AGENTS_LINES = 200
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
INLINE_PATH_RE = re.compile(r"`([^`\s]+)`")
EXTERNAL_PREFIXES = ("http://", "https://", "mailto:", "tel:", "data:")
PLACEHOLDER_TOKENS = ("YYYY", "MM", "DD", "<", ">", "*", "{", "}")


def strip_fenced_code(text: str) -> str:
    """フェンスドコードブロックを除外したテキストを返す."""
    lines = []
    in_fence = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            lines.append(line)
    return "\n".join(lines)


def check_markdown_links(repo_root: Path, md_file: Path) -> list[str]:
    """Markdown ファイル内のローカルリンク切れを検査する."""
    errors: list[str] = []
    raw_text = md_file.read_text(encoding="utf-8")
    body = strip_fenced_code(raw_text)

    for match in MD_LINK_RE.finditer(body):
        raw_target = match.group(1).strip()
        if not raw_target or raw_target.startswith("#"):
            continue
        if raw_target.startswith(EXTERNAL_PREFIXES):
            continue
        # タイトル付きリンク [text](path "title") に対応
        target = raw_target.split()[0].strip("<>")
        path_part = target.split("#", 1)[0]
        if not path_part:
            continue
        resolved = (md_file.parent / path_part).resolve()
        if not resolved.exists():
            rel_src = md_file.relative_to(repo_root)
            errors.append(f"[BROKEN LINK] {rel_src}: ({raw_target}) -> {path_part} が存在しません")

    # バッククォート内の明示的なローカルファイルパス（例: docs/wiki/INDEX.md, .agent/memory/）も検査
    for match in INLINE_PATH_RE.finditer(body):
        token = match.group(1)
        if "/" not in token or token.startswith(EXTERNAL_PREFIXES):
            continue
        if token.startswith(("-", "/", "~")) or any(p in token for p in PLACEHOLDER_TOKENS):
            continue
        # 明らかなディレクトリ/ファイルパス（リポジトリ内の既知トップ階層または拡張子あり）を対象
        looks_like_repo_path = (
            token.startswith((".agent/", "docs/", "scripts/", "src/", "tests/"))
            or token.endswith((".md", ".py", ".json", ".yml", ".yaml", ".sh"))
        )
        if not looks_like_repo_path:
            continue
        # コマンド引数やパス断片（例: chore/dreaming-YYYYMMDD 等）は上記で除外済み
        resolved = (repo_root / token).resolve()
        if not resolved.exists():
            rel_src = md_file.relative_to(repo_root)
            errors.append(f"[BROKEN PATH] {rel_src}: `{token}` が存在しません")

    return errors


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    errors: list[str] = []

    agents_path = repo_root / "AGENTS.md"
    if not agents_path.is_file():
        errors.append("[MISSING] AGENTS.md が存在しません")
    else:
        line_count = len(agents_path.read_text(encoding="utf-8").splitlines())
        if line_count >= MAX_AGENTS_LINES:
            errors.append(
                f"[LINE LIMIT] AGENTS.md が {line_count} 行です（上限: {MAX_AGENTS_LINES} 行未満）"
            )
        else:
            print(f"OK: AGENTS.md line count = {line_count} (< {MAX_AGENTS_LINES})")

    targets: list[Path] = []
    if agents_path.is_file():
        targets.append(agents_path)

    wiki_dir = repo_root / "docs" / "wiki"
    if not wiki_dir.is_dir():
        errors.append("[MISSING] docs/wiki/ ディレクトリが存在しません")
    else:
        wiki_files = sorted(wiki_dir.rglob("*.md"))
        if not wiki_files:
            errors.append("[MISSING] docs/wiki/ 配下に Markdown ファイルが存在しません")
        targets.extend(wiki_files)

    for md_file in targets:
        errors.extend(check_markdown_links(repo_root, md_file))

    if errors:
        print("HARNESS CHECK FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"OK: Checked {len(targets)} markdown files, 0 broken links/paths.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
