#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pathlib
import re
from typing import Any


VAULT_ROOT = pathlib.Path(__file__).resolve().parents[4]
DEFAULT_RUNTIME_ROOT = VAULT_ROOT / ".agents" / "runtime" / "zotero-workflow"


def _timestamp() -> str:
    from datetime import datetime

    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _load_handoff(args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "handoff", None):
        return args.handoff
    if args.handoff_json:
        return json.loads(args.handoff_json)
    if args.handoff_file:
        return json.loads(pathlib.Path(args.handoff_file).read_text(encoding="utf-8"))
    raise RuntimeError("Provide handoff via --handoff-file or --handoff-json")


def _safe_filename(title: str) -> str:
    text = title.replace(":", " ").replace("/", " ").replace("\\", " ")
    text = " ".join(text.split()).strip() or "untitled"
    return text


def _extract_method_name(title: str) -> str:
    head = str(title).split(":", 1)[0].strip()
    if re.fullmatch(r"[A-Za-z0-9._+-]{3,}", head):
        return f"{head}（基于标题自动提取）"
    return ""


def _read_mineru_text(handoff: dict[str, Any]) -> str:
    path = pathlib.Path(str(handoff.get("mineruFullMd") or ""))
    if not path.exists():
        raise RuntimeError(f"mineru full.md not found: {path}")
    return path.read_text(encoding="utf-8", errors="ignore")


def _extract_section(text: str, heading: str) -> str:
    if not text:
        return ""
    pattern = rf"##\s+{re.escape(heading)}\s*(.*?)((\n##\s+)|\Z)"
    match = re.search(pattern, text, flags=re.S)
    if not match:
        return ""
    body = re.sub(r"\s+", " ", match.group(1)).strip()
    return body


def _extract_first_available_section(text: str, headings: list[str]) -> str:
    for heading in headings:
        section = _extract_section(text, heading)
        if section:
            return section
    return ""


def _choose_note_path(paper_dir: pathlib.Path, target_name: str, title: str) -> pathlib.Path:
    target_path = paper_dir / target_name
    if target_path.exists():
        return target_path

    normalized_title = _safe_filename(title)
    candidates = [
        paper_dir / f"{normalized_title}.md",
        paper_dir / f"{str(title).split(':', 1)[0].strip()}.md",
    ]
    for candidate in candidates:
        if candidate.exists():
            candidate.rename(target_path)
            return target_path
    return target_path


def _first_sentence(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""
    parts = re.split(r"(?<=[.!?。！？])\s+", cleaned, maxsplit=1)
    return parts[0].strip()


def _note_filename(handoff: dict[str, Any]) -> str:
    year = str(handoff.get("year") or "unknown-year")
    venue_short = str(handoff.get("venueShort") or "unknown-venue")
    title = _safe_filename(str(handoff.get("title") or "Untitled Paper"))
    method = _safe_filename(_extract_method_name(str(handoff.get("title") or "")))
    if method:
        return f"{year}_{venue_short}_{method}_{title}.md"
    return f"{year}_{venue_short}_{title}.md"


def _build_note_content(handoff: dict[str, Any]) -> str:
    title = str(handoff.get("title") or "Untitled Paper")
    authors = "; ".join(handoff.get("authors") or [])
    collections = handoff.get("zoteroCollections") or []
    collections_yaml = "\n".join(f"  - \"{item}\"" for item in collections) if collections else "  - \"\""
    pdf_name = pathlib.Path(str(handoff.get("pdfPath") or "paper.pdf")).name
    mineru_text = _read_mineru_text(handoff)
    abstract_text = _extract_section(mineru_text, "Abstract") or "待根据 `metadata/mineru/full.md` 与 PDF 原文补全。"
    method_text = _extract_first_available_section(mineru_text, ["3 Methods and Experiments", "Methods"]) or "待补充。"
    data_text = _extract_first_available_section(mineru_text, ["3.6 Datasets and splits", "Datasets and splits", "Datasets", "Data"]) or "待补充。"
    result_text = _extract_first_available_section(mineru_text, ["4 Results", "Results"]) or "待补充。"
    conclusion_text = _extract_first_available_section(mineru_text, ["5 Conclusion", "Conclusion"]) or "待补充。"
    one_liner = _first_sentence(abstract_text) or "待根据 `metadata/mineru/full.md` 与 PDF 原文补全。"
    method_name = _extract_method_name(title) or "待补充"
    return f'''---
title: "{title}"
aliases: []
tags:
  - literature-note
  - reading-note
created: "{_timestamp()[:10]}"
updated: "{_timestamp()[:10]}"
source: "{handoff.get("venue") or ""}"
venue_short: "{handoff.get("venueShort") or ""}"
author: "{authors}"
year: "{handoff.get("year") or ""}"
theme: "{method_name}"
study_area: "待从原文补充"
data_source: "待从原文补充"
methodology: "{method_name}"
core_variable: "待从原文补充"
key_finding: "{one_liner}"
relevance: "待补充"
zotero_key: "{handoff.get("parentItemKey") or ""}"
attachment_key: "{handoff.get("attachmentKey") or ""}"
doi: "{handoff.get("doi") or ""}"
category: "{handoff.get("primaryCategory") or ""}"
zotero_collections:
{collections_yaml}
mineru_full_md: "metadata/mineru/full.md"
local_attachment: "{pdf_name}"
status: "drafted"
---

# {title}

## 基本信息

- **作者**：{authors}
- **年份**：{handoff.get("year") or ""}
- **来源**：{handoff.get("venue") or ""}
- **Zotero**：[条目](zotero://select/library/items/{handoff.get("parentItemKey") or ""}) / [PDF](zotero://open-pdf/library/items/{handoff.get("attachmentKey") or ""})
- **本地材料**：[[{pdf_name}]] / [[metadata/mineru/full.md]]

## 一句话摘要

> {one_liner}

## 摘要重构

{abstract_text}

## 研究对象

待结合原文进一步补充。

## 研究方法

### 方法概述

- **方法名**：{method_name}
- **方法线索**：{method_text}

## 核心公式/机制

待从 `metadata/mineru/full.md` 与 PDF 公式区补充。

## 数据来源

{data_text}

## 实验设计与结果

{result_text}

## 研究结论

{conclusion_text}

## 我的判断

待补充。

## 可追问问题

- 待补充。
'''


def run_writer_handoff(args: argparse.Namespace) -> dict[str, Any]:
    handoff = _load_handoff(args)
    runtime_root = pathlib.Path(args.runtime_root) if args.runtime_root else DEFAULT_RUNTIME_ROOT
    paper_dir = pathlib.Path(str(handoff["paperDir"]))
    paper_dir.mkdir(parents=True, exist_ok=True)
    note_path = _choose_note_path(paper_dir, _note_filename(handoff), str(handoff.get("title") or "Untitled Paper"))
    note_path.write_text(_build_note_content(handoff), encoding="utf-8")

    result_path = pathlib.Path(args.result_path) if args.result_path else runtime_root / "writer" / "runs" / _timestamp() / "writer-result.json"
    result = {
        "kind": "paper-daily/zotero-writer-run",
        "runtimeRoot": str(runtime_root),
        "notePath": str(note_path),
        "resultPath": str(result_path),
        "noteStatus": "drafted",
        "title": handoff.get("title"),
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Consume writerHandoff and create a draft Chinese reading note scaffold.")
    parser.add_argument("--handoff-file", default="")
    parser.add_argument("--handoff-json", default="")
    parser.add_argument("--runtime-root", default=str(DEFAULT_RUNTIME_ROOT))
    parser.add_argument("--result-path", default="")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    try:
        result = run_writer_handoff(args)
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Draft note created: {result['notePath']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
