#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
from typing import Any


VAULT_ROOT = pathlib.Path(__file__).resolve().parents[4]
DEFAULT_RUNTIME_ROOT = VAULT_ROOT / ".agents" / "runtime" / "zotero-workflow"
FETCHER_SCRIPT_PATH = VAULT_ROOT / ".agents" / "skills" / "zotero-data-fetcher" / "scripts" / "sync_zotero_mineru.py"
WRITER_SCRIPT_PATH = VAULT_ROOT / ".agents" / "skills" / "zotero-analytical-writer" / "scripts" / "run_writer_handoff.py"


def _load_skill_module(module_name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _timestamp() -> str:
    from datetime import datetime

    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_writer_handoff(fetcher_result: dict[str, Any]) -> dict[str, Any]:
    mineru = fetcher_result.get("mineru") or {}
    return {
        "title": fetcher_result.get("title"),
        "paperDir": fetcher_result.get("paperDir"),
        "metadataDir": fetcher_result.get("metadataDir"),
        "pdfPath": fetcher_result.get("pdfPath"),
        "mineruFullMd": mineru.get("full_md"),
        "parentItemKey": fetcher_result.get("parentItemKey"),
        "attachmentKey": fetcher_result.get("attachmentKey"),
        "year": fetcher_result.get("year"),
        "venue": fetcher_result.get("venue"),
        "venueShort": fetcher_result.get("venueShort"),
        "doi": fetcher_result.get("doi"),
        "authors": fetcher_result.get("authors") or [],
        "zoteroCollections": fetcher_result.get("zoteroCollections") or [],
        "primaryCategory": fetcher_result.get("primaryCategory"),
        "cleanup": fetcher_result.get("cleanup") or [],
    }


def run_direct_read(args: argparse.Namespace) -> dict[str, Any]:
    continue_to_writer = bool(getattr(args, "continue_to_writer", False))
    writer_result_path_arg = getattr(args, "writer_result_path", "")
    runtime_root = pathlib.Path(args.runtime_root) if args.runtime_root else DEFAULT_RUNTIME_ROOT
    run_root = runtime_root / "direct-read" / "runs" / _timestamp()
    fetcher_result_path = pathlib.Path(args.fetcher_result_path) if args.fetcher_result_path else run_root / "fetcher-result.json"

    fetcher_module = _load_skill_module("sync_zotero_mineru", FETCHER_SCRIPT_PATH)
    writer_module = _load_skill_module("run_writer_handoff", WRITER_SCRIPT_PATH) if continue_to_writer else None
    fetcher_args = argparse.Namespace(
        identifier=args.identifier,
        zotero_dir=args.zotero_dir,
        category="",
        year=args.year,
        venue=args.venue,
        venue_short=args.venue_short,
        fallback_mineru=args.fallback_mineru,
        temp_mineru_dir="",
        require_db=False,
        no_cleanup_stale_dirs=False,
        json=False,
    )
    fetcher_result = fetcher_module.sync(fetcher_args)
    _write_json(fetcher_result_path, fetcher_result)
    writer_handoff = _build_writer_handoff(fetcher_result)
    writer_payload = {
        "enabled": False,
        "result": None,
    }
    if continue_to_writer and writer_module is not None:
        writer_args = argparse.Namespace(
            handoff_file="",
            handoff_json="",
            runtime_root=str(runtime_root),
            result_path=writer_result_path_arg,
            handoff=writer_handoff,
            json=False,
        )
        writer_payload = {
            "enabled": True,
            "result": writer_module.run_writer_handoff(writer_args),
        }

    return {
        "kind": "paper-daily/zotero-direct-read-run",
        "runtimeRoot": str(runtime_root),
        "runRoot": str(run_root),
        "fetcherResultPath": str(fetcher_result_path),
        "writerHandoff": writer_handoff,
        "writer": writer_payload,
        "nextStep": "Pass writerHandoff to zotero-analytical-writer to generate the final Chinese reading note." if not continue_to_writer else "Writer was executed from writerHandoff.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run direct deep-reading for a paper that is already in Zotero.")
    parser.add_argument("identifier", help="Zotero parent key, attachment key, itemID, title fragment, or storage hint")
    parser.add_argument("--zotero-dir", default=str(pathlib.Path.home() / "Zotero"))
    parser.add_argument("--year", default="")
    parser.add_argument("--venue", default="")
    parser.add_argument("--venue-short", default="")
    parser.add_argument("--fallback-mineru", action="store_true")
    parser.add_argument("--runtime-root", default=str(DEFAULT_RUNTIME_ROOT))
    parser.add_argument("--fetcher-result-path", default="")
    parser.add_argument("--continue-to-writer", action="store_true")
    parser.add_argument("--writer-result-path", default="")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    try:
        result = run_direct_read(args)
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Fetcher result: {result['fetcherResultPath']}")
        print(f"Writer handoff ready for: {result['writerHandoff']['title']}")
        print(result["nextStep"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
