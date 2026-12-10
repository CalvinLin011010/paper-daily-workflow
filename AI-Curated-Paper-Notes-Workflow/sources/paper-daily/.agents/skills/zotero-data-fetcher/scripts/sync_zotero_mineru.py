#!/usr/bin/env python3
"""Sync llm-for-zotero MinerU cache into the paper-daily vault.

The script is intentionally deterministic:
- identify Zotero items by title, parent item key, attachment key, attachment
  internal itemID, or storage key;
- prefer llm-for-zotero's existing MinerU cache;
- optionally fall back to this vault's MinerU MCP bridge when no cache exists;
- copy full.md, images, manifest/model/layout JSON files, source PDF, and a
  provenance ledger into one stable paper directory.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import re
import shutil
import sqlite3
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any


VAULT_ROOT = pathlib.Path(__file__).resolve().parents[4]
DEFAULT_ZOTERO_DIR = pathlib.Path.home() / "Zotero"
MINERU_MCP = VAULT_ROOT / ".agents" / "mcp" / "mineru_mcp_server.py"


@dataclass
class Attachment:
    item_id: int | None = None
    key: str | None = None
    parent_item_id: int | None = None
    parent_key: str | None = None
    path: str | None = None
    title: str | None = None
    parent_title: str | None = None
    year: str | None = None
    venue: str | None = None
    doi: str | None = None
    creators: list[str] = field(default_factory=list)
    collections: list[str] = field(default_factory=list)


def _norm(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip().casefold()


def _slug(text: str, *, max_len: int = 140) -> str:
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.rstrip(". ")
    return text[:max_len].rstrip(". ") or "Untitled Paper"


def _venue_short(venue: str | None) -> str:
    if not venue:
        return "unknown-venue"
    value = venue.casefold()
    patterns = [
        (r"\bsigkdd\b|knowledge discovery and data mining|\bkdd\b", "KDD"),
        (r"\bsigir\b", "SIGIR"),
        (r"\brecsys\b|recommender systems", "RecSys"),
        (r"\bwsdm\b|web search and data mining", "WSDM"),
        (r"\bcikm\b|information and knowledge management", "CIKM"),
        (r"\bwww\b|the web conference|world wide web", "WWW"),
        (r"\bneurips\b|\bnips\b|neural information processing systems", "NeurIPS"),
        (r"\bicml\b|machine learning", "ICML"),
        (r"\biclr\b|learning representations", "ICLR"),
        (r"\baaai\b", "AAAI"),
        (r"\bijcai\b", "IJCAI"),
        (r"\bacl\b|association for computational linguistics", "ACL"),
        (r"\bemnlp\b", "EMNLP"),
        (r"\bnaacl\b", "NAACL"),
        (r"\bcoling\b", "COLING"),
        (r"\bcvpr\b|computer vision and pattern recognition", "CVPR"),
        (r"\biccv\b|international conference on computer vision", "ICCV"),
        (r"\beccv\b|european conference on computer vision", "ECCV"),
        (r"\bicdm\b|data mining", "ICDM"),
        (r"\bsdm\b", "SDM"),
        (r"\bsigmod\b", "SIGMOD"),
        (r"\bvldb\b", "VLDB"),
        (r"\bicde\b", "ICDE"),
        (r"\btkde\b", "TKDE"),
        (r"\btois\b", "TOIS"),
        (r"\btkdd\b", "TKDD"),
        (r"\barxiv\b", "arXiv"),
    ]
    for pattern, short in patterns:
        if re.search(pattern, value):
            return short
    cleaned = re.sub(r"^proceedings of (the )?", "", venue, flags=re.I)
    cleaned = re.sub(r"\b\d+(st|nd|rd|th)\b", "", cleaned, flags=re.I)
    words = re.findall(r"[A-Za-z][A-Za-z0-9&+-]*", cleaned)
    if not words:
        return "unknown-venue"
    stop = {"the", "of", "on", "and", "for", "in", "international", "conference", "symposium", "workshop", "proceedings"}
    acronym_words = [w for w in words if w.casefold() not in stop]
    if len(acronym_words) == 1:
        return acronym_words[0][:24]
    acronym = "".join(w[0].upper() for w in acronym_words[:6])
    return acronym or "unknown-venue"


def _safe_rel(path: pathlib.Path, root: pathlib.Path) -> pathlib.Path:
    resolved = path.resolve()
    root_resolved = root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise RuntimeError(f"Refusing to write outside vault: {resolved}") from exc
    return resolved


def _connect(zotero_dir: pathlib.Path) -> sqlite3.Connection:
    db = zotero_dir / "zotero.sqlite"
    if not db.exists():
        raise RuntimeError(f"zotero.sqlite not found: {db}")
    uri = f"file:{db.as_posix()}?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    return con


def _field_map(con: sqlite3.Connection, item_ids: list[int]) -> dict[int, dict[str, str]]:
    if not item_ids:
        return {}
    placeholders = ",".join("?" for _ in item_ids)
    query = f"""
        SELECT d.itemID, f.fieldName, v.value
        FROM itemData d
        JOIN fields f ON f.fieldID = d.fieldID
        JOIN itemDataValues v ON v.valueID = d.valueID
        WHERE d.itemID IN ({placeholders})
    """
    fields: dict[int, dict[str, str]] = {item_id: {} for item_id in item_ids}
    for row in con.execute(query, item_ids):
        fields.setdefault(row["itemID"], {})[row["fieldName"]] = row["value"]
    return fields


def _creators(con: sqlite3.Connection, item_id: int | None) -> list[str]:
    if item_id is None:
        return []
    query = """
        SELECT c.firstName, c.lastName
        FROM itemCreators ic
        JOIN creators c ON c.creatorID = ic.creatorID
        WHERE ic.itemID = ?
        ORDER BY ic.orderIndex
    """
    names = []
    for row in con.execute(query, (item_id,)):
        name = " ".join(part for part in (row["firstName"], row["lastName"]) if part)
        if name:
            names.append(name)
    return names


def _collections(con: sqlite3.Connection, item_id: int | None) -> list[str]:
    if item_id is None:
        return []
    query = """
        WITH RECURSIVE path(collectionID, collectionName, parentCollectionID, path) AS (
            SELECT c.collectionID, c.collectionName, c.parentCollectionID, c.collectionName
            FROM collections c
            WHERE c.collectionID IN (SELECT collectionID FROM collectionItems WHERE itemID = ?)
            UNION ALL
            SELECT p.collectionID, p.collectionName, p.parentCollectionID,
                   p.collectionName || ' -> ' || path.path
            FROM collections p
            JOIN path ON path.parentCollectionID = p.collectionID
        )
        SELECT path FROM path WHERE parentCollectionID IS NULL ORDER BY path
    """
    return [row["path"] for row in con.execute(query, (item_id,))]


def _year(date_value: str | None) -> str:
    if not date_value:
        return "unknown-year"
    match = re.search(r"(19|20)\d{2}", date_value)
    return match.group(0) if match else "unknown-year"


def _attachment_pdf(zotero_dir: pathlib.Path, attachment: Attachment) -> pathlib.Path | None:
    if not attachment.key:
        return None
    storage_dir = zotero_dir / "storage" / attachment.key
    if not storage_dir.exists():
        return None
    if attachment.path and attachment.path.startswith("storage:"):
        candidate = storage_dir / attachment.path.split(":", 1)[1]
        if candidate.exists():
            return candidate
    pdfs = sorted(storage_dir.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
    return pdfs[0] if pdfs else None


def _load_mineru_sources(zotero_dir: pathlib.Path) -> list[dict[str, Any]]:
    root = zotero_dir / "llm-for-zotero-mineru"
    if not root.exists():
        return []
    records = []
    for source_path in root.glob("*_source.json"):
        # Kept for backwards compatibility; current plugin uses */_llm_source.json.
        pass
    for source_path in root.glob("*/_llm_source.json"):
        try:
            data = json.loads(source_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        data["_cacheDir"] = str(source_path.parent)
        records.append(data)
    return records


def _find_cache(
    sources: list[dict[str, Any]],
    *,
    attachment: Attachment | None,
    query: str,
) -> pathlib.Path | None:
    query_norm = _norm(query)
    if attachment:
        exact_ids = {
            str(attachment.item_id or ""),
            str(attachment.key or ""),
            str(attachment.parent_key or ""),
        }
        for data in sources:
            cache_dir = pathlib.Path(data["_cacheDir"])
            source_ids = {
                str(data.get("attachmentId", "")),
                str(data.get("attachmentKey", "")),
                str(data.get("parentItemKey", "")),
            }
            if exact_ids & source_ids:
                return cache_dir

    for data in sources:
        cache_dir = pathlib.Path(data["_cacheDir"])
        tests = {
            str(data.get("attachmentId", "")),
            str(data.get("attachmentKey", "")),
            str(data.get("parentItemKey", "")),
            _norm(data.get("sourceFilename")),
        }
        if query in tests or query_norm in tests:
            return cache_dir
    return None


def _find_attachment(con: sqlite3.Connection, identifier: str) -> Attachment | None:
    ident_norm = _norm(identifier)
    candidates: list[Attachment] = []

    query = """
        SELECT a.itemID, i.key, a.parentItemID, p.key AS parentKey, a.path
        FROM itemAttachments a
        JOIN items i ON i.itemID = a.itemID
        LEFT JOIN items p ON p.itemID = a.parentItemID
        WHERE i.key = ? OR p.key = ? OR a.itemID = ?
    """
    item_id = int(identifier) if identifier.isdigit() else -1
    for row in con.execute(query, (identifier, identifier, item_id)):
        candidates.append(
            Attachment(
                item_id=row["itemID"],
                key=row["key"],
                parent_item_id=row["parentItemID"],
                parent_key=row["parentKey"],
                path=row["path"],
            )
        )

    if not candidates:
        query = """
            SELECT a.itemID, i.key, a.parentItemID, p.key AS parentKey, a.path
            FROM itemAttachments a
            JOIN items i ON i.itemID = a.itemID
            LEFT JOIN items p ON p.itemID = a.parentItemID
            LEFT JOIN itemData d ON d.itemID = COALESCE(a.parentItemID, a.itemID)
            LEFT JOIN fields f ON f.fieldID = d.fieldID AND f.fieldName = 'title'
            LEFT JOIN itemDataValues v ON v.valueID = d.valueID
        """
        for row in con.execute(query):
            att = Attachment(
                item_id=row["itemID"],
                key=row["key"],
                parent_item_id=row["parentItemID"],
                parent_key=row["parentKey"],
                path=row["path"],
            )
            candidates.append(att)

    ids = sorted({x for c in candidates for x in (c.item_id, c.parent_item_id) if x is not None})
    fields = _field_map(con, ids)
    enriched: list[Attachment] = []
    for c in candidates:
        att_fields = fields.get(c.item_id or -1, {})
        parent_fields = fields.get(c.parent_item_id or -1, {})
        c.title = att_fields.get("title")
        c.parent_title = parent_fields.get("title") or c.title
        c.year = _year(parent_fields.get("date") or c.title or c.parent_title)
        c.venue = (
            parent_fields.get("conferenceName")
            or parent_fields.get("proceedingsTitle")
            or parent_fields.get("publicationTitle")
            or parent_fields.get("publisher")
            or ""
        )
        c.doi = parent_fields.get("DOI") or ""
        c.creators = _creators(con, c.parent_item_id)
        c.collections = _collections(con, c.parent_item_id)
        enriched.append(c)

    exact = [
        c
        for c in enriched
        if identifier
        in {
            str(c.item_id or ""),
            str(c.key or ""),
            str(c.parent_key or ""),
        }
    ]
    if exact:
        return exact[0]

    title_matches = [
        c
        for c in enriched
        if ident_norm
        and (ident_norm in _norm(c.parent_title) or ident_norm in _norm(c.title))
    ]
    if not title_matches:
        return None
    title_matches.sort(key=lambda c: (len(c.parent_title or ""), c.item_id or 0))
    return title_matches[0]


def _select_primary_category(attachment: Attachment, fallback: str) -> str:
    if fallback:
        return _slug(fallback, max_len=80)
    if attachment.collections:
        # Use the leaf collection as the stable physical folder.
        leaf = attachment.collections[0].split(" -> ")[-1].strip()
        leaf = re.sub(r"^\d+(\.\d+)*\s*", "", leaf)
        return _slug(leaf, max_len=80)
    return "03-未分类"


def _paper_dir_name(attachment: Attachment, venue_short_override: str = "") -> str:
    title = attachment.parent_title or attachment.title or "Untitled Paper"
    year = attachment.year or "unknown-year"
    venue_short = venue_short_override or _venue_short(attachment.venue)
    title = _slug(title, max_len=150)
    return _slug(f"{year}_{venue_short}_{title}", max_len=190)


def _copytree_contents(src: pathlib.Path, dst: pathlib.Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def _copy_cache(cache_dir: pathlib.Path, metadata_dir: pathlib.Path) -> dict[str, Any]:
    if not cache_dir.exists():
        raise RuntimeError(f"MinerU cache does not exist: {cache_dir}")
    full_md = cache_dir / "full.md"
    if not full_md.exists():
        nested = list(cache_dir.rglob("full.md"))
        if not nested:
            raise RuntimeError(f"full.md not found in MinerU cache: {cache_dir}")
        cache_dir = nested[0].parent
        full_md = nested[0]

    mineru_dir = metadata_dir / "mineru"
    _copytree_contents(cache_dir, mineru_dir)
    return {
        "mineru_dir": str(mineru_dir),
        "full_md": str(mineru_dir / "full.md"),
        "image_count": len(list((mineru_dir / "images").glob("*"))) if (mineru_dir / "images").exists() else 0,
    }


def _run_mineru_fallback(pdf_path: pathlib.Path, output_dir: pathlib.Path) -> pathlib.Path:
    if not MINERU_MCP.exists():
        raise RuntimeError(f"MinerU MCP bridge not found: {MINERU_MCP}")
    if not os.environ.get("MINERU_API_TOKEN"):
        raise RuntimeError("MINERU_API_TOKEN is not set; cannot run MinerU fallback.")
    proc = subprocess.run(
        [
            sys.executable,
            str(MINERU_MCP),
        ],
        input=(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "parse_pdf_to_markdown",
                        "arguments": {
                            "pdf_path": str(pdf_path),
                            "output_dir": str(output_dir),
                            "model_version": "vlm",
                            "language": "en",
                            "is_ocr": False,
                            "enable_formula": True,
                            "enable_table": True,
                        },
                    },
                },
                ensure_ascii=True,
            )
            + "\n"
        ),
        text=True,
        capture_output=True,
        check=False,
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"MinerU fallback failed: {proc.stderr or proc.stdout}")
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("MinerU fallback returned no MCP response.")
    response = json.loads(lines[-1])
    if "error" in response:
        raise RuntimeError(f"MinerU fallback error: {response['error']}")
    text = response["result"]["content"][0]["text"]
    result = json.loads(text)
    return pathlib.Path(result["markdown_path"]).parent


def _portable_source_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return metadata safe to store in the vault without machine-local paths."""
    portable = json.loads(json.dumps(record))
    for key in ("zoteroDir", "storageDir", "mineruCacheDir"):
        portable.pop(key, None)

    vault_root = VAULT_ROOT.resolve()

    def relative_vault_path(value: Any) -> str | None:
        if not value:
            return None
        try:
            return pathlib.Path(str(value)).resolve().relative_to(vault_root).as_posix()
        except (OSError, ValueError):
            return None

    for key in ("paperDir", "metadataDir", "pdfPath"):
        value = relative_vault_path(portable.get(key))
        if value is None:
            portable.pop(key, None)
        else:
            portable[key] = value

    mineru = portable.get("mineru")
    if isinstance(mineru, dict):
        for key in ("mineru_dir", "full_md"):
            value = relative_vault_path(mineru.get(key))
            if value is None:
                mineru.pop(key, None)
            else:
                mineru[key] = value
    return portable

def _same_zotero_item(old_record: dict[str, Any], new_record: dict[str, Any]) -> bool:
    keys = ("parentItemKey", "attachmentKey", "attachmentId")
    return any(old_record.get(key) and old_record.get(key) == new_record.get(key) for key in keys)


def _is_stale_unknown_dir(path: pathlib.Path) -> bool:
    return "unknown-year" in path.name or "unknown-venue" in path.name


def _only_generated_fetcher_artifacts(path: pathlib.Path) -> tuple[bool, str]:
    for item in path.iterdir():
        if item.name == "metadata" and item.is_dir():
            continue
        if item.is_file() and item.suffix.casefold() == ".pdf":
            continue
        return False, f"unexpected top-level artifact: {item.name}"

    markdown_files = [
        p for p in path.rglob("*.md")
        if "metadata" not in {part.casefold() for part in p.relative_to(path).parts}
    ]
    if markdown_files:
        return False, f"contains note markdown: {markdown_files[0].relative_to(path)}"
    return True, "ok"


def _cleanup_stale_duplicate_dirs(
    *,
    category_dir: pathlib.Path,
    paper_dir: pathlib.Path,
    source_record: dict[str, Any],
    enabled: bool,
) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    if not enabled or not category_dir.exists():
        return results

    current = paper_dir.resolve()
    for candidate in category_dir.iterdir():
        if not candidate.is_dir():
            continue
        if candidate.resolve() == current:
            continue
        if not _is_stale_unknown_dir(candidate):
            continue

        record_path = candidate / "metadata" / "zotero_source.json"
        if not record_path.exists():
            continue
        try:
            old_record = json.loads(record_path.read_text(encoding="utf-8"))
        except Exception as exc:
            results.append({"path": str(candidate), "status": "skipped", "reason": f"invalid zotero_source.json: {exc}"})
            continue
        if not _same_zotero_item(old_record, source_record):
            continue

        ok, reason = _only_generated_fetcher_artifacts(candidate)
        if not ok:
            results.append({"path": str(candidate), "status": "skipped", "reason": reason})
            continue

        target = _safe_rel(candidate, VAULT_ROOT)
        shutil.rmtree(target)
        results.append({"path": str(target), "status": "deleted", "reason": "same Zotero item and only generated fetcher artifacts"})
    return results


def sync(args: argparse.Namespace) -> dict[str, Any]:
    zotero_dir = pathlib.Path(args.zotero_dir)
    title_override = getattr(args, "title", "")
    identifier = args.identifier.rstrip("\\/")
    storage_match = re.search(r"(?:^|[\\/])storage[\\/]([A-Z0-9]{8})(?:$|[\\/])", identifier, re.I)
    if storage_match:
        identifier = storage_match.group(1)
    sources = _load_mineru_sources(zotero_dir)

    attachment = None
    try:
        with _connect(zotero_dir) as con:
            attachment = _find_attachment(con, identifier)
    except sqlite3.Error as exc:
        if args.require_db:
            raise RuntimeError(f"Could not read Zotero database: {exc}") from exc

    cache_dir = _find_cache(sources, attachment=attachment, query=identifier)
    if attachment is None and cache_dir is not None:
        source = json.loads((cache_dir / "_llm_source.json").read_text(encoding="utf-8"))
        attachment = Attachment(
            item_id=source.get("attachmentId"),
            key=source.get("attachmentKey"),
            parent_key=source.get("parentItemKey"),
            title=source.get("sourceFilename"),
            parent_title=source.get("sourceFilename"),
            year=args.year or "unknown-year",
        )
    if attachment is None:
        raise RuntimeError(f"Could not resolve Zotero attachment for: {identifier}")
    if args.year:
        attachment.year = args.year
    if args.venue:
        attachment.venue = args.venue
    if title_override:
        attachment.parent_title = title_override

    pdf_path = _attachment_pdf(zotero_dir, attachment)
    if cache_dir is None:
        if not args.fallback_mineru:
            raise RuntimeError(
                "No llm-for-zotero MinerU cache found. Run Zotero plugin parsing first, "
                "or pass --fallback-mineru to use the vault MinerU MCP/API bridge."
            )
        if pdf_path is None:
            raise RuntimeError("Cannot run MinerU fallback because source PDF was not found.")
        cache_dir = _run_mineru_fallback(pdf_path, pathlib.Path(args.temp_mineru_dir))

    category = _select_primary_category(attachment, args.category)
    paper_dir = VAULT_ROOT / category / _paper_dir_name(attachment, args.venue_short)
    paper_dir = _safe_rel(paper_dir, VAULT_ROOT)
    metadata_dir = paper_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)

    copied = _copy_cache(cache_dir, metadata_dir)
    copied_pdf = None
    if pdf_path and pdf_path.exists():
        pdf_target = paper_dir / _slug(pdf_path.name, max_len=180)
        shutil.copy2(pdf_path, pdf_target)
        copied_pdf = str(pdf_target)

    source_record = {
        "kind": "paper-daily/zotero-mineru-sync",
        "syncedAt": dt.datetime.now().isoformat(timespec="seconds"),
        "identifier": identifier,
        "zoteroDir": str(zotero_dir),
        "parentItemKey": attachment.parent_key,
        "attachmentKey": attachment.key,
        "attachmentId": attachment.item_id,
        "storageDir": str(zotero_dir / "storage" / attachment.key) if attachment.key else None,
        "mineruCacheDir": str(cache_dir),
        "paperDir": str(paper_dir),
        "metadataDir": str(metadata_dir),
        "pdfPath": copied_pdf,
        "title": attachment.parent_title,
        "year": attachment.year,
        "venue": attachment.venue,
        "venueShort": args.venue_short or _venue_short(attachment.venue),
        "doi": attachment.doi,
        "authors": attachment.creators,
        "zoteroCollections": attachment.collections,
        "primaryCategory": category,
        "classificationPolicy": "physical folder uses one primary category; multi-collection Zotero paths are stored as metadata/tags",
        "mineru": copied,
    }
    source_record["cleanup"] = _cleanup_stale_duplicate_dirs(
        category_dir=paper_dir.parent,
        paper_dir=paper_dir,
        source_record=source_record,
        enabled=not args.no_cleanup_stale_dirs,
    )
    (metadata_dir / "zotero_source.json").write_text(
        json.dumps(_portable_source_record(source_record), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return source_record


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync Zotero llm-for-zotero MinerU cache to paper-daily.")
    parser.add_argument("identifier", help="Title, parent item key, attachment key, attachment itemID, or storage key.")
    parser.add_argument("--zotero-dir", default=str(DEFAULT_ZOTERO_DIR))
    parser.add_argument("--category", default="", help="Override primary physical category folder.")
    parser.add_argument("--title", default="", help="Override the paper title used in the paper directory and source metadata.")
    parser.add_argument("--year", default="", help="Year fallback when DB metadata is unavailable.")
    parser.add_argument("--venue", default="", help="Override full venue name.")
    parser.add_argument("--venue-short", default="", help="Override short venue name used in paper directory, e.g. KDD.")
    parser.add_argument("--fallback-mineru", action="store_true", help="Use vault MinerU MCP/API bridge if plugin cache is missing.")
    parser.add_argument("--temp-mineru-dir", default=str(VAULT_ROOT / ".mineru_cache" / "zotero-fallback"))
    parser.add_argument("--require-db", action="store_true", help="Fail if Zotero database cannot be read.")
    parser.add_argument("--no-cleanup-stale-dirs", action="store_true", help="Do not delete stale unknown-year/unknown-venue duplicate folders.")
    parser.add_argument("--json", action="store_true", help="Print JSON only.")
    args = parser.parse_args()

    try:
        result = sync(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Synced: {result['title']}")
        print(f"Paper dir: {result['paperDir']}")
        print(f"MinerU full.md: {result['mineru']['full_md']}")
        print(f"Images: {result['mineru']['image_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

