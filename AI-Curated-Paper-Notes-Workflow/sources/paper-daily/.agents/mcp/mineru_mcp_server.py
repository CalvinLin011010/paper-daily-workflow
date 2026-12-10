#!/usr/bin/env python3
"""Minimal MCP stdio server for MinerU PDF-to-Markdown parsing.

This server intentionally uses only the Python standard library so it can be
started directly by Trae without installing extra packages.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from typing import Any


if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

API_BASE = "https://mineru.net"
DEFAULT_CACHE_DIR = pathlib.Path(".mineru_cache")
POLL_STATES = {"waiting-file", "pending", "running", "converting"}


class MinerUError(RuntimeError):
    pass


def _json_response(request_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _json_error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    }


def _send(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message, ensure_ascii=True) + "\n")
    sys.stdout.flush()


def _read_messages() -> Any:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        yield json.loads(line)


def _token() -> str:
    token = os.environ.get("MINERU_API_TOKEN", "").strip()
    if not token:
        raise MinerUError("MINERU_API_TOKEN is not set in this process.")
    return token


def _request_json(
    method: str,
    url: str,
    *,
    token: str | None = None,
    payload: dict[str, Any] | None = None,
    timeout: int = 60,
) -> dict[str, Any]:
    headers = {"Accept": "*/*"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise MinerUError(f"HTTP {exc.code} from MinerU: {body}") from exc
    except urllib.error.URLError as exc:
        raise MinerUError(f"Could not reach MinerU: {exc}") from exc

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise MinerUError(f"MinerU returned non-JSON response: {raw[:500]}") from exc

    if parsed.get("code") != 0:
        raise MinerUError(f"MinerU API error: {parsed.get('msg', parsed)}")
    return parsed


def _put_file(upload_url: str, file_path: pathlib.Path, timeout: int = 300) -> None:
    parsed = urllib.parse.urlsplit(upload_url)
    if parsed.scheme != "https":
        raise MinerUError(f"Expected HTTPS upload URL, got: {parsed.scheme}")

    body = file_path.read_bytes()
    path = urllib.parse.urlunsplit(("", "", parsed.path, parsed.query, ""))
    connection = http.client.HTTPSConnection(parsed.netloc, timeout=timeout)
    try:
        # Do not send Content-Type. MinerU's signed OSS URL is sensitive to it,
        # and urllib would otherwise add application/x-www-form-urlencoded.
        connection.request("PUT", path, body=body, headers={"Content-Length": str(len(body))})
        response = connection.getresponse()
        response_body = response.read().decode("utf-8", errors="replace")
        if response.status not in (200, 201, 204):
            raise MinerUError(f"Upload failed with HTTP {response.status}: {response_body}")
    except OSError as exc:
        raise MinerUError(f"Upload failed: {exc}") from exc
    finally:
        connection.close()


def _download(url: str, output_path: pathlib.Path, timeout: int = 300) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                output_path.write_bytes(response.read())
            return
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            last_error = MinerUError(f"Download failed with HTTP {exc.code}: {body}")
        except urllib.error.URLError as exc:
            last_error = MinerUError(f"Download failed: {exc}")
        if attempt < 3:
            time.sleep(2**attempt)
    raise last_error or MinerUError("Download failed.")


def _safe_data_id(file_path: pathlib.Path) -> str:
    stem = file_path.stem
    cleaned = "".join(ch if ch.isalnum() or ch in "_.-" else "_" for ch in stem)
    return cleaned[:120] or "document"


def _extract_full_markdown(zip_path: pathlib.Path, output_dir: pathlib.Path) -> pathlib.Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(output_dir)
    candidates = sorted(output_dir.rglob("full.md"))
    if not candidates:
        raise MinerUError(f"full.md was not found in {zip_path}.")
    return candidates[0]


def parse_pdf_to_markdown(
    *,
    pdf_path: str,
    output_dir: str | None = None,
    model_version: str = "vlm",
    language: str = "en",
    is_ocr: bool = False,
    enable_formula: bool = True,
    enable_table: bool = True,
    page_ranges: str | None = None,
    timeout_seconds: int = 1800,
    poll_interval_seconds: int = 10,
) -> dict[str, Any]:
    token = _token()
    source = pathlib.Path(pdf_path).expanduser().resolve()
    if not source.exists():
        raise MinerUError(f"PDF file does not exist: {source}")
    if source.suffix.lower() != ".pdf":
        raise MinerUError(f"Expected a .pdf file, got: {source.name}")

    root = pathlib.Path(output_dir).expanduser() if output_dir else DEFAULT_CACHE_DIR / source.stem
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    file_spec: dict[str, Any] = {
        "name": source.name,
        "data_id": _safe_data_id(source),
        "is_ocr": bool(is_ocr),
    }
    if page_ranges:
        file_spec["page_ranges"] = page_ranges

    apply_payload = {
        "files": [file_spec],
        "model_version": model_version,
        "language": language,
        "enable_formula": bool(enable_formula),
        "enable_table": bool(enable_table),
    }
    apply_result = _request_json(
        "POST",
        f"{API_BASE}/api/v4/file-urls/batch",
        token=token,
        payload=apply_payload,
    )
    batch_id = apply_result["data"]["batch_id"]
    upload_url = apply_result["data"]["file_urls"][0]

    _put_file(upload_url, source)

    deadline = time.time() + timeout_seconds
    latest_result: dict[str, Any] | None = None
    while time.time() < deadline:
        result = _request_json(
            "GET",
            f"{API_BASE}/api/v4/extract-results/batch/{batch_id}",
            token=token,
        )
        extract_results = result.get("data", {}).get("extract_result", [])
        latest_result = extract_results[0] if extract_results else {}
        state = latest_result.get("state")
        if state == "done":
            break
        if state == "failed":
            raise MinerUError(latest_result.get("err_msg") or "MinerU parsing failed.")
        if state not in POLL_STATES:
            # The file may take a short moment to appear after PUT upload.
            state = state or "unknown"
        time.sleep(poll_interval_seconds)
    else:
        raise MinerUError(f"Timed out waiting for MinerU batch {batch_id}.")

    if not latest_result or not latest_result.get("full_zip_url"):
        raise MinerUError(f"MinerU finished without full_zip_url: {latest_result}")

    zip_path = root / "mineru_result.zip"
    _download(latest_result["full_zip_url"], zip_path)
    markdown_path = _extract_full_markdown(zip_path, root / "extracted")

    return {
        "batch_id": batch_id,
        "state": latest_result.get("state"),
        "pdf_path": str(source),
        "output_dir": str(root),
        "zip_path": str(zip_path),
        "markdown_path": str(markdown_path),
        "full_zip_url": latest_result["full_zip_url"],
    }


def _tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": "parse_pdf_to_markdown",
            "description": "Upload a local PDF to MinerU precise parsing API and save the returned full.md locally.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "pdf_path": {
                        "type": "string",
                        "description": "Absolute or workspace-relative path to the local PDF.",
                    },
                    "output_dir": {
                        "type": "string",
                        "description": "Directory for MinerU zip and extracted full.md. Defaults to .mineru_cache/<pdf-stem>.",
                    },
                    "model_version": {
                        "type": "string",
                        "enum": ["vlm", "pipeline"],
                        "default": "vlm",
                    },
                    "language": {
                        "type": "string",
                        "default": "en",
                        "description": "MinerU language code. Use en for English papers, ch for Chinese documents.",
                    },
                    "is_ocr": {"type": "boolean", "default": False},
                    "enable_formula": {"type": "boolean", "default": True},
                    "enable_table": {"type": "boolean", "default": True},
                    "page_ranges": {
                        "type": "string",
                        "description": "Optional page range, e.g. 1-20 or 2,4-6.",
                    },
                    "timeout_seconds": {"type": "integer", "default": 1800},
                    "poll_interval_seconds": {"type": "integer", "default": 10},
                },
                "required": ["pdf_path"],
                "additionalProperties": False,
            },
        }
    ]


def _handle_request(message: dict[str, Any]) -> None:
    request_id = message.get("id")
    method = message.get("method")
    params = message.get("params") or {}

    try:
        if method == "initialize":
            _send(
                _json_response(
                    request_id,
                    {
                        "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                        "capabilities": {"tools": {}},
                        "serverInfo": {
                            "name": "mineru-mcp-server",
                            "version": "0.1.0",
                        },
                    },
                )
            )
        elif method == "tools/list":
            _send(_json_response(request_id, {"tools": _tool_definitions()}))
        elif method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if name != "parse_pdf_to_markdown":
                raise MinerUError(f"Unknown tool: {name}")
            result = parse_pdf_to_markdown(**arguments)
            _send(
                _json_response(
                    request_id,
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(result, ensure_ascii=False, indent=2),
                            }
                        ],
                        "structuredContent": result,
                    },
                )
            )
        elif request_id is not None:
            _send(_json_error(request_id, -32601, f"Unknown method: {method}"))
    except Exception as exc:
        _send(_json_error(request_id, -32000, str(exc)))


def run_server() -> None:
    for message in _read_messages():
        _handle_request(message)


def main() -> int:
    parser = argparse.ArgumentParser(description="MinerU MCP stdio server")
    parser.add_argument("--check-env", action="store_true", help="Check whether MINERU_API_TOKEN is visible.")
    args = parser.parse_args()

    if args.check_env:
        token = os.environ.get("MINERU_API_TOKEN", "").strip()
        if token:
            print(f"MINERU_API_TOKEN is set ({len(token)} characters).")
            return 0
        print("MINERU_API_TOKEN is not set.", file=sys.stderr)
        return 1

    run_server()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
