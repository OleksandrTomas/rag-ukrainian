from __future__ import annotations

import argparse
import json
from urllib import error, request


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send a question to the running backend so query execution reuses the warmed-up server process."
    )
    parser.add_argument("question", help="Question to send to the RAG backend.")
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8000",
        help="Backend base URL. Defaults to http://127.0.0.1:8000",
    )
    return parser.parse_args()


def post_json(url: str, payload: dict[str, object]) -> tuple[int, dict[str, object]]:
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=120) as response:
            raw = response.read().decode("utf-8")
            return response.status, json.loads(raw) if raw else {}
    except error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        payload = json.loads(raw) if raw else {}
        return exc.code, payload


def main() -> int:
    args = parse_args()
    endpoint = f"{args.api_url.rstrip('/')}/chat/query"
    status_code, payload = post_json(endpoint, {"question": args.question})
    if status_code >= 400:
        detail = payload.get("detail") if isinstance(payload, dict) else None
        print(f"API request failed ({status_code}): {detail or payload}")
        return 2

    print("Answer:")
    print(payload.get("answer", ""))
    print("")
    print("Sources:")
    sources = payload.get("sources", [])
    if not sources:
        print("- none")
        return 0

    for index, source in enumerate(sources, start=1):
        title = source.get("title", "unknown")
        page = source.get("page")
        chunk_index = (source.get("extra") or {}).get("chunk_index")
        suffix = []
        if page is not None:
            suffix.append(f"page={page}")
        if chunk_index is not None:
            suffix.append(f"chunk={chunk_index}")
        details = f" ({', '.join(suffix)})" if suffix else ""
        print(f"- {index}. {title}{details}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
