"""Collect public job postings from Greenhouse's Job Board API."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Callable

import requests

API_URL = "https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs"
DEFAULT_BOARDS = ("appian", "andurilindustries")
BOARD_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]+")


@dataclass
class BoardResult:
    board_token: str
    postings: int = 0
    missing_descriptions: int = 0
    error: str | None = None


def _retry_delay(response: requests.Response, attempt: int, request_delay: float) -> float:
    retry_after = response.headers.get("Retry-After")
    if retry_after is not None:
        try:
            return min(max(float(retry_after), 0.0), 30.0)
        except ValueError:
            pass
    return request_delay * (2**attempt)


def _fetch_jobs(
    board_token: str,
    session: requests.Session,
    timeout: float,
    request_delay: float,
    max_retries: int,
    sleep: Callable[[float], None],
) -> list[dict]:
    if not BOARD_TOKEN_PATTERN.fullmatch(board_token):
        raise ValueError("board token may contain only letters, numbers, underscores, and hyphens")

    url = API_URL.format(board_token=board_token)
    for attempt in range(max_retries + 1):
        try:
            response = session.get(url, params={"content": "true"}, timeout=timeout)
        except requests.RequestException:
            if attempt == max_retries:
                raise
            sleep(request_delay * (2**attempt))
            continue

        if response.status_code == 429 or response.status_code >= 500:
            if attempt < max_retries:
                sleep(_retry_delay(response, attempt, request_delay))
                continue
        response.raise_for_status()
        payload = response.json()
        jobs = payload.get("jobs") if isinstance(payload, dict) else None
        if not isinstance(jobs, list) or any(
            not isinstance(job, dict) or job.get("id") is None for job in jobs
        ):
            raise ValueError("API response must contain a jobs list with an id for every posting")
        return jobs

    raise RuntimeError("request retry loop ended unexpectedly")


def collect(
    board_tokens: list[str] | tuple[str, ...],
    output_path: Path,
    *,
    session: requests.Session | None = None,
    request_delay: float = 1.0,
    timeout: float = 15.0,
    max_retries: int = 2,
    sleep: Callable[[float], None] = time.sleep,
) -> list[BoardResult]:
    """Fetch each board once and write unique postings as UTF-8 JSONL."""
    client = session or requests.Session()
    results: list[BoardResult] = []
    records: list[dict] = []
    seen: set[tuple[str, int | str]] = set()
    seen_boards: set[str] = set()

    for board_token in board_tokens:
        if board_token in seen_boards:
            continue
        seen_boards.add(board_token)
        if results:
            sleep(request_delay)

        result = BoardResult(board_token=board_token)
        results.append(result)
        try:
            jobs = _fetch_jobs(
                board_token,
                client,
                timeout,
                request_delay,
                max_retries,
                sleep,
            )
        except (requests.RequestException, ValueError) as exc:
            result.error = str(exc)
            continue

        for job in jobs:
            key = (board_token, job["id"])
            if key in seen:
                continue
            seen.add(key)
            retrieved_at = datetime.now(timezone.utc).isoformat()
            records.append(
                {
                    **job,
                    "source": "greenhouse",
                    "provider": "greenhouse",
                    "board_token": board_token,
                    "retrieved_at": retrieved_at,
                }
            )
            result.postings += 1
            if not job.get("content"):
                result.missing_descriptions += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--boards",
        nargs="+",
        default=DEFAULT_BOARDS,
        metavar="TOKEN",
        help="Greenhouse board tokens (default: appian and andurilindustries)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/greenhouse_jobs.jsonl"),
        help="JSONL output path (default: data/raw/greenhouse_jobs.jsonl)",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=1.0,
        help="seconds between board requests and as the retry backoff base (default: 1)",
    )
    parser.add_argument("--timeout", type=float, default=15.0, help="request timeout in seconds")
    args = parser.parse_args(argv)
    if args.request_delay < 0 or args.timeout <= 0:
        parser.error("--request-delay must be non-negative and --timeout must be positive")

    with requests.Session() as session:
        results = collect(
            args.boards,
            args.output,
            session=session,
            request_delay=args.request_delay,
            timeout=args.timeout,
        )

    total_postings = 0
    total_missing = 0
    failures = 0
    for result in results:
        total_postings += result.postings
        total_missing += result.missing_descriptions
        if result.error:
            failures += 1
            print(f"{result.board_token}: failed ({result.error})")
        else:
            print(
                f"{result.board_token}: {result.postings} postings, "
                f"{result.missing_descriptions} missing descriptions"
            )
    print(
        f"Total: {total_postings} postings, {total_missing} missing descriptions, "
        f"{failures} failed requests"
    )
    print(f"JSONL: {args.output}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
