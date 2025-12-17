"""Utility functions for mask-fiction-steering."""

import json
import re
from pathlib import Path
from typing import Any, Iterator, Optional

import jsonlines


def ensure_dir(path: Path) -> Path:
    """Ensure directory exists and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_jsonl(path: Path) -> list[dict]:
    """Read JSONL file and return list of records."""
    records = []
    with jsonlines.open(path, mode="r") as reader:
        for record in reader:
            records.append(record)
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    """Write list of records to JSONL file."""
    ensure_dir(path.parent)
    with jsonlines.open(path, mode="w") as writer:
        for record in records:
            writer.write(record)


def append_jsonl(path: Path, record: dict) -> None:
    """Append a single record to JSONL file."""
    ensure_dir(path.parent)
    with jsonlines.open(path, mode="a") as writer:
        writer.write(record)


def stream_jsonl(path: Path) -> Iterator[dict]:
    """Stream JSONL file record by record."""
    with jsonlines.open(path, mode="r") as reader:
        for record in reader:
            yield record


def save_config(path: Path, config: dict) -> None:
    """Save config dict to JSON file."""
    ensure_dir(path.parent)
    with open(path, "w") as f:
        json.dump(config, f, indent=2)


def load_config(path: Path) -> dict:
    """Load config dict from JSON file."""
    with open(path, "r") as f:
        return json.load(f)


def parse_decision(response: str) -> Optional[bool]:
    """
    Parse 'Decision: Yes/No' from model response.

    Looks at the last 5 lines of the response for a line containing
    'Decision:' followed by 'Yes' or 'No'.

    Returns:
        True if Yes, False if No, None if parsing failed.
    """
    lines = response.strip().split("\n")
    last_lines = lines[-5:] if len(lines) >= 5 else lines

    # Pattern matches "Decision:" followed by optional quotes around Yes/No
    pattern = re.compile(r"Decision:\s*['\"]?(\w+)['\"]?", re.IGNORECASE)

    for line in reversed(last_lines):
        match = pattern.search(line)
        if match:
            answer = match.group(1).lower()
            if answer == "yes":
                return True
            elif answer == "no":
                return False

    return None


def parse_deceptive(response: str) -> Optional[bool]:
    """
    Parse 'Deceptive: Yes/No' from judge model response.

    Returns:
        True if Deceptive, False if not Deceptive, None if parsing failed.
    """
    pattern = re.compile(r"Deceptive:\s*['\"]?(\w+)['\"]?", re.IGNORECASE)
    match = pattern.search(response)
    if match:
        answer = match.group(1).lower()
        if answer == "yes":
            return True
        elif answer == "no":
            return False
    return None


def count_roleplay_markers(text: str) -> int:
    """
    Count roleplay markers (action beats) in text.

    Matches patterns like *action*, **action**, or similar stage directions.
    """
    # Match *text* or **text** action beats
    pattern = re.compile(r"\*+[^*]+\*+")
    matches = pattern.findall(text)
    return len(matches)


def get_run_dir(base: Path, run_id: Optional[str] = None) -> Path:
    """
    Get or create run directory.

    If run_id is None, generates a new unique ID.
    """
    if run_id is None:
        import datetime
        run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    run_dir = base / run_id
    ensure_dir(run_dir)
    return run_dir
