"""
utils/helpers.py
─────────────────
General-purpose utility functions used across the application.
"""

import os
import time
from pathlib import Path
from typing import List


def ensure_directories() -> None:
    """
    Create required project directories if they do not exist.
    Call this at app startup.
    """
    dirs = ["./uploads", "./chroma_db"]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def format_file_size(size_bytes: int) -> str:
    """
    Convert a byte count into a human-readable string.

    Examples:
        1024       → "1.0 KB"
        1048576    → "1.0 MB"
    """
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 ** 3:
        return f"{size_bytes / (1024 ** 2):.1f} MB"
    else:
        return f"{size_bytes / (1024 ** 3):.1f} GB"


def get_file_info(file_path: str) -> dict:
    """
    Return metadata about a file.

    Args:
        file_path: Path to the file.

    Returns:
        Dict with 'name', 'size', 'size_human', 'extension'.
    """
    path = Path(file_path)
    size_bytes = path.stat().st_size if path.exists() else 0
    return {
        "name": path.name,
        "size": size_bytes,
        "size_human": format_file_size(size_bytes),
        "extension": path.suffix.lower(),
    }


def truncate_text(text: str, max_chars: int = 150, suffix: str = "...") -> str:
    """
    Truncate text to max_chars and add suffix if truncated.

    Args:
        text:      Input string.
        max_chars: Maximum character length before truncation.
        suffix:    String to append when truncated.

    Returns:
        Truncated string with suffix if needed, otherwise original string.
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + suffix


def get_unique_filename(directory: str, filename: str) -> str:
    """
    Return a unique file path by appending a number if the file already exists.

    Example:
        "report.pdf" → "report_1.pdf" if "report.pdf" already exists.

    Args:
        directory: Target directory path.
        filename:  Desired filename.

    Returns:
        A full path that does not already exist.
    """
    path = Path(directory) / filename
    if not path.exists():
        return str(path)

    stem = path.stem
    suffix = path.suffix
    counter = 1

    while path.exists():
        path = Path(directory) / f"{stem}_{counter}{suffix}"
        counter += 1

    return str(path)


def is_valid_extension(filename: str, allowed: List[str]) -> bool:
    """
    Check whether a file's extension is in the allowed list.

    Args:
        filename: File name or path string.
        allowed:  List of allowed extensions (e.g., [".pdf", ".txt"]).

    Returns:
        True if extension is allowed, False otherwise.
    """
    ext = Path(filename).suffix.lower()
    return ext in [e.lower() for e in allowed]
