"""Canonical SHA-256 helpers for memory value hashes.

- `sha256_value`: the hash of a Python value.
- `sha256_value_json`: the hash of an already-serialized JSON string.
- `StringRuns`: `sha256_value` of runs of one list of strings, for the refusal check.
- `served_content_sha256`: the hash memory.get serves for a decoded value, which every
  read, write precondition and citation compares.

They agree byte-for-byte: `if_match_sha256` and `content_sha256` are compared on the
wire, and the canonical form (`sort_keys=True`, compact separators) lives here so no
caller can drift.

The text forms those hashes and comparisons read live here too: `canonical_document_text`
for documents and chunks, and `query_text` and `valid_unicode` for a query, which the
knowledge-gap grouping and the term leg read alike.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Mapping
from typing import Any


def sha256_text(text: str) -> str:
    """Hex SHA-256 of `text` as UTF-8."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_value(value: Any) -> str:
    """Hash of `json.dumps(value, sort_keys=True, compact)`."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8"),
    ).hexdigest()


class StringRuns:
    """`sha256_value(strings[start : start + units])` for runs of one list of strings, cut
    from a single encoding of the list (`sha256_value`'s compact form), so a run costs one
    hash call rather than a serialization of its strings."""

    def __init__(self, strings: list[str]) -> None:
        encoded = [json.dumps(s).encode("utf-8") for s in strings]
        self._joined = b",".join(encoded)
        self._starts = [0]
        for e in encoded:
            self._starts.append(self._starts[-1] + len(e) + 1)
        self.size = len(strings)

    def digest(self, start: int, units: int) -> str:
        run = self._joined[self._starts[start] : self._starts[start + units] - 1]
        return hashlib.sha256(b"[" + run + b"]").hexdigest()


def sha256_value_json(value_json: str) -> str:
    """Hash of an already-serialized JSON string.

    Re-parses + re-serializes with sort_keys so a row written without
    sort_keys still produces the same hash as the client-side computation.
    Falls back to hashing the raw bytes when the string isn't valid JSON
    (shouldn't happen in practice; defensive).
    """
    try:
        return sha256_value(json.loads(value_json))
    except json.JSONDecodeError:
        return hashlib.sha256(value_json.encode("utf-8")).hexdigest()


def served_content_sha256(value: Any) -> str:
    """The content hash memory.get serves for a decoded value: '' for none."""
    return "" if value is None else sha256_value_json(json.dumps(value, default=str))


def served_row_value(row: Mapping[str, Any]) -> Any:
    """The full persisted JSON value, never a display excerpt or stored hash."""
    encoded = row.get("value_json") or "{}"
    if isinstance(encoded, dict):
        encoded = json.dumps(encoded)
    # Matches the authoritative SERVED_VALUE projection: the native JSON column holds
    # objects, while strings and other scalar values live in the text column.
    raw = str(encoded) if len(str(encoded)) > 2 else row.get("value")
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError, TypeError):
        return raw


def canonical_document_text(text: str) -> str:
    """Canonicalize a document for hash dedup: NFKC, strip, collapse whitespace.

    Callers pass `f"{title}\n{content}"` for a document and the bare text for
    a chunk."""
    norm = unicodedata.normalize("NFKC", text.strip())
    return " ".join(norm.split())


def query_text(text: str) -> str:
    """The form a query and a name are compared in: format characters (Unicode category
    Cf) dropped, then `canonical_document_text`."""
    return canonical_document_text("".join(c for c in text if unicodedata.category(c) != "Cf"))


def valid_unicode(text: str) -> bool:
    """Whether `text` encodes as UTF-8 (holds no lone surrogate)."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def sha256_document_text(text: str) -> str:
    """The `content_sha256` of a loom.documents / loom.chunks row: hex SHA-256
    of the canonicalized text. Empty in → empty out (callers short-circuit
    dedup queries on content-less rows)."""
    if not text:
        return ""
    return sha256_text(canonical_document_text(text))


def hash_text(value: object) -> str:
    """A content hash as read back from ClickHouse, as text.

    `content_sha256` columns are FixedString(64); the native client returns
    them as `bytes`, and `str(b"…")` is the repr `"b'…'"`, which never equals
    the hex the write path computed. Every read that compares a stored hash
    goes through here."""
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", "replace").rstrip("\x00")
    return str(value)
