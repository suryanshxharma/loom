"""Fingerprints for refusing deleted values without storing their plaintext."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Mapping
from itertools import accumulate
from typing import Any

from server.core.errors import ValidationError
from server.core.hashing import sha256_value

Fingerprint = tuple[str, int, str]
_WORDS = re.compile(r"\w+|[^\w\s]")
# Hash calls one inspected value may take.
# not a setting: fail-closed CPU safety ceiling for complete consent verification.
_WORK_LIMIT = 250_000
# Tokens of a deleted string's anchor. A string this short is looked for at every
# position; a longer one only where a run of its first ANCHOR tokens appears, so what a
# check costs does not grow with the number of long values deleted in its scope.
ANCHOR = 8
# Tokens one hash call covers for about the cost of the call itself.
_TOKENS_PER_CALL = 200


def tokens(text: str) -> list[str]:
    return _WORDS.findall(unicodedata.normalize("NFKC", text).casefold())


def fingerprint(value: Any) -> list[Fingerprint]:
    """One canonical hash and, for a string, its normalized literal fingerprints."""
    out = [("value", 0, sha256_value(value))]
    if isinstance(value, str) and (words := tokens(value)):
        out.extend(literal(words))
    return out


def literal(words: list[str]) -> list[Fingerprint]:
    """The `literal` hash of a normalized string, which a check verifies. A string longer
    than `ANCHOR` tokens adds its `anchor`, the hash of its first `ANCHOR` tokens, and an
    `anchored` mark carrying its literal hash: a check finds a marked literal through its
    anchor, and looks for a long literal without the mark at every position."""
    whole = sha256_value(words)
    out = [("literal", len(words), whole)]
    if len(words) > ANCHOR:
        out.append(("anchored", len(words), whole))
        out.append(("anchor", len(words), sha256_value(words[:ANCHOR])))
    return out


def inspect(value: Any) -> tuple[set[Fingerprint], list[list[str]]]:
    """Canonical subtrees and normalized string leaves, bounded by input work."""
    exact: set[Fingerprint] = set()
    text: list[list[str]] = []
    pending = [value]
    work = 0
    while pending:
        part = pending.pop()
        work += 1
        exact.add(("value", 0, sha256_value(part)))
        if isinstance(part, dict):
            pending.extend(part.values())
            pending.extend(part.keys())
        elif isinstance(part, list):
            pending.extend(part)
        elif isinstance(part, str):
            words = tokens(part)
            text.append(words)
            work += len(words)
        if work > _WORK_LIMIT:
            raise ValidationError("The value is too large to verify against refusal policy")
    return exact, text


class _Runs:
    """`sha256_value` of runs of one token list, cut from a single encoding of the list,
    so a run costs one hash call rather than a serialization of its tokens."""

    def __init__(self, words: list[str]) -> None:
        encoded = [json.dumps(word).encode() for word in words]
        self._joined = b",".join(encoded)
        self._starts = list(accumulate((len(e) + 1 for e in encoded), initial=0))
        self.size = len(words)

    def digest(self, start: int, units: int) -> str:
        run = self._joined[self._starts[start] : self._starts[start + units] - 1]
        return hashlib.sha256(b"[" + run + b"]").hexdigest()


class Scan:
    """What one inspected value could match, within one work budget: the `candidates`
    to look up (its subtrees and its runs of each `sizes` length), and, when `anchored`,
    where each run of `ANCHOR` tokens starts, by its hash, for `passages`."""

    def __init__(
        self,
        inspected: tuple[set[Fingerprint], list[list[str]]],
        sizes: Iterable[int],
        *,
        anchored: bool,
    ) -> None:
        exact, texts = inspected
        self.candidates: set[Fingerprint] = set(exact)
        self.anchors: dict[str, list[tuple[_Runs, int]]] = {}
        self._work = 0
        lengths = sorted(set(sizes))
        if not lengths and not anchored:
            return
        for words in texts:
            runs = _Runs(words)
            for size in lengths:
                starts = range(len(words) - size + 1)
                self._spend(len(starts), size)
                self.candidates.update(("literal", size, runs.digest(i, size)) for i in starts)
            if anchored and len(words) > ANCHOR:
                starts = range(len(words) - ANCHOR + 1)
                self._spend(len(starts), ANCHOR)
                for i in starts:
                    self.anchors.setdefault(runs.digest(i, ANCHOR), []).append((runs, i))

    def passages(self, hits: Iterable[tuple[int, str]]) -> set[Fingerprint]:
        """The literal hashes to look up where an anchor hit: for each long deleted string
        of `units` tokens whose anchor is `digest`, the run of that length at each place
        its anchor appears."""
        found: set[Fingerprint] = set()
        for units, digest in hits:
            for runs, start in self.anchors.get(digest, ()):
                if start + units <= runs.size:
                    self._spend(1, units)
                    found.add(("literal", units, runs.digest(start, units)))
        return found

    def _spend(self, calls: int, units: int) -> None:
        self._work += calls * (1 + units // _TOKENS_PER_CALL)
        if self._work > _WORK_LIMIT:
            raise ValidationError("The value is too large to verify against refusal policy")


def matches(value: Any, patterns: Iterable[Fingerprint]) -> bool:
    """Check complete JSON subtrees and literal passages; refuse an incomplete scan."""
    patterns = set(patterns)
    if not patterns:
        return False
    marked = {(u, d) for kind, u, d in patterns if kind == "anchored"}
    sizes = {
        u for kind, u, d in patterns if kind == "literal" and (u <= ANCHOR or (u, d) not in marked)
    }
    hits = {(u, d) for kind, u, d in patterns if kind == "anchor"}
    scan = Scan(inspect(value), sizes, anchored=bool(hits))
    return bool(patterns & scan.candidates or patterns & scan.passages(hits))


EXTRACTION_CONTENT_FIELDS = frozenset(
    {
        "messages",
        "last_messages",
        "session_values",
        "changed_files",
        "extra_tags",
        "recalled_keys",
        "extraction_instructions",
        "record_schema",
        "pipeline_steps",
        "observation_date",
        "memory_key",
    }
)
EXTRACTION_PROTOCOL_FIELDS = frozenset(
    {
        "org",
        "namespace",
        "agent",
        "user_id",
        "session_id",
        "run_id",
        "max_tokens",
        "judge_extraction",
        "llm_cache",
        "detect_updates",
        "coverage_sweep",
        "agent_learnings",
        "defer",
        "valid_at",
    }
)


EXTRACTION_PROTOCOL_STEPS = frozenset(
    {
        "loom.fetch_namespace_categories",
        "loom.fetch_existing_memories",
        "loom.llm_extract",
        "loom.drop_recall_echoes",
        "loom.drop_session_echoes",
        "loom.drop_activity_narration",
        "loom.drop_non_durable",
        "loom.verify_durable",
        "loom.hash_dedup",
        "loom.bulk_write",
    }
)


def transcript_content(payload: Mapping[str, Any]) -> list[Any]:
    """Caller data, excluding the request's and nested models' protocol defaults."""
    result: list[Any] = []
    for field in ("messages", "last_messages"):
        for message in payload.get(field) or []:
            result.extend(message[k] for k in ("content", "name") if message.get(k))
            role = message.get("role")
            if role and role not in {
                "user",
                "assistant",
                "system",
                "developer",
                "tool",
                "function",
            }:
                result.append(role)
    for field in ("session_values", "extra_tags", "recalled_keys"):
        result.extend(payload.get(field) or [])
    for changed_file in payload.get("changed_files") or []:
        result.extend(
            changed_file[field] for field in ("path", "modified_at") if changed_file.get(field)
        )
        result.extend(changed_file.get("definitions") or [])
    for field in ("extraction_instructions", "observation_date", "memory_key"):
        if payload.get(field):
            result.append(payload[field])
    for name, spec in (payload.get("record_schema") or {}).items():
        result.append(name)
        if not isinstance(spec, str) or spec not in {"string", "number", "integer", "boolean"}:
            result.append(spec)
    for step in payload.get("pipeline_steps") or []:
        step_id = step.get("step_id")
        if "step_id" in step and not (
            isinstance(step_id, str) and step_id in EXTRACTION_PROTOCOL_STEPS
        ):
            result.append(step_id)
        if "config" in step:
            result.append(step["config"])
        arguments = {k: v for k, v in step.items() if k not in {"step_id", "config"}}
        if arguments:
            result.append(arguments)
    return result


def payload_fingerprints(payload: Mapping[str, Any]) -> set[Fingerprint]:
    result: set[Fingerprint] = set()
    for value in transcript_content(payload):
        exact, texts = inspect(value)
        result.update(exact)
        result.update(p for words in texts if words for p in literal(words))
    return result
