"""Classify v2 clip provenance independently of sentiment labels.

Optional evidence JSON has links {v2_id: v1_id}, new_sources [v2_source], and
segments {v2_id: [canonical_source, start_seconds, end_seconds]}. v1_segments
uses the same tuple indexed by v1_id. complete_sources lists sources with an
exhaustive v1 interval index. Supply the author's provenance in citation.
"""
import csv
import math
import unicodedata
from collections import Counter

from ..runtime import file_hash
from . import protocol


def validate_evidence(evidence):
    allowed = {"links", "new_sources", "segments", "v1_segments", "complete_sources", "citation"}
    if not isinstance(evidence, dict) or set(evidence) - allowed:
        raise ValueError("Unsupported novelty evidence fields")
    if evidence and not str(evidence.get("citation", "")).strip():
        raise ValueError("Novelty evidence requires provenance")
    for key in ("links", "segments", "v1_segments"):
        if not isinstance(evidence.get(key, {}), dict):
            raise ValueError(f"Invalid {key}")
    if any(not isinstance(v, str) for v in evidence.get("links", {}).values()):
        raise ValueError("Invalid v1 link")
    for key in ("new_sources", "complete_sources"):
        values = evidence.get(key, [])
        if not isinstance(values, list) or not all(isinstance(v, str) and v for v in values):
            raise ValueError(f"Invalid {key}")
    for key in ("segments", "v1_segments"):
        for row in evidence.get(key, {}).values():
            if (not isinstance(row, list) or len(row) != 3 or not isinstance(row[0], str)
                    or not row[0] or not all(isinstance(t, (float, int)) and math.isfinite(t) for t in row[1:])
                    or not 0 <= row[1] < row[2]):
                raise ValueError(f"Invalid interval in {key}")
    return evidence


def _text(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def crosswalk(ids, texts, v1, evidence):
    """ID and unique transcript corroborate a match. Unmatched IDs alone remain unknown."""
    evidence = validate_evidence(evidence)
    if len(set(ids)) != len(ids) or len(ids) != len(texts):
        raise ValueError("Unaligned v2 metadata")
    old = {k: _text(v) for k, v in v1.items()}
    counts = Counter(old.values())
    intervals = {}
    for vid, (source, start, end) in evidence.get("v1_segments", {}).items():
        if vid not in old:
            raise ValueError(f"Unknown v1 interval ID {vid}")
        intervals.setdefault(source, []).append((start, end, vid))
    result = []
    for sid, transcript in zip(ids, texts, strict=True):
        source, delim, clip = sid.partition("$_$")
        if not (source and delim and clip):
            raise ValueError(f"Invalid clip ID {sid}")
        normalized = _text(transcript)
        match = evidence.get("links", {}).get(sid)
        if match is not None and match not in old:
            raise ValueError(f"Unknown mapped v1 ID {match}")
        reason = "author_link" if match is not None else None
        if match is None and normalized and old.get(sid) == normalized and counts[normalized] == 1:
            match, reason = sid, "same_id_and_unique_transcript"
        novel = source in evidence.get("new_sources", [])
        segment = evidence.get("segments", {}).get(sid)
        if segment:
            canonical, start, end = segment
            hits = [i for a, b, i in intervals.get(canonical, []) if a < end and b > start]
            if hits and match is None:
                match, reason = sorted(hits)[0], "overlapping_media_interval"
            if not hits and canonical in evidence.get("complete_sources", []):
                novel = True
        if novel and match is not None:
            raise ValueError(f"Contradictory novelty evidence for {sid}")
        status = "overlap" if match is not None else "novel" if novel else "unknown"
        result.append(dict(id=sid, status=status, v1_id=match, reason=reason or
                           ("verified_new_provenance" if novel else "insufficient_provenance")))
    return result


def novelty_task(root, out):
    from .data import Prepared
    spec = protocol.read(root / "protocol.json")
    if file_hash(protocol.V1_METADATA) != spec["v1_metadata_sha256"]:
        raise ValueError("Changed v1 metadata")
    v1 = {}
    with protocol.V1_METADATA.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            sid = "$_$".join(row[:2])
            if sid in v1:
                raise ValueError(f"Duplicate v1 clip {sid}")
            v1[sid] = row[2]
    for split in ("train", "valid", "test"):
        view = Prepared(root / "simsv2" / "prepare", split, "T")
        rows = crosswalk(view.ids, view.raw_text, v1, spec["novelty_evidence"])
        protocol.write_json(out / f"{split}.json", rows)
