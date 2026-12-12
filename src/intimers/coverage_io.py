"""Read the compact, frozen rule-coverage inputs used by InTimeRS."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from pyroaring import BitMap


SPLITS = ("train", "validation", "test")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _decode_bitmap(blob: np.ndarray) -> BitMap:
    return BitMap.deserialize(np.asarray(blob, dtype=np.uint8).tobytes())


def _decode_coverages(blob: np.ndarray, offsets: np.ndarray) -> tuple[BitMap, ...]:
    raw = np.asarray(blob, dtype=np.uint8).tobytes()
    boundaries = np.asarray(offsets, dtype=np.int64)
    if boundaries.ndim != 1 or len(boundaries) < 2:
        raise ValueError("coverage offsets must contain at least two boundaries")
    if boundaries[0] != 0 or boundaries[-1] != len(raw):
        raise ValueError("coverage offsets do not span the serialized payload")
    if np.any(boundaries[1:] < boundaries[:-1]):
        raise ValueError("coverage offsets must be non-decreasing")
    return tuple(
        BitMap.deserialize(raw[int(left) : int(right)])
        for left, right in zip(boundaries[:-1], boundaries[1:])
    )


@dataclass(frozen=True)
class FrozenCoverageBundle:
    path: Path
    metadata: Mapping[str, Any]
    rule_ids: tuple[str, ...]
    coverages: Mapping[str, tuple[BitMap, ...]]
    positive_indices: Mapping[str, BitMap]
    split_sizes: Mapping[str, int]

    @property
    def dataset(self) -> str:
        return str(self.metadata["dataset"])

    @property
    def trial(self) -> int:
        return int(self.metadata["trial"])


def load_coverage_bundle(path: Path) -> FrozenCoverageBundle:
    """Load and validate one dataset/trial coverage bundle."""

    resolved = Path(path).expanduser().resolve()
    with np.load(resolved, allow_pickle=False) as archive:
        required = {"metadata_json", "rule_ids"}
        for split in SPLITS:
            required.update(
                {
                    f"{split}_coverage_blob",
                    f"{split}_coverage_offsets",
                    f"{split}_positive_bitmap",
                    f"{split}_size",
                }
            )
        missing = sorted(required.difference(archive.files))
        if missing:
            raise ValueError(
                "coverage bundle is missing arrays: " + ", ".join(missing)
            )

        metadata = json.loads(str(archive["metadata_json"].item()))
        if not isinstance(metadata, dict):
            raise ValueError("metadata_json must decode to an object")
        rule_ids = tuple(str(value) for value in archive["rule_ids"].tolist())
        coverages = {
            split: _decode_coverages(
                archive[f"{split}_coverage_blob"],
                archive[f"{split}_coverage_offsets"],
            )
            for split in SPLITS
        }
        positives = {
            split: _decode_bitmap(archive[f"{split}_positive_bitmap"])
            for split in SPLITS
        }
        sizes = {
            split: int(archive[f"{split}_size"].item())
            for split in SPLITS
        }

    if metadata.get("schema") != "intimers-frozen-coverage-v1":
        raise ValueError("unsupported frozen-coverage schema")
    if len(rule_ids) != int(metadata.get("rule_count", -1)):
        raise ValueError("rule count differs from metadata")
    if len(set(rule_ids)) != len(rule_ids):
        raise ValueError("rule identifiers must be unique")
    for split in SPLITS:
        if len(coverages[split]) != len(rule_ids):
            raise ValueError(f"{split} coverages do not align with rule IDs")
        if positives[split] and max(positives[split]) >= sizes[split]:
            raise ValueError(f"{split} positives exceed the split size")
        if any(bitmap and max(bitmap) >= sizes[split] for bitmap in coverages[split]):
            raise ValueError(f"{split} rule coverage exceeds the split size")
    expected_digest = str(metadata.get("content_sha256", ""))
    if expected_digest and expected_digest != sha256_file(resolved):
        # A file cannot embed its own final digest without a fixed-point
        # problem.  Builders therefore leave this field empty; the external
        # coverage registry carries the authoritative digest.
        raise ValueError("embedded coverage-bundle digest is inconsistent")

    return FrozenCoverageBundle(
        path=resolved,
        metadata=metadata,
        rule_ids=rule_ids,
        coverages=coverages,
        positive_indices=positives,
        split_sizes=sizes,
    )


__all__ = ["FrozenCoverageBundle", "SPLITS", "load_coverage_bundle", "sha256_file"]
