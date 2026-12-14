"""Word and phrase ordering observations."""

from __future__ import annotations

from ..alignment import Alignment
from ..config import Observation


def reordered_alignment_indices(alignments: list[Alignment]) -> set[int]:
    """Find inversions among aligned pairs, ignoring inserted articles/tokens."""
    changed: set[int] = set()
    for i, left in enumerate(alignments):
        for j in range(i + 1, len(alignments)):
            right = alignments[j]
            if (left.index1 < right.index1) != (left.index2 < right.index2):
                changed.update({i, j})
    return changed


def word_reordering_observations(alignments: list[Alignment]) -> dict[int, list[Observation]]:
    changed = reordered_alignment_indices(alignments)
    return {index: [Observation.WORD_REORDERED] for index in sorted(changed)}


def phrase_reordering_observations(phrase_alignments: list[dict]) -> bool:
    ordered = sorted(phrase_alignments, key=lambda item: item["order1"])
    return any((left["order1"] < right["order1"]) != (left["order2"] < right["order2"]) for i, left in enumerate(ordered) for right in ordered[i + 1 :])
