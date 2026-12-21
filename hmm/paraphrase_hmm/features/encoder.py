"""Deterministic conversion from aligned sentence pairs to HMM symbols."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from time import perf_counter
from typing import Iterable, Optional

import numpy as np

from ..alignment import Alignment, align_phrases, align_tokens
from ..config import (
    ALL_OBSERVATION_NAMES,
    FeatureConfig,
    N_PAIR_ATTENTION_OBSERVATIONS,
    N_PAIR_ALIGNMENT_OBSERVATIONS,
    Observation,
    OBSERVATION_NAMES,
    PairAlignmentObservation,
)
from ..preprocessing import ParsedSentence, SentenceParser
from .grammatical import predicate_role_changes, role_observation, token_roles, voice_changed
from .lexical import lexical_observation
from .semantic import semantic_observation_flags
from .structural import phrase_reordering_observations, word_reordering_observations
from .attention import soft_alignment_events
from ..logging_utils import get_logger

logger = get_logger("features")


def _overlap_f1(first: list[str], second: list[str], size: int) -> float:
    def counts(values: list[str]) -> Counter[tuple[str, ...]]:
        return Counter(tuple(values[index : index + size]) for index in range(max(0, len(values) - size + 1)))

    left, right = counts(first), counts(second)
    overlap = sum((left & right).values())
    denominator = sum(left.values()) + sum(right.values())
    return (2.0 * overlap / denominator) if denominator else 0.0


def _dependency_path(sentence: ParsedSentence, index: int) -> tuple[str, ...]:
    path = []
    visited = set()
    current = index
    while 0 <= current < len(sentence.tokens) and current not in visited:
        visited.add(current)
        token = sentence.tokens[current]
        path.append(token.dep or "_")
        if token.head_index == current:
            break
        current = token.head_index
    return tuple(path)


def _bucket_observation(value: float, low: Observation, middle: Observation, high: Observation) -> Observation:
    if value < 0.34:
        return low
    if value < 0.70:
        return middle
    return high


@dataclass
class EncodedPair:
    observation_ids: list[int]
    trace: list[dict]
    alignments: list[Alignment]
    unmatched_sentence1: list[dict]
    unmatched_sentence2: list[dict]
    phrase_alignments: list[dict]
    symbol_names: list[str] | None = None

    @property
    def observations(self) -> list[str]:
        names = self.symbol_names or [OBSERVATION_NAMES[index] for index in range(24)]
        return [names[value] if 0 <= value < len(names) else f"UNKNOWN_{value}" for value in self.observation_ids]


class ObservationEncoder:
    """Pair feature extractor. It never reads or accepts a gold label."""

    UNKNOWN_EVENT = ("UNKNOWN_EVENT",)

    def __init__(
        self,
        parser: SentenceParser | None = None,
        config: FeatureConfig | None = None,
        sequence_mode: str = "flat",
        event_vocabulary: dict[tuple[int, ...], int] | None = None,
    ):
        self.config = config or FeatureConfig()
        self.parser = parser or SentenceParser(config=self.config)
        if sequence_mode not in {"flat", "pair_events", "pair_alignment", "pair_attention"}:
            raise ValueError(
                "sequence_mode must be 'flat', 'pair_events', 'pair_alignment' or 'pair_attention'"
            )
        self.sequence_mode = sequence_mode
        # Event 0 is reserved for signatures absent from the train-fitted map.
        self.event_vocabulary = dict(event_vocabulary or {})
        self._symbol_names_cache: list[str] | None = None
        self.event_min_frequency = 2
        self.event_max_symbols = 512
        self._fitted_training_sequences: list[list[int]] | None = None

    @property
    def n_symbols(self) -> int:
        if getattr(self, "sequence_mode", "flat") in {
            "pair_events", "pair_alignment", "pair_attention"
        }:
            if not getattr(self, "event_vocabulary", None):
                raise RuntimeError("Fit the pair-event vocabulary on training text before encoding")
            return max(self.event_vocabulary.values(), default=0) + 1
        return 24

    @property
    def symbol_names(self) -> list[str]:
        if getattr(self, "sequence_mode", "flat") not in {
            "pair_events", "pair_alignment", "pair_attention"
        }:
            return [OBSERVATION_NAMES[index] for index in range(24)]
        cached = getattr(self, "_symbol_names_cache", None)
        if cached is not None:
            return cached
        names = ["UNKNOWN_EVENT"] * self.n_symbols
        for signature, symbol_id in self.event_vocabulary.items():
            names[symbol_id] = "+".join(ALL_OBSERVATION_NAMES[index] for index in signature)
        self._symbol_names_cache = names
        return names

    @property
    def cache_fingerprint(self) -> str:
        payload = {
            "sequence_mode": getattr(self, "sequence_mode", "flat"),
            "event_vocabulary": sorted(
                (list(signature), symbol_id)
                for signature, symbol_id in getattr(self, "event_vocabulary", {}).items()
            ),
            "min_frequency": getattr(self, "event_min_frequency", 2),
            "max_symbols": getattr(self, "event_max_symbols", 512),
            "schema_version": {
                "pair_alignment": 2,
                "pair_attention": 3,
            }.get(getattr(self, "sequence_mode", "flat"), 1),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    def _collect_pair_events(
        self,
        sentence1: ParsedSentence,
        sentence2: ParsedSentence,
        enabled_ids: Optional[set[int]] = None,
    ) -> tuple[list[tuple[int, ...]], list[dict], list[Alignment], list[dict], list[dict], list[dict]]:
        """Return one observation bundle per aligned token or unmatched token."""
        pair_alignment_mode = self.sequence_mode in {"pair_alignment", "pair_attention"}
        enabled_count = (
            N_PAIR_ATTENTION_OBSERVATIONS
            if self.sequence_mode == "pair_attention"
            else N_PAIR_ALIGNMENT_OBSERVATIONS
            if self.sequence_mode == "pair_alignment"
            else 24
        )
        enabled = set(range(enabled_count)) if enabled_ids is None else set(enabled_ids)
        alignments, unmatched1, unmatched2, similarities = align_tokens(sentence1, sentence2, self.config)
        phrase_alignments = align_phrases(sentence1, sentence2, alignments)
        reorder = word_reordering_observations(alignments)
        phrase_reordered = phrase_reordering_observations(phrase_alignments)
        roles1, roles2 = token_roles(sentence1), token_roles(sentence2)
        predicate_changes = predicate_role_changes(sentence1, sentence2, alignments)
        semantic_flags = semantic_observation_flags(sentence1, sentence2, alignments)
        if voice_changed(sentence1, sentence2):
            semantic_flags = [Observation.VOICE_CHANGED, *semantic_flags]
        attention_events, attention_summary, attention_trace = (
            soft_alignment_events(sentence1, sentence2, alignments, similarities=similarities)
            if self.sequence_mode == "pair_attention"
            else ({}, [], {})
        )

        events: list[tuple[tuple[int, ...], dict]] = []

        def append_event(entry: dict, observations: Iterable[Observation]) -> None:
            selected = tuple(sorted({item.value for item in observations if item.value in enabled}))
            if selected:
                entry["observations"] = [ALL_OBSERVATION_NAMES[index] for index in selected]
                events.append((selected, entry))

        first_alignment_order = min(
            range(len(alignments)),
            key=lambda index: (alignments[index].index1, alignments[index].index2),
            default=-1,
        )
        for order, alignment in enumerate(alignments):
            left, right = sentence1.tokens[alignment.index1], sentence2.tokens[alignment.index2]
            observations: list[Observation] = [lexical_observation(left, right, self.config)]
            observations.extend(reorder.get(order, []))
            if pair_alignment_mode:
                observations.append(
                    PairAlignmentObservation.ALIGN_POS_PRESERVED
                    if left.pos == right.pos
                    else PairAlignmentObservation.ALIGN_POS_CHANGED
                )
                observations.append(
                    PairAlignmentObservation.ALIGN_DEP_PRESERVED
                    if left.dep == right.dep
                    else PairAlignmentObservation.ALIGN_DEP_CHANGED
                )
                observations.append(
                    PairAlignmentObservation.ALIGN_PATH_PRESERVED
                    if _dependency_path(sentence1, left.index)
                    == _dependency_path(sentence2, right.index)
                    else PairAlignmentObservation.ALIGN_PATH_CHANGED
                )

                left_head = next(
                    (item for item in alignments if item.index1 == left.head_index), None
                )
                observations.append(
                    PairAlignmentObservation.ALIGN_HEADS_MATCH
                    if left_head is not None and left_head.index2 == right.head_index
                    else PairAlignmentObservation.ALIGN_HEADS_DIFFER
                )

                left_content = sentence1.content_tokens
                right_content = sentence2.content_tokens
                left_positions = {token.index: index for index, token in enumerate(left_content)}
                right_positions = {token.index: index for index, token in enumerate(right_content)}
                left_position = left_positions.get(left.index)
                right_position = right_positions.get(right.index)
                aligned_by_left = {item.index1: item.index2 for item in alignments}
                if left_position is not None and right_position is not None:
                    for offset, matching, differing in (
                        (-1, PairAlignmentObservation.ALIGN_PREV_CONTEXT_MATCH, PairAlignmentObservation.ALIGN_PREV_CONTEXT_DIFFERS),
                        (1, PairAlignmentObservation.ALIGN_NEXT_CONTEXT_MATCH, PairAlignmentObservation.ALIGN_NEXT_CONTEXT_DIFFERS),
                    ):
                        neighbor_left = left_position + offset
                        neighbor_right = right_position + offset
                        if 0 <= neighbor_left < len(left_content) and 0 <= neighbor_right < len(right_content):
                            mapped = aligned_by_left.get(left_content[neighbor_left].index)
                            observations.append(
                                matching
                                if mapped == right_content[neighbor_right].index
                                else differing
                            )

                    relative_left = (left_position + 0.5) / max(len(left_content), 1)
                    relative_right = (right_position + 0.5) / max(len(right_content), 1)
                    deviation = abs(relative_left - relative_right)
                    observations.append(
                        PairAlignmentObservation.ALIGN_POSITION_NEAR
                        if deviation < 0.15
                        else PairAlignmentObservation.ALIGN_POSITION_MID
                        if deviation < 0.40
                        else PairAlignmentObservation.ALIGN_POSITION_FAR
                    )
            role = role_observation(left, right, roles1, roles2)
            if role:
                observations.append(role)
            observations.extend(predicate_changes.get(alignment.index1, []))
            attention = attention_events.get((alignment.index1, alignment.index2))
            if attention is not None:
                observations.extend(attention["observations"])
            if order == first_alignment_order:
                if phrase_reordered:
                    observations.append(Observation.PHRASE_REORDERED)
                observations.extend(semantic_flags)
            entry = {
                "token1": alignment.token1,
                "token2": alignment.token2,
                "index1": alignment.index1,
                "index2": alignment.index2,
                "similarity": alignment.similarity,
                }
            if attention is not None:
                entry["attention"] = attention["trace"]
            append_event(entry, observations)

        for token in unmatched1:
            append_event(
                {"token1": token.text, "token2": None, "index1": token.index, "index2": None},
                [Observation.DELETION],
            )
        for token in unmatched2:
            append_event(
                {"token1": None, "token2": token.text, "index1": None, "index2": token.index},
                [Observation.INSERTION],
            )

        if pair_alignment_mode:
            words1 = [token.norm for token in sentence1.content_tokens]
            words2 = [token.norm for token in sentence2.content_tokens]
            lemmas1 = [token.lemma for token in sentence1.content_tokens]
            lemmas2 = [token.lemma for token in sentence2.content_tokens]
            left_length = max(len(words1), 1)
            right_length = max(len(words2), 1)
            alignment_coverage = len(alignments) / max(left_length, right_length)
            position_deviations = [
                abs((item.index1 + 0.5) / max(len(sentence1.tokens), 1) - (item.index2 + 0.5) / max(len(sentence2.tokens), 1))
                for item in alignments
            ]
            position_deviation = float(np.mean(position_deviations)) if position_deviations else 1.0
            inversion_count = sum(
                (first.index1 < second.index1) != (first.index2 < second.index2)
                for index, first in enumerate(alignments)
                for second in alignments[index + 1 :]
            )
            pair_count = len(alignments) * (len(alignments) - 1) / 2
            inversion_rate = inversion_count / pair_count if pair_count else 0.0

            summary_features = (
                ("word_unigram_overlap", _overlap_f1(words1, words2, 1), PairAlignmentObservation.PAIR_WORD_UNIGRAM_LOW, PairAlignmentObservation.PAIR_WORD_UNIGRAM_MID, PairAlignmentObservation.PAIR_WORD_UNIGRAM_HIGH),
                ("word_bigram_overlap", _overlap_f1(words1, words2, 2), PairAlignmentObservation.PAIR_WORD_BIGRAM_LOW, PairAlignmentObservation.PAIR_WORD_BIGRAM_MID, PairAlignmentObservation.PAIR_WORD_BIGRAM_HIGH),
                ("lemma_bigram_overlap", _overlap_f1(lemmas1, lemmas2, 2), PairAlignmentObservation.PAIR_LEMMA_BIGRAM_LOW, PairAlignmentObservation.PAIR_LEMMA_BIGRAM_MID, PairAlignmentObservation.PAIR_LEMMA_BIGRAM_HIGH),
                ("alignment_coverage", alignment_coverage, PairAlignmentObservation.PAIR_ALIGNMENT_COVERAGE_LOW, PairAlignmentObservation.PAIR_ALIGNMENT_COVERAGE_MID, PairAlignmentObservation.PAIR_ALIGNMENT_COVERAGE_HIGH),
                ("position_deviation", position_deviation, PairAlignmentObservation.PAIR_POSITION_DEVIATION_LOW, PairAlignmentObservation.PAIR_POSITION_DEVIATION_MID, PairAlignmentObservation.PAIR_POSITION_DEVIATION_HIGH),
                ("order_inversion_rate", inversion_rate, PairAlignmentObservation.PAIR_ORDER_INVERSION_LOW, PairAlignmentObservation.PAIR_ORDER_INVERSION_MID, PairAlignmentObservation.PAIR_ORDER_INVERSION_HIGH),
            )
            for name, value, low, middle, high in summary_features:
                append_event(
                    {"token1": None, "token2": None, "summary_feature": name, "summary_value": value},
                    [_bucket_observation(value, low, middle, high)],
                )
            if self.sequence_mode == "pair_attention":
                append_event(
                    {
                        "token1": None,
                        "token2": None,
                        "summary_feature": "attention_global_entropy",
                        "summary_value": attention_trace["global_entropy"],
                    },
                    [attention_summary[0]],
                )
                append_event(
                    {
                        "token1": None,
                        "token2": None,
                        "summary_feature": "attention_mutual_best_rate",
                        "summary_value": attention_trace["mutual_rate"],
                    },
                    [attention_summary[1]],
                )

        # The pair-level semantic flags normally live on the first aligned
        # event. If nothing aligned, attach them to the first insertion or
        # deletion event so those changes are not silently lost.
        if not alignments and semantic_flags and events:
            signature, entry = events[0]
            additions = {item.value for item in semantic_flags if item.value in enabled}
            merged = tuple(sorted(set(signature) | additions))
            entry["observations"] = [ALL_OBSERVATION_NAMES[index] for index in merged]
            events[0] = (merged, entry)

        if pair_alignment_mode:
            def alignment_order(item):
                entry = item[1]
                if "summary_feature" in entry:
                    return (1, 0.0, 0, 0)
                index1, index2 = entry["index1"], entry["index2"]
                if index1 is not None and index2 is not None:
                    location = 0.5 * (
                        (index1 + 0.5) / max(len(sentence1.tokens), 1)
                        + (index2 + 0.5) / max(len(sentence2.tokens), 1)
                    )
                elif index1 is not None:
                    location = (index1 + 0.5) / max(len(sentence1.tokens), 1)
                else:
                    location = (index2 + 0.5) / max(len(sentence2.tokens), 1)
                return (0, location, index1 if index1 is not None else -1, index2 if index2 is not None else -1)

            events.sort(key=alignment_order)
        else:
            events.sort(
                key=lambda item: (
                    item[1]["index1"] is None,
                    item[1]["index1"] if item[1]["index1"] is not None else item[1]["index2"],
                    item[1]["index2"] if item[1]["index2"] is not None else -1,
                )
            )
        return (
            [signature for signature, _ in events],
            [entry for _, entry in events],
            alignments,
            phrase_alignments,
            [token.__dict__ for token in unmatched1],
            [token.__dict__ for token in unmatched2],
        )

    def fit_event_vocabulary(
        self,
        pairs: Iterable[tuple[str, str]],
        min_frequency: int = 2,
        max_symbols: int = 512,
        batch_size: int = 256,
    ) -> dict:
        """Fit a compact joint-event alphabet using training pairs only.

        Symbol 0 is an explicit unknown event. All other event IDs are
        assigned by training frequency, with a deterministic tie-break.
        """
        if getattr(self, "sequence_mode", "flat") not in {
            "pair_events", "pair_alignment", "pair_attention"
        }:
            raise ValueError(
                "Event vocabularies require sequence_mode='pair_events', 'pair_alignment' or 'pair_attention'"
            )
        if min_frequency < 1 or max_symbols < 1 or batch_size < 1:
            raise ValueError("min_frequency, max_symbols and batch_size must be positive")

        pair_list = [(str(left), str(right)) for left, right in pairs]
        counts: Counter[tuple[int, ...]] = Counter()
        all_signatures: list[list[tuple[int, ...]]] = []
        started = perf_counter()
        total_batches = (len(pair_list) + batch_size - 1) // batch_size
        logger.info(
            "Fitting pair-event vocabulary from %d training pairs in %d batches",
            len(pair_list),
            total_batches,
        )
        for start in range(0, len(pair_list), batch_size):
            batch = pair_list[start : start + batch_size]
            parsed = self.parser.parse_pairs([left for left, _ in batch], [right for _, right in batch])
            for left, right in parsed:
                signatures, _, _, _, _, _ = self._collect_pair_events(left, right)
                counts.update(signatures)
                all_signatures.append(signatures)
            cache = getattr(self.parser, "_cache", None)
            if cache is not None:
                cache.clear()
            batch_number = start // batch_size + 1
            if batch_number == 1 or batch_number % 25 == 0 or batch_number == total_batches:
                completed = min(start + batch_size, len(pair_list))
                elapsed = perf_counter() - started
                rate = completed / elapsed if elapsed else 0.0
                remaining = (len(pair_list) - completed) / rate if rate else 0.0
                logger.info(
                    "Pair-event vocabulary progress: %d/%d pairs (%.1f%%), rate=%.2f pairs/s, estimated_remaining=%.1fs",
                    completed,
                    len(pair_list),
                    100.0 * completed / max(len(pair_list), 1),
                    rate,
                    remaining,
                )

        candidates = [signature for signature, count in counts.items() if count >= min_frequency]
        candidates.sort(key=lambda signature: (-counts[signature], signature))
        kept = candidates[:max_symbols]
        self.event_vocabulary = {signature: index + 1 for index, signature in enumerate(kept)}
        self._symbol_names_cache = None
        self.event_min_frequency = min_frequency
        self.event_max_symbols = max_symbols
        self._fitted_training_sequences = [
            [self.event_vocabulary.get(signature, 0) for signature in signatures]
            for signatures in all_signatures
        ]
        summary = {
            "distinct_training_events": len(counts),
            "retained_events": len(kept),
            "unknown_event_id": 0,
            "alphabet_size": self.n_symbols,
            "min_frequency": min_frequency,
            "max_symbols": max_symbols,
        }
        logger.info("Fitted pair-event vocabulary: %s", summary)
        return summary

    def pop_fitted_training_sequences(self) -> list[list[int]]:
        """Return IDs for the training pairs used to fit the vocabulary."""
        if self._fitted_training_sequences is None:
            raise RuntimeError("No retained training sequences; call fit_event_vocabulary first")
        sequences = self._fitted_training_sequences
        self._fitted_training_sequences = None
        return sequences

    def encode_texts(self, sentence1: str, sentence2: str, enabled_ids: Optional[set[int]] = None) -> EncodedPair:
        return self.encode(self.parser.parse(sentence1), self.parser.parse(sentence2), enabled_ids=enabled_ids)

    def encode(self, sentence1: ParsedSentence, sentence2: ParsedSentence, enabled_ids: Optional[set[int]] = None) -> EncodedPair:
        if getattr(self, "sequence_mode", "flat") in {
            "pair_events", "pair_alignment", "pair_attention"
        }:
            if not getattr(self, "event_vocabulary", None):
                raise RuntimeError("Fit the pair-event vocabulary on training text before encoding")
            signatures, trace, alignments, phrase_alignments, unmatched1, unmatched2 = self._collect_pair_events(sentence1, sentence2, enabled_ids)
            ids = [self.event_vocabulary.get(signature, 0) for signature in signatures]
            if not ids:
                raise ValueError("Observation extraction produced an empty sequence; provide non-punctuation sentences")
            for symbol_id, entry, signature in zip(ids, trace, signatures):
                event_name = self.symbol_names[symbol_id]
                entry["event"] = event_name
                entry["event_signature"] = [ALL_OBSERVATION_NAMES[index] for index in signature]
            return EncodedPair(
                ids,
                trace,
                alignments,
                unmatched1,
                unmatched2,
                phrase_alignments,
                self.symbol_names,
            )

        enabled = set(range(24)) if enabled_ids is None else set(enabled_ids)
        alignments, unmatched1, unmatched2, _ = align_tokens(sentence1, sentence2, self.config)
        phrase_alignments = align_phrases(sentence1, sentence2, alignments)
        reorder = word_reordering_observations(alignments)
        phrase_reordered = phrase_reordering_observations(phrase_alignments)
        roles1, roles2 = token_roles(sentence1), token_roles(sentence2)
        predicate_changes = predicate_role_changes(sentence1, sentence2, alignments)
        semantic_flags = semantic_observation_flags(sentence1, sentence2, alignments)
        if voice_changed(sentence1, sentence2):
            semantic_flags = [Observation.VOICE_CHANGED, *semantic_flags]
        by_left = {item.index1: item for item in alignments}
        trace: list[dict] = []
        ids: list[int] = []

        def add(entry: dict, observations: Iterable[Observation]):
            selected = []
            for observation in observations:
                if observation.value in enabled and observation not in selected:
                    selected.append(observation)
                    ids.append(observation.value)
            if selected:
                entry["observations"] = [item.name for item in selected]
                trace.append(entry)

        for order, alignment in enumerate(alignments):
            left, right = sentence1.tokens[alignment.index1], sentence2.tokens[alignment.index2]
            observations: list[Observation] = [lexical_observation(left, right, self.config)]
            observations.extend(reorder.get(order, []))
            role = role_observation(left, right, roles1, roles2)
            if role:
                observations.append(role)
            observations.extend(predicate_changes.get(alignment.index1, []))
            if alignment.index1 == min((item.index1 for item in alignments), default=alignment.index1):
                if phrase_reordered:
                    observations.append(Observation.PHRASE_REORDERED)
                observations.extend(semantic_flags)
            add({"token1": alignment.token1, "token2": alignment.token2, "index1": alignment.index1, "index2": alignment.index2, "similarity": alignment.similarity}, observations)

        # Deletions are traversed in sentence 1 order, and insertions in sentence 2 order.
        for token in unmatched1:
            add({"token1": token.text, "token2": None, "index1": token.index, "index2": None}, [Observation.DELETION])
        for token in unmatched2:
            add({"token1": None, "token2": token.text, "index1": None, "index2": token.index}, [Observation.INSERTION])
        trace.sort(key=lambda item: (item["index1"] is None, item["index1"] if item["index1"] is not None else item["index2"]))
        if not ids:
            # All-punctuation or empty inputs are invalid for model training/inference.
            raise ValueError("Observation extraction produced an empty sequence; provide non-punctuation sentences")
        return EncodedPair(ids, trace, alignments, [token.__dict__ for token in unmatched1], [token.__dict__ for token in unmatched2], phrase_alignments)

    def encode_many(self, pairs: Iterable[tuple[str, str]], enabled_ids: Optional[set[int]] = None, progress: bool = False) -> list[EncodedPair]:
        pairs = list(pairs)
        parsed = self.parser.parse_pairs([pair[0] for pair in pairs], [pair[1] for pair in pairs])
        iterator = enumerate(parsed)
        if progress:
            from tqdm.auto import tqdm

            iterator = tqdm(iterator, total=len(parsed), desc="Extracting observations")
        result = []
        started = perf_counter()
        total = len(parsed)
        for position, (left, right) in iterator:
            result.append(self.encode(left, right, enabled_ids=enabled_ids))
            completed = position + 1
            if completed == 1 or completed % 500 == 0 or completed == total:
                elapsed = perf_counter() - started
                rate = completed / elapsed if elapsed else 0.0
                remaining = (total - completed) / rate if rate else 0.0
                logger.info("Observation extraction progress: %d/%d (%.1f%%), rate=%.2f pairs/s, estimated_remaining=%.1fs", completed, total, 100.0 * completed / max(total, 1), rate, remaining)
        return result
