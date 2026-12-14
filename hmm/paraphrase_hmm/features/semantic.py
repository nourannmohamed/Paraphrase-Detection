"""Semantic contrast detectors for negation, quantities, entities and modality."""

from __future__ import annotations

import re
from collections import defaultdict

from ..alignment import Alignment
from ..config import Observation
from ..preprocessing import ParsedSentence, normalize_number, token_numbers

NEGATION = {"not", "never", "no", "n't", "without", "neither", "nor"}
MODALS = {"must", "may", "might", "should", "can", "could", "will", "would", "shall", "ought"}
QUANTIFIERS = {"all", "some", "none", "most", "many", "few", "every", "each", "only", "at", "least", "maximum", "minimum"}
COMPARISON_GROUPS = {
    "up": {"increase", "increased", "increasing", "more", "higher", "greater", "maximum", "superior"},
    "down": {"decrease", "decreased", "decreasing", "fewer", "lower", "less", "minimum", "inferior"},
    "equal": {"equal", "same", "as"},
}
DATE_RE = re.compile(r"\b(?:19|20)\d{2}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")


def _words(sentence: ParsedSentence) -> list[str]:
    return [token.norm for token in sentence.tokens]


def negation_predicates(sentence: ParsedSentence) -> set[int]:
    return {token.head_index for token in sentence.tokens if token.norm in NEGATION}


def negation_changed(sentence1: ParsedSentence, sentence2: ParsedSentence) -> bool:
    return (bool(negation_predicates(sentence1)) or any(token.norm in NEGATION for token in sentence1.tokens)) != (bool(negation_predicates(sentence2)) or any(token.norm in NEGATION for token in sentence2.tokens))


def number_changed(sentence1: ParsedSentence, sentence2: ParsedSentence) -> bool:
    values1 = [value for _, value in token_numbers(sentence1)]
    values2 = [value for _, value in token_numbers(sentence2)]
    # Compare numeric content rather than token order. If 5 and 8 exchange
    # their source/destination roles, RELATION_CHANGED captures that event;
    # NUMBER_CHANGED should remain reserved for changed numeric values.
    return sorted(values1) != sorted(values2)


def normalized_dates(sentence: ParsedSentence) -> list[str]:
    return [match.group(0) for match in DATE_RE.finditer(sentence.text)]


def date_changed(sentence1: ParsedSentence, sentence2: ParsedSentence) -> bool:
    # Moving a date is a structural/phrase-order event, not a changed date.
    return sorted(normalized_dates(sentence1)) != sorted(normalized_dates(sentence2))


def entity_changed(sentence1: ParsedSentence, sentence2: ParsedSentence, alignments: list[Alignment]) -> bool:
    entities1 = {token.index: token for token in sentence1.tokens if token.ent_type}
    entities2 = {token.index: token for token in sentence2.tokens if token.ent_type}
    for alignment in alignments:
        if alignment.index1 in entities1 and alignment.index2 in entities2 and alignment.token1.casefold() != alignment.token2.casefold():
            return True
    # Fallback catches replacement in a model without entity annotations when capitalized names differ.
    names1 = {token.text.casefold() for token in sentence1.tokens if token.text[:1].isupper()}
    names2 = {token.text.casefold() for token in sentence2.tokens if token.text[:1].isupper()}
    return bool(names1 and names2 and names1 != names2)


def comparison_direction(sentence: ParsedSentence) -> str:
    words = _words(sentence)
    for name, group in COMPARISON_GROUPS.items():
        if any(word in group for word in words):
            return name
    return "none"


def comparison_changed(sentence1: ParsedSentence, sentence2: ParsedSentence) -> bool:
    return comparison_direction(sentence1) != comparison_direction(sentence2)


def modality(sentence: ParsedSentence) -> tuple[str, ...]:
    return tuple(token.lemma for token in sentence.tokens if token.lemma in MODALS or token.norm in MODALS)


def modality_changed(sentence1: ParsedSentence, sentence2: ParsedSentence) -> bool:
    return modality(sentence1) != modality(sentence2)


def quantifiers(sentence: ParsedSentence) -> tuple[str, ...]:
    return tuple(token.norm for token in sentence.tokens if token.norm in QUANTIFIERS)


def quantifier_changed(sentence1: ParsedSentence, sentence2: ParsedSentence) -> bool:
    return quantifiers(sentence1) != quantifiers(sentence2)


def relation_labels(sentence: ParsedSentence) -> dict[int, set[str]]:
    labels: dict[int, set[str]] = defaultdict(set)
    for index, token in enumerate(sentence.tokens):
        if token.norm in {"from", "to", "before", "after", "above", "below", "by", "for"}:
            labels[token.head_index].add(token.norm)
            if index + 1 < len(sentence.tokens):
                labels[index + 1].add(token.norm)
    return labels


def relation_changed(sentence1: ParsedSentence, sentence2: ParsedSentence, alignments: list[Alignment]) -> bool:
    first, second = relation_labels(sentence1), relation_labels(sentence2)
    return any(first.get(item.index1, set()) != second.get(item.index2, set()) for item in alignments if first.get(item.index1) or second.get(item.index2))


def semantic_observation_flags(sentence1: ParsedSentence, sentence2: ParsedSentence, alignments: list[Alignment]) -> list[Observation]:
    flags = []
    checks = (
        (Observation.NEGATION_CHANGED, negation_changed),
        (Observation.NUMBER_CHANGED, number_changed),
        (Observation.DATE_CHANGED, date_changed),
        (Observation.ENTITY_CHANGED, lambda a, b: entity_changed(a, b, alignments)),
        (Observation.COMPARISON_CHANGED, comparison_changed),
        (Observation.MODALITY_CHANGED, modality_changed),
        (Observation.QUANTIFIER_CHANGED, quantifier_changed),
    )
    for observation, function in checks:
        if function(sentence1, sentence2):
            flags.append(observation)
    if any(tense_difference for tense_difference in _aligned_tense_differences(sentence1, sentence2, alignments)):
        flags.append(Observation.TENSE_CHANGED)
    if relation_changed(sentence1, sentence2, alignments):
        flags.append(Observation.RELATION_CHANGED)
    return flags


def _aligned_tense_differences(sentence1: ParsedSentence, sentence2: ParsedSentence, alignments: list[Alignment]):
    for item in alignments:
        left, right = sentence1.tokens[item.index1], sentence2.tokens[item.index2]
        if left.pos in {"VERB", "AUX"} or right.pos in {"VERB", "AUX"}:
            yield set(left.morph.get("Tense", [])) != set(right.morph.get("Tense", []))
