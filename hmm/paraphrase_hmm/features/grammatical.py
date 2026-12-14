"""Dependency-based grammatical role and voice comparisons."""

from __future__ import annotations

from collections import defaultdict
import re

from ..alignment import Alignment
from ..config import Observation
from ..preprocessing import ParsedSentence, TokenInfo


def _children(sentence: ParsedSentence, index: int) -> list[TokenInfo]:
    return [token for token in sentence.tokens if token.head_index == index and token.index != index]


def voice(sentence: ParsedSentence) -> str:
    # This lexical fallback keeps passive detection available with spaCy's
    # blank pipeline, which is useful for offline Kaggle smoke tests.
    if re.search(r"\b(?:was|were|is|are|been|be)\b[^.?!]{0,80}\bby\b", sentence.text.casefold()):
        return "passive"
    for token in sentence.tokens:
        deps = {child.dep for child in _children(sentence, token.index)}
        if "nsubjpass" in deps or "auxpass" in deps:
            return "passive"
    return "active"


def predicate_arguments(sentence: ParsedSentence) -> dict[int, dict[str, list[int]]]:
    """Approximate semantic arguments, normalizing active/passive dependency labels."""
    arguments: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for predicate in sentence.tokens:
        if predicate.pos not in {"VERB", "AUX"} and predicate.dep not in {"ROOT", "conj"}:
            continue
        for child in _children(sentence, predicate.index):
            if child.dep in {"nsubj", "csubj"}:
                arguments[predicate.index]["agent"].append(child.index)
            elif child.dep in {"nsubjpass"}:
                arguments[predicate.index]["patient"].append(child.index)
            # spaCy's small and medium English pipelines can disagree on
            # simple predicate complements: the MD model may emit ``oprd``
            # where the SM model emits ``obj``.  Treat both as the patient
            # argument so role changes remain resource-independent.
            elif child.dep in {"obj", "oprd", "dobj", "dative", "iobj"}:
                arguments[predicate.index]["patient"].append(child.index)
            elif child.dep in {"agent"}:
                arguments[predicate.index]["agent"].append(child.index)
            elif child.dep in {"prep", "pobj"}:
                arguments[predicate.index][f"prep:{child.text.casefold()}"] .append(child.index)
            # A passive agent is often represented as prep -> pobj.
            if child.dep == "prep" and child.text.casefold() == "by":
                for grandchild in _children(sentence, child.index):
                    if grandchild.dep == "pobj":
                        arguments[predicate.index]["agent"].append(grandchild.index)
    return {key: dict(value) for key, value in arguments.items()}


def token_roles(sentence: ParsedSentence) -> dict[int, set[str]]:
    roles: dict[int, set[str]] = defaultdict(set)
    for predicate, values in predicate_arguments(sentence).items():
        for role, indices in values.items():
            for index in indices:
                roles[index].add(role)
    return roles


def role_observation(left: TokenInfo, right: TokenInfo, roles1: dict[int, set[str]], roles2: dict[int, set[str]]) -> Observation | None:
    one, two = roles1.get(left.index, set()), roles2.get(right.index, set())
    if not one and not two:
        return None
    return Observation.ROLE_PRESERVED if one == two else Observation.ROLE_CHANGED


def predicate_role_changes(sentence1: ParsedSentence, sentence2: ParsedSentence, alignments: list[Alignment]) -> dict[int, list[Observation]]:
    """Attach subject/object changes to aligned predicates using normalized roles."""
    args1, args2 = predicate_arguments(sentence1), predicate_arguments(sentence2)
    aligned_by_left = {item.index1: item for item in alignments}
    result: dict[int, list[Observation]] = defaultdict(list)
    for index, alignment in aligned_by_left.items():
        if index not in args1 or alignment.index2 not in args2:
            continue
        first, second = args1[index], args2[alignment.index2]
        for role, observation in (("agent", Observation.SUBJECT_CHANGED), ("patient", Observation.OBJECT_CHANGED)):
            values1, values2 = first.get(role, []), second.get(role, [])
            normalized1 = {sentence1.tokens[item].lemma for item in values1}
            normalized2 = {sentence2.tokens[item].lemma for item in values2}
            if normalized1 != normalized2:
                result[index].append(observation)
    return result


def voice_changed(sentence1: ParsedSentence, sentence2: ParsedSentence) -> bool:
    return voice(sentence1) != voice(sentence2)


def tense_changed(left: TokenInfo, right: TokenInfo) -> bool:
    tense1 = set(left.morph.get("Tense", []))
    tense2 = set(right.morph.get("Tense", []))
    return bool(tense1 or tense2) and tense1 != tense2
