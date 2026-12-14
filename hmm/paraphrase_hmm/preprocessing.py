"""spaCy-based sentence parsing with a small fallback parser for smoke tests."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterable, Iterator, Optional

import numpy as np

from .config import FeatureConfig
from .logging_utils import get_logger

logger = get_logger("preprocessing")


@dataclass
class TokenInfo:
    index: int
    text: str
    norm: str
    lemma: str
    pos: str = ""
    tag: str = ""
    dep: str = ""
    head_index: int = 0
    ent_type: str = ""
    morph: dict = field(default_factory=dict)
    is_punct: bool = False
    is_stop: bool = False
    vector: Optional[np.ndarray] = None


@dataclass
class PhraseInfo:
    kind: str
    text: str
    token_indices: tuple[int, ...]
    label: str = ""


@dataclass
class ParsedSentence:
    text: str
    tokens: list[TokenInfo]
    phrases: list[PhraseInfo] = field(default_factory=list)
    has_parser: bool = False
    has_vectors: bool = False

    @property
    def content_tokens(self) -> list[TokenInfo]:
        return [token for token in self.tokens if not token.is_punct]


TOKEN_RE = re.compile(r"\d+(?:[,.]\d+)*|[A-Za-z]+(?:'[A-Za-z]+)?|[^\w\s]", re.UNICODE)

_PRONOUNS = {"i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them"}
_DETERMINERS = {"a", "an", "the", "this", "that", "these", "those", "my", "your", "his", "her", "our", "their"}
_PREPOSITIONS = {"from", "to", "in", "on", "at", "by", "for", "with", "before", "after", "above", "below", "without", "of"}
_AUXILIARIES = {"am", "is", "are", "was", "were", "be", "been", "being", "do", "does", "did", "have", "has", "had"}
_MODALS = {"must", "may", "might", "should", "can", "could", "will", "would", "shall"}
_VERBS = {
    "buy", "bought", "purchase", "purchased", "call", "called", "travel", "travelled", "pass", "passed",
    "employ", "employs", "attend", "attends", "increase", "increased", "decrease", "decreased", "born",
    "go", "went", "visit", "visited", "see", "saw", "write", "wrote", "like", "likes", "be", "is", "was",
}
_IRREGULAR_LEMMAS = {"bought": "buy", "called": "call", "purchased": "purchase", "travelled": "travel", "passed": "pass", "increased": "increase", "decreased": "decrease", "employs": "employ", "was": "be", "were": "be", "is": "be", "are": "be"}
_COUNTRIES = {"egypt", "france", "england", "germany", "italy", "spain", "canada", "america", "china"}


def _fallback_parse(text: str) -> ParsedSentence:
    raw = TOKEN_RE.findall(text)
    tokens = []
    for index, value in enumerate(raw):
        norm = value.casefold()
        is_punct = bool(re.fullmatch(r"[^\w\s]", value))
        if is_punct:
            pos = "PUNCT"
        elif norm in _PRONOUNS:
            pos = "PRON"
        elif norm in _DETERMINERS:
            pos = "DET"
        elif norm in _PREPOSITIONS:
            pos = "ADP"
        elif norm in _AUXILIARIES or norm in _MODALS:
            pos = "AUX"
        elif re.fullmatch(r"\d+(?:[,.]\d+)*", norm):
            pos = "NUM"
        elif norm in _VERBS or norm.endswith(("ed", "ing")):
            pos = "VERB"
        elif value[:1].isupper():
            pos = "PROPN"
        else:
            pos = "NOUN"
        lemma = _IRREGULAR_LEMMAS.get(norm, norm)
        if pos == "VERB" and norm.endswith("ing"):
            lemma = norm[:-3]
        elif pos == "VERB" and norm.endswith("ed") and norm not in _IRREGULAR_LEMMAS:
            lemma = norm[:-2]
        ent_type = ""
        if value[:1].isupper() and (index > 0 or norm in {"ali", "omar"}):
            ent_type = "GPE" if norm in _COUNTRIES else "PERSON"
        morph = {}
        if pos == "VERB":
            morph["Tense"] = ["Past" if norm.endswith("ed") or norm in {"bought", "was", "were", "went", "saw", "wrote"} else "Pres"]
        tokens.append(TokenInfo(index, value, norm, lemma, pos=pos, ent_type=ent_type, morph=morph, is_punct=is_punct, is_stop=norm in _DETERMINERS or norm in _PRONOUNS))

    content = [token for token in tokens if not token.is_punct]
    verb_candidates = [token for token in content if token.pos == "VERB"]
    root = verb_candidates[0] if verb_candidates else None
    if root is not None:
        root.dep = "ROOT"
        root.head_index = root.index
        # Auxiliaries before the lexical verb provide a useful passive cue.
        for token in tokens:
            if token.pos == "AUX" and token.index < root.index:
                token.dep = "auxpass" if token.norm in {"was", "were", "been", "be", "is", "are"} else "aux"
                token.head_index = root.index
        candidates_before = [token for token in content if token.index < root.index and token.pos in {"NOUN", "PROPN", "PRON", "NUM"}]
        candidates_after = [token for token in content if token.index > root.index and token.pos in {"NOUN", "PROPN", "PRON", "NUM"}]
        has_by = any(token.norm == "by" and token.index > root.index for token in tokens)
        if candidates_before:
            subject = candidates_before[-1]
            subject.dep = "nsubjpass" if has_by or any(token.dep == "auxpass" for token in tokens) else "nsubj"
            subject.head_index = root.index
        if not has_by and candidates_after:
            obj = candidates_after[0]
            obj.dep = "obj"
            obj.head_index = root.index
        if has_by:
            by = next(token for token in tokens if token.norm == "by" and token.index > root.index)
            by.dep, by.head_index = "prep", root.index
            following = next((token for token in content if token.index > by.index), None)
            if following is not None:
                following.dep, following.head_index = "pobj", by.index
        for token in tokens:
            if token.norm in _PREPOSITIONS and token.index != getattr(root, "index", -1):
                token.dep, token.head_index = "prep", root.index
                following = next((item for item in content if item.index > token.index), None)
                if following is not None and following.dep == "":
                    following.dep, following.head_index = "pobj", token.index
    return ParsedSentence(text, tokens, has_parser=False, has_vectors=False)


class SentenceParser:
    """Load the best available spaCy English model and cache parsed sentences."""

    def __init__(self, model: str | None = None, config: FeatureConfig | None = None, nlp=None):
        self.config = config or FeatureConfig()
        self.nlp = nlp
        self.model_name = model
        if self.nlp is None:
            try:
                import spacy

                candidates = [model] if model else ["en_core_web_md", "en_core_web_sm"]
                for candidate in candidates:
                    if not candidate:
                        continue
                    try:
                        self.nlp = spacy.load(candidate)
                        self.model_name = candidate
                        break
                    except (OSError, ImportError):
                        continue
                if self.nlp is None:
                    self.nlp = spacy.blank("en")
                    self.model_name = "spacy.blank('en')"
            except ImportError:
                self.nlp = None
                self.model_name = "regex-fallback"
        self._cache: dict[str, ParsedSentence] = {}
        logger.info("Sentence parser initialized with %s", self.model_name)

    def _parse_doc(self, text: str, doc) -> ParsedSentence:
        tokens = []
        for token in doc:
            morph = {key: list(values) for key, values in token.morph.to_dict().items()}
            vector = None
            if self.config.use_embeddings and getattr(token, "has_vector", False):
                vector = np.asarray(token.vector, dtype=np.float32)
            tokens.append(
                TokenInfo(
                    index=token.i,
                    text=token.text,
                    norm=token.text.casefold(),
                    lemma=(token.lemma_ or token.text).casefold(),
                    pos=token.pos_,
                    tag=token.tag_,
                    dep=token.dep_,
                    head_index=token.head.i,
                    ent_type=token.ent_type_,
                    morph=morph,
                    is_punct=bool(token.is_punct),
                    is_stop=bool(token.is_stop),
                    vector=vector,
                )
            )
        phrases: list[PhraseInfo] = []
        try:
            phrases.extend(PhraseInfo("noun_chunk", chunk.text, tuple(t.i for t in chunk), "") for chunk in doc.noun_chunks)
        except (NotImplementedError, ValueError):
            pass
        phrases.extend(PhraseInfo("entity", ent.text, tuple(t.i for t in ent), ent.label_) for ent in doc.ents)
        # Prepositional phrase approximation: preposition plus its direct subtree.
        for token in doc:
            if token.pos_ == "ADP" or token.dep_ == "prep":
                members = tuple(sorted({token.i, *(child.i for child in token.subtree)}))
                phrases.append(PhraseInfo("prepositional_phrase", doc[members[0]: members[-1] + 1].text, members, ""))
        return ParsedSentence(
            text,
            tokens,
            phrases,
            has_parser=bool(getattr(doc, "has_annotation", lambda *_: False)("DEP")),
            has_vectors=any(token.vector is not None for token in tokens),
        )

    def parse_many(self, texts: Iterable[str]) -> list[ParsedSentence]:
        text_list = [str(text) for text in texts]
        unique = list(dict.fromkeys(text_list))
        missing = [text for text in unique if text not in self._cache]
        logger.debug("Sentence cache: requested=%d unique=%d misses=%d hits=%d", len(text_list), len(unique), len(missing), len(unique) - len(missing))
        if missing:
            has_dependency_parser = bool(self.nlp is not None and "parser" in getattr(self.nlp, "pipe_names", []))
            if self.nlp is None or not has_dependency_parser:
                parsed = [_fallback_parse(text) for text in missing]
            else:
                parsed = [self._parse_doc(text, doc) for text, doc in zip(missing, self.nlp.pipe(missing, batch_size=self.config.batch_size))]
            for text, sentence in zip(missing, parsed):
                if self.config.max_sentence_cache is not None and len(self._cache) >= self.config.max_sentence_cache:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[text] = sentence
            logger.info("Parsed %d new sentences; cache size=%d", len(missing), len(self._cache))
        return [self._cache[text] for text in text_list]

    def parse(self, text: str) -> ParsedSentence:
        return self.parse_many([text])[0]

    def parse_pairs(self, sentence1: Iterable[str], sentence2: Iterable[str]) -> list[tuple[ParsedSentence, ParsedSentence]]:
        left = list(sentence1)
        right = list(sentence2)
        parsed = self.parse_many([*left, *right])
        return list(zip(parsed[: len(left)], parsed[len(left):]))


@lru_cache(maxsize=8192)
def normalize_number(value: str) -> Optional[float]:
    value = value.casefold().replace(",", "").strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        return float(value)
    small = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "hundred": 100, "thousand": 1000, "million": 1_000_000, "billion": 1_000_000_000}
    if value in small:
        return float(small[value])
    return None


def token_numbers(sentence: ParsedSentence) -> list[tuple[int, float]]:
    return [(token.index, number) for token in sentence.tokens if (number := normalize_number(token.text)) is not None]
