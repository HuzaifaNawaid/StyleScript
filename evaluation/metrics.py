"""Shared Levenshtein CER and WER (SRS §10.4)."""

from typing import NamedTuple


def normalize(text: str) -> str:
    return " ".join(text.split())


def edit_distance(reference, hypothesis) -> int:
    if len(hypothesis) > len(reference):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for row, ref_char in enumerate(reference, start=1):
        current = [row]
        for column, hyp_char in enumerate(hypothesis, start=1):
            current.append(min(
                previous[column] + 1,
                current[column - 1] + 1,
                previous[column - 1] + (ref_char != hyp_char),
            ))
        previous = current
    return previous[-1]


def corpus_character_counts(readings) -> tuple[int, int]:
    edits = characters = 0
    for reference, hypothesis in readings:
        reference, hypothesis = normalize(reference), normalize(hypothesis)
        edits += edit_distance(reference, hypothesis)
        characters += len(reference)
    return edits, characters


def cer(ref: str, hyp: str) -> float:
    edits, characters = corpus_character_counts([(ref, hyp)])
    return edits / characters if characters else float(edits)


def wer(ref: str, hyp: str) -> float:
    reference, hypothesis = normalize(ref).split(), normalize(hyp).split()
    edits = edit_distance(reference, hypothesis)
    return edits / len(reference) if reference else float(edits)


class EditCounts(NamedTuple):
    character_edits: int
    reference_characters: int
    word_edits: int
    reference_words: int
    exact_matches: int
    responses: int


def transcription_counts(ref: str, hyp: str) -> EditCounts:
    reference, hypothesis = normalize(ref), normalize(hyp)
    ref_words, hyp_words = reference.split(), hypothesis.split()
    return EditCounts(edit_distance(reference, hypothesis), len(reference),
                      edit_distance(ref_words, hyp_words), len(ref_words), int(reference == hypothesis), 1)
