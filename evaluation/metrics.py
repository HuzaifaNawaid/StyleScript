"""Character error rate shared by Reader S2 and later evaluation (SRS §10.4)."""


def normalize(text: str) -> str:
    return " ".join(text.split())


def edit_distance(reference: str, hypothesis: str) -> int:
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
    raise NotImplementedError("M1-T8")
