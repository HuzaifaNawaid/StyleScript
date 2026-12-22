"""Bridge for teammates who supply an inference function or an ordered tensor."""

import torch
from vision.assignment import tokens, build_assignment


def validate_words(words, blocks):
    if not isinstance(words, torch.Tensor):
        raise TypeError("Expected a PyTorch tensor.")
    if words.ndim != 4 or words.shape[:2] != (len(tokens(blocks)), 1):
        raise ValueError("Expected one grayscale image per token in [N,1,H,W].")
    if (
        not words.is_floating_point()
        or not torch.isfinite(words).all()
        or words.min() < -1
        or words.max() > 1
    ):
        raise ValueError("Use finite floats between -1 and +1.")
    return words.detach().cpu()


def generate_document(predict, refs, blocks, folder, **settings):
    if refs.shape != (10, 1, 32, 128):
        raise ValueError("Expected ten reference words.")
    with torch.inference_mode():
        words = predict(tokens(blocks), refs.unsqueeze(0))
    return build_assignment(validate_words(words, blocks), blocks, folder, **settings)
