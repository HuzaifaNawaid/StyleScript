"""Independent automatic style similarity for EV-04 (M3-T8).

Hand-crafted handwriting descriptors, with no trained network: stroke width, slant, ink tone,
vertical ink profile and gradient direction histogram. It never uses the Writer Check or the
Style Encoder, so it is independent of training.
"""

import argparse
from itertools import permutations
import json
from math import pi
from pathlib import Path

import torch

from data.loader import load_config
from data.preprocess import preprocess_word
from evaluation.human_study import rate_summary


def mean_run(ink, dim):
    runs = ink.diff(dim=dim, prepend=torch.zeros_like(ink.narrow(dim, 0, 1)))
    starts = int((runs > 0).sum())
    return float(ink.sum()) / starts if starts else 0.0


def word_features(image, cfg):
    if image.shape != (1, cfg["canvas_h"], cfg["canvas_w"]) or image.dtype != torch.float32:
        raise ValueError(f"Style features expect float32 word images [1,{cfg['canvas_h']},{cfg['canvas_w']}].")
    darkness = (1 - image[0]).div(2).clamp(0, 1)
    ink = darkness > cfg["style_eval_ink_threshold"]
    if not ink.any():
        raise ValueError("A word image has no ink.")
    rows, cols = ink.nonzero(as_tuple=True)
    top, bottom = int(rows.min()), int(rows.max()) + 1
    y, x = rows.float(), cols.float()
    slant = float(((x - x.mean()) * (y - y.mean())).mean() / (y.var(unbiased=False) + 1e-6))
    profile = ink[top:bottom].float().sum(dim=1)
    bins = cfg["style_eval_profile_bins"]
    profile = torch.nn.functional.interpolate(profile[None, None], size=bins, mode="linear", align_corners=False)[0, 0]
    gy, gx = torch.gradient(darkness)
    magnitude = (gx.square() + gy.square()).sqrt()
    angle = torch.atan2(gy, gx).remainder(pi)
    directions = cfg["style_eval_direction_bins"]
    index = (angle / pi * directions).long().clamp(max=directions - 1)
    histogram = torch.zeros(directions).index_add_(0, index.flatten(), magnitude.flatten())
    tone = darkness[ink]
    return torch.cat((
        torch.tensor([mean_run(ink.float(), 1), mean_run(ink.float(), 0), slant,
                      float(tone.mean()), float(tone.std(unbiased=False)), float(ink[top:bottom].float().mean())]),
        profile / profile.sum(), histogram / histogram.sum(),
    ))


def writer_descriptor(images, cfg):
    if images.ndim != 4 or images.shape[0] < 1:
        raise ValueError("A writer descriptor needs word images [N,1,H,W] with N >= 1.")
    return torch.stack([word_features(image, cfg) for image in images]).mean(dim=0)


def standardize(descriptors):
    stacked = torch.stack(list(descriptors.values()))
    mean, std = stacked.mean(dim=0), stacked.std(dim=0, unbiased=False).clamp_min(1e-6)
    return {name: (value - mean) / std for name, value in descriptors.items()}


def two_choice(real, generated, z):
    """For writer A and other writer O: is A's generated set closer to A's real set than O's is? Ties count as wrong."""
    if set(real) != set(generated) or len(real) < 2:
        raise ValueError("Give real and generated descriptors for the same two or more writers.")
    scaled = standardize({**{("real", k): v for k, v in real.items()}, **{("gen", k): v for k, v in generated.items()}})

    def similarity(real_writer, generated_writer):
        pair = scaled[("real", real_writer)], scaled[("gen", generated_writer)]
        return float(torch.nn.functional.cosine_similarity(*pair, dim=0))

    trials = list(permutations(sorted(real), 2))
    hits = sum(similarity(writer, writer) > similarity(writer, other) for writer, other in trials)
    return {"writers": len(real), "trials": len(trials), **rate_summary(hits, len(trials), z),
            "chance_percent": 50.0,
            "note": "Trials reuse writers, so they are not independent; the Wilson interval is descriptive."}


def split_half_baseline(real_images, cfg):
    """Sanity check on real data only: does the measure tell writers apart using two halves of each writer?"""
    first, second = {}, {}
    for writer, images in real_images.items():
        if len(images) < 2:
            raise ValueError(f"Writer {writer} needs at least two real images for the split-half baseline.")
        first[writer] = writer_descriptor(images[0::2], cfg)
        second[writer] = writer_descriptor(images[1::2], cfg)
    return two_choice(first, second, cfg["study_wilson_z"])


def style_similarity(real_images, generated_images, cfg):
    real = {writer: writer_descriptor(images, cfg) for writer, images in real_images.items()}
    generated = {writer: writer_descriptor(images, cfg) for writer, images in generated_images.items()}
    return {"method": "handcrafted-descriptor-cosine", "generated_vs_real": two_choice(real, generated, cfg["study_wilson_z"]),
            "real_split_half_baseline": split_half_baseline(real_images, cfg)}


def load_folder(folder, cfg):
    """One sub-folder per writer ID holding word PNGs."""
    sets = {}
    for writer in sorted(path for path in Path(folder).iterdir() if path.is_dir()):
        files = sorted(writer.glob("*.png"))
        if files:
            sets[writer.name] = torch.stack([preprocess_word(path, cfg)[0] for path in files])
    return sets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--real", required=True, help="Folder with one sub-folder of real word PNGs per writer")
    parser.add_argument("--generated", required=True, help="Folder with one sub-folder of generated word PNGs per writer")
    parser.add_argument("--out", required=True, help="Result JSON path in restricted storage")
    args = parser.parse_args()
    cfg = load_config(args.config)
    result = style_similarity(load_folder(args.real, cfg), load_folder(args.generated, cfg), cfg)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
