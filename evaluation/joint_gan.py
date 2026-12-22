"""Held-out Reader evaluation and fixed-seed StyleScript GAN review evidence."""

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from data.loader import collate_words
from data.smoke_loader import atomic_json
from evaluation.metrics import edit_distance
from models.reader import decode_ctc
from models.text_encoder import encode_word
from train import evaluating


def _grid(rows, headings):
    width, height = 128, 32
    image = Image.new("L", (width * len(headings), 20 + (height + 18) * len(rows)), 255)
    draw = ImageDraw.Draw(image)
    for column, name in enumerate(headings):
        draw.text((column * width + 4, 4), name, fill=0)
    for row, (label, images) in enumerate(rows):
        top = 20 + row * (height + 18)
        draw.text((4, top), label, fill=0)
        for column, tensor in enumerate(images):
            pixels = tensor.squeeze(0).clamp(-1, 1).add(1).mul(127.5).round().byte().cpu().numpy()
            image.paste(Image.fromarray(pixels), (column * width, top + 16))
    return image


def _decode(reader, images):
    return decode_ctc(reader(images)[0].cpu())


def _conditioning_evidence(gan, examples, other_refs, writer_pair):
    """EV-05 uses ten noise seeds; style swaps reuse an identical text and noise tensor."""
    variation_rows, per_word = [], []
    for text, refs in examples.items():
        ids, _, mask = encode_word(text, gan.cfg)
        ids, mask = ids.to(gan.device)[None], mask.to(gan.device)[None]
        style = gan.style_encoder(refs.to(gan.device)[None])
        noise = torch.cat([gan.noise(1, torch.Generator().manual_seed(seed)) for seed in range(10)])
        outputs = gan.generator(ids.expand(10, -1), mask.expand(10, -1), style.expand(10, -1), noise)
        first = gan.generator(ids, mask, style, noise[:1])
        repeat_noise = gan.noise(1, torch.Generator().manual_seed(0))
        repeat = gan.generator(ids, mask, style, repeat_noise)
        pixels = outputs.flatten(1)
        distance = torch.pdist(pixels, p=1).mean().item() / pixels.shape[1]
        readings = _decode(gan.reader, outputs)
        per_word.append({"word": text, "mean_pairwise_pixel_mae": distance,
                         "repeat_seed_exact": torch.equal(first, repeat),
                         "reader_exact": sum(word == text for word in readings), "reader_predictions": readings})
        variation_rows.append((text, outputs.cpu()))
    swap_rows, swaps = [], []
    if other_refs is not None:
        a_refs, b_refs = other_refs
        styles = gan.style_encoder(torch.stack((a_refs, b_refs)).to(gan.device))
        for text in list(examples)[:4]:
            ids, _, mask = encode_word(text, gan.cfg)
            noise = gan.noise(1, torch.Generator().manual_seed(0)).expand(2, -1, -1)
            images = gan.generator(ids.to(gan.device).expand(2, -1), mask.to(gan.device).expand(2, -1),
                                   styles, noise)
            swaps.append({"word": text, "pixel_mae": images[0].sub(images[1]).abs().mean().item(),
                          "reader_predictions": _decode(gan.reader, images)})
            swap_rows.append((text, images.cpu()))
    evidence = {"variation": per_word, "variation_seeds": list(range(10)),
                "style_swap_writers": writer_pair, "style_swaps": swaps}
    grids = {"variation": _grid(variation_rows, [f"Seed {seed}" for seed in range(10)])}
    if swap_rows:
        grids["style_swaps"] = _grid(swap_rows, [f"Writer {writer}" for writer in writer_pair])
    return evidence, grids


@torch.inference_mode()
def evaluate_joint(gan, data, batch_size, *, workers=0):
    seed = gan.cfg["joint_gan"]["seed"]
    loader = DataLoader(data.val, batch_size=batch_size, sampler=data.val_indices, collate_fn=collate_words,
                        generator=torch.Generator().manual_seed(seed), num_workers=workers)
    rng = torch.Generator().manual_seed(seed)
    rows, failures, examples, writer_refs = [], [], {}, {}
    counts = dict(samples=0, edits=0, ground_truth_edits=0, characters=0, exact=0,
                  ground_truth_exact=0, saturation=0.0)
    targets = {word.word_id: word for word in data.val.targets}
    with evaluating(gan.generator, gan.style_encoder):
        for batch in loader:
            refs, real, _, _, _, labels, sample_ids = batch
            if labels is not None:
                raise ValueError("Joint validation expects held-out writers without Writer Check indices.")
            fake = gan.synthesize(gan.batch_to_device(batch), gan.noise(len(refs), rng))
            if not torch.isfinite(fake).all():
                raise FloatingPointError("Nonfinite generated validation images.")
            counts["saturation"] += fake.abs().ge(0.99).float().mean((1, 2, 3)).sum().item()
            predictions, ground_truth = _decode(gan.reader, fake), _decode(gan.reader, real.to(gan.device))
            for index, (generated, prediction, actual, (word_id, _)) in enumerate(
                zip(fake.cpu(), predictions, ground_truth, sample_ids)
            ):
                word = targets[word_id]
                text = word.text
                errors = edit_distance(text, prediction)
                counts["samples"] += 1
                counts["characters"] += len(text)
                counts["edits"] += errors
                counts["ground_truth_edits"] += edit_distance(text, actual)
                counts["exact"] += prediction == text
                counts["ground_truth_exact"] += actual == text
                if len(examples) < 10:
                    examples.setdefault(text, refs[index].clone())
                if len(writer_refs) < 2:
                    writer_refs.setdefault(word.writer, refs[index].clone())
                candidate = (f"{text} / {prediction or '(blank)'}", (real[index].clone(), generated.clone()))
                if len(rows) < 12:
                    rows.append(candidate)
                if errors:
                    failures.append((errors / len(text), word_id, candidate))
                    failures = sorted(failures, key=lambda row: (-row[0], row[1]))[:12]
        writer_pair = list(writer_refs)
        refs_pair = list(writer_refs.values()) if len(writer_pair) == 2 else None
        evidence, grids = _conditioning_evidence(gan, examples, refs_pair, writer_pair)
    grids["samples"] = _grid(rows, ["Real", "Generated"])
    if failures:
        grids["failures"] = _grid([item[2] for item in failures], ["Real", "Generated"])
    return {
        "reader_cer": counts["edits"] / counts["characters"],
        "reader_exact_accuracy": counts["exact"] / counts["samples"],
        "real_reader_cer": counts["ground_truth_edits"] / counts["characters"],
        "real_reader_exact_accuracy": counts["ground_truth_exact"] / counts["samples"],
        "generated_saturation": counts["saturation"] / counts["samples"],
        "validation_samples": counts["samples"], "total_characters": counts["characters"],
        "character_edits": counts["edits"], "exact_matches": counts["exact"],
        "failure_ids": [item[1] for item in failures], **evidence,
    }, grids


def publish_validation(out, epoch, step, scores, grids, writer):
    folder = out / "validation" / f"epoch-{epoch:05d}"
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder / "metrics.json", scores)
    for key, grid in grids.items():
        grid.save(folder / f"{key}.png")
        if writer is not None:
            writer.add_image(f"Validation/{key}", torch.from_numpy(np.array(grid))[None], step)
    if writer is not None:
        for key, value in scores.items():
            if isinstance(value, (int, float)):
                writer.add_scalar(f"Validation/{key}", value, step)
        writer.flush()
