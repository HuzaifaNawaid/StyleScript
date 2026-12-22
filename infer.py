"""StyleScript inference: reference photo and text to a handwritten page (M3-T5, FR-01, FR-04, FR-08, FR-10)."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from pickle import UnpicklingError
import random
from subprocess import SubprocessError
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch
import yaml

from data.loader import load_config
from models.generator import load_generator
from models.style_encoder import load_style_encoder
from models.text_encoder import encode_word, parse_text


NOTICE = (
    "StyleScript writes typed text in the handwriting style of a reference photo.\n"
    "Use it only with your own handwriting, or with the writer's written or recorded permission.\n"
    "Signatures are not supported. The photo is processed locally and is not stored by this program."
)


class PipelineError(RuntimeError):
    pass


def confirm_consent(confirmed, ask=input):
    print(NOTICE, flush=True)
    if confirmed:
        return "flag"
    answer = ask("Type yes to confirm this is your handwriting or you have the writer's permission: ")
    if answer.strip().lower() != "yes":
        raise PipelineError("Consent was not confirmed. Nothing was processed.")
    return "prompt"


def read_text(text, text_file):
    if text_file is None:
        return text
    try:
        return Path(text_file).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise PipelineError(f"Could not read the text file as UTF-8: {error}") from error


def words_and_breaks(lines):
    """Flatten lines into words and the Page Builder's N+1 newline counts."""
    words, breaks, pending = [], [], 0
    for number, line in enumerate(lines):
        if number:
            pending += 1
        for word in line:
            words.append(word)
            breaks.append(pending)
            pending = 0
    return words, breaks + [pending]


def load_pipeline_checkpoint(ckpt_dir, cfg, device):
    path = Path(ckpt_dir) / cfg.get("infer_checkpoint_name", "stylescript_infer.pt")
    if not path.is_file():
        raise PipelineError(f"Checkpoint not found: {path}. Pass --ckpt with the folder that holds it.")
    try:
        saved_cfg = load_config(path.with_name("stylescript_infer.yaml"))
        contract_keys = ("canvas_h", "canvas_w", "max_len", "num_refs", "emb_dim", "noise_dim", "style_dim",
                         "style_groupnorm_groups", "style_leaky_slope", "split_hash")
        if any(cfg[key] != saved_cfg[key] for key in contract_keys):
            raise ValueError("The requested configuration differs from the exported inference configuration.")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if set(state) != {"style_encoder", "generator"}:
            raise ValueError("Expected exactly the style_encoder and generator state dictionaries.")
        generator = load_generator(state["generator"], saved_cfg, device)
        encoder = load_style_encoder(state["style_encoder"], saved_cfg, device)
    except (KeyError, RuntimeError, ValueError, OSError, EOFError, UnpicklingError) as error:
        raise PipelineError(f"Checkpoint {path.name} is unreadable or has incompatible weights/configuration: {error}") from error
    return encoder, generator, {"file": path.name, "sha256": sha256(path.read_bytes()).hexdigest()}


def export_inference(joint_checkpoint, folder):
    """Publish the exact two-model handoff from a saved joint checkpoint to a new folder."""
    from train import atomic_save

    state = torch.load(joint_checkpoint, map_location="cpu", weights_only=True)
    cfg = state["identity"]["model_config"]
    models = {key: state["models"][key] for key in ("style_encoder", "generator")}
    if state["step"] < 1:
        raise ValueError("Export requires a completed joint optimizer update.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    saved_cfg = {
        **cfg, "split_hash": state["identity"]["artifacts"]["split_hash"],
        "infer_checkpoint_name": "stylescript_infer.pt",
    }
    path = folder / saved_cfg["infer_checkpoint_name"]
    atomic_save(path, models)
    (folder / "stylescript_infer.yaml").write_text(yaml.safe_dump(saved_cfg), encoding="utf-8")
    return path


@torch.inference_mode()
def generate_document_words(tokens, refs, encoder, generator, seed):
    """Return ordered CPU float32 [N,1,32,128] words for V9.1 given approved reference crops."""
    tokens = tuple(tokens)
    if not tokens:
        raise ValueError("Expected at least one document token.")
    for token in tokens:
        encode_word(token, {"max_len": generator.max_len})
    check_shape(refs, (encoder.num_refs, 1, 32, 128), "reference crops")
    if not torch.isfinite(refs).all() or refs.min() < -1 or refs.max() > 1:
        raise ValueError("Reference crops must be finite and in [-1, 1].")
    style = encoder(refs.to(next(encoder.parameters()).device)[None])
    seeds = [random.Random(f"{seed}:{index}").randrange(2**31) for index in range(len(tokens))]
    words = torch.stack([generator.generate_word(token, style, noise_seed) for token, noise_seed in zip(tokens, seeds)])
    if not torch.isfinite(words).all():
        raise ValueError("Generated document contains nonfinite pixels.")
    return words.cpu()


def check_shape(tensor, shape, what):
    if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape or tensor.dtype != torch.float32:
        found = tuple(tensor.shape) if isinstance(tensor, torch.Tensor) else type(tensor).__name__
        raise PipelineError(f"Wrong tensor shape for {what}: expected float32 {list(shape)}, got {found}.")


def build_components(cfg):
    from vision.page_builder import PageBuilder, PageLayout
    from vision.boundary import BoundaryCutter

    cutter = BoundaryCutter(canvas_h=cfg["canvas_h"], canvas_w=cfg["canvas_w"], num_refs=cfg["num_refs"])
    layout = PageLayout(**cfg.get("page_layout", {}))
    return cutter, PageBuilder(canvas_h=cfg["canvas_h"], canvas_w=cfg["canvas_w"], layout=layout)


def run(reference, text, out, seed, ckpt, cfg, *, cutter, page_builder, consent, device="cpu"):
    out = Path(out)
    if out.suffix.lower() != ".png":
        raise PipelineError("Choose an output path ending in .png.")
    try:
        lines = parse_text(text, cfg)
    except (TypeError, ValueError) as error:
        raise PipelineError(f"Text rejected: {error}") from error
    words, breaks = words_and_breaks(lines)
    encoder, generator, checkpoint = load_pipeline_checkpoint(ckpt, cfg, device)

    try:
        crops, _, cut_report = cutter.cut(reference)
    except FileNotFoundError as error:
        if error.filename == "tesseract":
            raise PipelineError("Install Tesseract and its English language data for the V9.1 Word Cutter.") from error
        raise PipelineError(f"Could not read the reference image: {error}.") from error
    except ImportError as error:
        raise PipelineError("Install the V9.1 vision dependencies from requirements.txt.") from error
    except SubprocessError as error:
        raise PipelineError(f"V9.1 Word Cutter could not complete OCR: {error}") from error
    except ValueError as error:
        raise PipelineError(f"Segmentation failed: {error}") from error
    image_shape = (1, cfg["canvas_h"], cfg["canvas_w"])
    check_shape(crops, (cfg["num_refs"], *image_shape), "reference crops")

    started = perf_counter()
    with torch.no_grad():
        style = encoder(crops.to(device).unsqueeze(0))
    check_shape(style, (1, cfg["style_dim"]), "style vector")

    word_seeds = [random.Random(f"{seed}:{index}").randrange(2**31) for index in range(len(words))]
    images, word_seconds = [], []
    for word, word_seed in zip(words, word_seeds):
        word_started = perf_counter()
        try:
            with torch.no_grad():
                image = generator.generate_word(word, style, word_seed)
        except Exception as error:
            raise PipelineError(f"Inference failed on word {word!r}: {error}") from error
        check_shape(image, image_shape, f"generated word {word!r}")
        if not torch.isfinite(image).all() or image.min() < -1 or image.max() > 1:
            raise PipelineError(f"Inference failed on word {word!r}: output is not finite in [-1, 1].")
        images.append(image.cpu())
        word_seconds.append(perf_counter() - word_started)

    try:
        page = page_builder.build(images, breaks, seed)
    except ValueError as error:
        raise PipelineError(f"Page layout failed: {error}") from error
    if not isinstance(page, np.ndarray) or page.ndim != 2 or page.dtype != np.uint8:
        raise PipelineError("Page Builder must return a 2-D uint8 page.")
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(page).save(out)
    record = {
        "seed": seed, "word_seeds": word_seeds, "words": len(words), "lines": len(lines),
        "checkpoint": checkpoint, "generator": generator.spatial_conditioning, "split_hash": cfg.get("split_hash"),
        "config_sha256": sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest(),
        "consent": consent, "device": str(device), "crops_found": cut_report.get("num_candidates"),
        "seconds_per_word": sum(word_seconds) / len(word_seconds), "seconds_page": perf_counter() - started,
        "output": out.name,
    }
    out.with_suffix(".run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main(argv=None, *, ask=input):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="PNG or JPEG photo of the writer's handwriting")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--text-file")
    parser.add_argument("--out", required=True, help="Output page PNG")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--ckpt", required=True, help="Folder holding the inference checkpoint")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confirm-consent", action="store_true",
                        help="Confirm consent without the interactive prompt")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        consent = confirm_consent(args.confirm_consent, ask)
        text = read_text(args.text, args.text_file)
        cutter, page_builder = build_components(cfg)
        record = run(args.reference, text, args.out, args.seed, args.ckpt, cfg, cutter=cutter,
                     page_builder=page_builder, consent=consent, device=args.device)
    except PipelineError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    print(f"Saved {args.out} ({record['words']} words, seed {args.seed}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
