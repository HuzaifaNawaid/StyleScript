"""CNN+CTC Reader Check and the 200-word S2 smoke test."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from torch import nn

from data.loader import IAMWordDataset, iam_root, load_config
from data.smoke_loader import atomic_json, development_split
from evaluation.metrics import corpus_character_counts


S2_SAMPLE_COUNT = 200


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(96, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(128, 128, (2, 3), padding=(0, 1)), nn.BatchNorm2d(128), nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Conv1d(128, 128, 3, padding=1), nn.ReLU(), nn.Conv1d(128, 27, 1),
        )

    def forward(self, image):
        if image.ndim != 4 or image.shape[1:] != (1, 32, 128) or image.dtype != torch.float32:
            raise ValueError("Reader expects float32 word images [B,1,32,128].")
        logits = self.classifier(self.encoder(image).squeeze(2))
        # Favor CTC blank in columns with no nearby ink, including white right padding.
        ink = nn.functional.max_pool2d(1 - image, (32, 4)).squeeze(2)
        nearby_ink = nn.functional.max_pool1d(ink, 5, stride=1, padding=2)
        blank_bias = 4 * (1 - nearby_ink / 0.35).clamp(0, 1)
        logits = torch.cat((logits[:, :1] + blank_bias, logits[:, 1:]), dim=1)
        input_lengths = torch.full((image.shape[0],), 32, dtype=torch.long)
        return logits.log_softmax(dim=1).permute(2, 0, 1).contiguous(), input_lengths

    def reader_loss(self, images, ids, lengths):
        log_probs, input_lengths = self(images)
        lengths = lengths.detach().cpu()
        if ids.shape != (images.shape[0], 10) or ids.dtype != torch.long:
            raise ValueError("Reader text IDs must be int64 [B,10].")
        if (
            lengths.shape != input_lengths.shape or lengths.dtype != torch.long
            or not ((1 <= lengths) & (lengths <= 10)).all()
        ):
            raise ValueError("Reader text lengths must be int64 [B] in 1 through 10.")
        positions = torch.arange(ids.shape[1], device=ids.device)
        targets = ids[positions < lengths.to(ids.device)[:, None]].to(images.device)
        if not ((1 <= targets) & (targets <= 26)).all():
            raise ValueError("CTC targets require a-z IDs in the declared word length.")
        return nn.functional.ctc_loss(
            log_probs, targets, input_lengths, lengths, blank=0, zero_infinity=True,
        )


_frozen_reader = None


def load_frozen_reader(checkpoint, device="cpu", *, bind_loss=True):
    """Load a checkpoint in evaluation mode while allowing gradients to its inputs."""
    global _frozen_reader
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Reader()
    model.load_state_dict(state["model"])
    model.to(device).eval().requires_grad_(False)
    if bind_loss:
        _frozen_reader = model
    return model


def reader_loss(images, ids, lengths, *, reader=None):
    model = _frozen_reader if reader is None else reader
    if model is None:
        raise RuntimeError("Load a frozen Reader checkpoint before using reader_loss.")
    return model.reader_loss(images, ids, lengths)


def decode_ctc(log_probs):
    """Collapse adjacent repeats before discarding CTC blanks."""
    sequences = log_probs.argmax(2).transpose(0, 1).tolist()
    return [
        "".join(chr(96 + token) for index, token in enumerate(sequence)
                if token and (index == 0 or token != sequence[index - 1]))
        for sequence in sequences
    ]


def select_s2_targets(root, manifest, cfg, t5_dir):
    root = iam_root(root)
    manifest = Path(manifest)
    _, split_hash = development_split(manifest, manifest.with_name("manifest_val.csv"), cfg)
    t5_dir = Path(t5_dir)
    s1 = json.loads((t5_dir / "loader_report.json").read_text(encoding="utf-8"))
    audit_bytes = (t5_dir / "ink_audit.json").read_bytes()
    audit = json.loads(audit_bytes)
    if (
        s1["split_hash"] != split_hash or not s1["s1_contract_passed"] or not s1["item_t01_passed"]
        or audit["split_hash"] != split_hash or audit["root"] != str(root)
        or audit["counts"] != s1["ink_audit"]
    ):
        raise ValueError("Use a passing T5 report and ink audit for this IAM root and split.")
    seed = cfg["reader_s2_seed"]
    dataset = IAMWordDataset(
        manifest, "train", cfg, root=root, seed=seed, invalid_ids=audit["exclusions"]["train"],
    )
    if len(dataset) < S2_SAMPLE_COUNT:
        raise ValueError(f"S2 requires {S2_SAMPLE_COUNT} eligible training images, found {len(dataset)}.")
    indices = random.Random(seed).sample(range(len(dataset)), S2_SAMPLE_COUNT)
    words = [dataset.targets[index] for index in indices]
    images, ids, lengths = zip(*(dataset.target_item(index) for index in indices))
    inputs = torch.stack(images), torch.stack(ids), torch.tensor(lengths, dtype=torch.long)
    return words, inputs, split_hash, sha256(audit_bytes).hexdigest()


@torch.no_grad()
def evaluate_fit(model, images, references, batch_size):
    model.eval()
    predictions = [
        prediction for batch in images.split(batch_size) for prediction in decode_ctc(model(batch)[0])
    ]
    edits, characters = corpus_character_counts(zip(references, predictions))
    return edits, characters, predictions


def check_frozen_gradient(model, images, ids, lengths):
    probe = images[:4].detach().requires_grad_(True)
    loss = model.reader_loss(probe, ids[:4], lengths[:4])
    gradient, = torch.autograd.grad(loss, probe)
    norm = float(torch.linalg.vector_norm(gradient))
    finite = bool(torch.isfinite(loss) and torch.isfinite(gradient).all())
    frozen = not model.training and all(
        parameter.grad is None and not parameter.requires_grad for parameter in model.parameters()
    )
    return {"passed": finite and frozen and norm > 0, "finite": finite, "reader_frozen": frozen,
            "input_gradient_norm": norm if finite else None}


def save_smoke_checkpoint(path, state):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        torch.save(state, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def run_s2(root, manifest, cfg, t5_dir, out_dir, *, device=None):
    """Fit and score only the seeded S2 training subset."""
    seed, batch_size = cfg["reader_s2_seed"], cfg["reader_s2_batch_size"]
    max_epochs, target = cfg["reader_s2_max_epochs"], cfg["reader_s2_cer_target"]
    lr = cfg["reader_s2_lr"]
    if min(batch_size, max_epochs) < 1 or not 0 <= target < 1 or not lr > 0:
        raise ValueError("Use positive S2 batch size, epoch limit and learning rate, and a CER target in [0,1).")
    words, (images, ids, lengths), split_hash, audit_hash = select_s2_targets(root, manifest, cfg, t5_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path, checkpoint_path = out_dir / "s2_report.json", out_dir / "s2_best.pt"
    identity = {
        "split_hash": split_hash, "ink_audit_sha256": audit_hash, "seed": seed,
        "batch_size": batch_size, "max_epochs": max_epochs, "cer_target": target, "learning_rate": lr,
        "canvas": [cfg["canvas_h"], cfg["canvas_w"]], "ink_margin": cfg.get("ink_margin", 2),
        "word_ids": [word.word_id for word in words],
    }
    if report_path.is_file():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if (
            previous["settings"] == identity and checkpoint_path.is_file()
            and sha256(checkpoint_path.read_bytes()).hexdigest() == previous["checkpoint_sha256"]
        ):
            print("Reusing saved S2 evidence for this training subset and settings.", flush=True)
            return previous
        raise ValueError("This S2 folder contains evidence from another run. Use a new output folder.")

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = Reader().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    images, ids = images.to(device), ids.to(device)
    references = [word.text for word in words]
    best, best_state, best_epoch = float("inf"), None, 0
    history = []
    started = perf_counter()
    print(f"S2 fits {len(words)} seeded training words on {device}. CER target is at most {target:.1%}.", flush=True)
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        for indices in torch.randperm(len(words), generator=generator).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = model.reader_loss(images[indices], ids[indices], lengths[indices])
            if not torch.isfinite(loss):
                raise RuntimeError(f"S2 Reader loss became nonfinite in epoch {epoch}.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        edits, characters, _ = evaluate_fit(model, images, references, batch_size)
        score = edits / characters
        entry = {"epoch": epoch, "loss": total_loss / len(words), "fit_cer": score}
        history.append(entry)
        if score < best:
            best, best_epoch = score, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or score <= target or epoch == max_epochs:
            print(f"Epoch {epoch:03d} | CTC loss {entry['loss']:.4f} | fit CER {score:.2%}", flush=True)
        if score <= target:
            break

    save_smoke_checkpoint(checkpoint_path, {
        "model": best_state, "settings": identity, "epoch": best_epoch, "fit_cer": best,
    })
    frozen = load_frozen_reader(checkpoint_path, device, bind_loss=False)
    gradient = check_frozen_gradient(frozen, images, ids, lengths)
    edits, characters, predictions = evaluate_fit(frozen, images, references, batch_size)
    report = {
        "settings": identity, "device": str(device), "fit_words": len(words),
        "epochs_run": len(history), "best_epoch": best_epoch, "fit_cer": edits / characters,
        "character_edits": edits, "reference_characters": characters, "s2_cer_passed": edits / characters <= target,
        "t03_gradient_passed": gradient["passed"], "t03": gradient,
        "checkpoint_sha256": sha256(checkpoint_path.read_bytes()).hexdigest(),
        "elapsed_seconds": perf_counter() - started,
        "examples": [
            {"word_id": word.word_id, "reference": word.text, "prediction": prediction}
            for word, prediction in list(zip(words, predictions))[:12]
        ],
        "failure_examples": [
            {"word_id": word.word_id, "reference": word.text, "prediction": prediction}
            for word, prediction in zip(words, predictions) if word.text != prediction
        ][:12],
        "history": history,
    }
    atomic_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root")
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True, help="T4 manifest_train.csv")
    parser.add_argument("--t5-dir", required=True, help="Directory with the passing S1 report and ink audit")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    report = run_s2(args.root, args.manifest, load_config(args.config), args.t5_dir, args.out_dir)
    summary = {name: report[name] for name in (
        "device", "fit_words", "epochs_run", "best_epoch", "fit_cer", "character_edits",
        "reference_characters", "s2_cer_passed", "t03_gradient_passed", "elapsed_seconds",
    )}
    print(json.dumps(summary, indent=2))
    print(f"S2 report: {Path(args.out_dir) / 's2_report.json'}")


if __name__ == "__main__":
    main()
