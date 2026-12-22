"""Shared notebook and standalone reference export."""

from pathlib import Path
import json
import torch
from PIL import Image
import numpy as np
from vision.consensus import ConsensusCutter as WordCutter
from vision.page_builder import PageBuilder, PageLayout

cutter = WordCutter(canvas_h=32, canvas_w=128, num_refs=10)


def export(photo, folder, boxes=None):
    refs, preview, report = cutter.cut(photo, boxes)
    assert refs.shape == (10, 1, 32, 128) and refs.dtype == torch.float32
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    torch.save(refs, folder / "refs.pt")
    Image.fromarray(preview).save(folder / "selected.png")
    grid = refs[:, 0].reshape(5, 2, 32, 128).permute(0, 2, 1, 3).reshape(160, 256)
    Image.fromarray(((grid.numpy() + 1) * 127.5).round().astype("uint8")).resize(
        (768, 480)
    ).save(folder / "review.png")
    (folder / "report.json").write_text(json.dumps(report, indent=2))
    return refs


def pages(words, folder):
    breaks = [0] * (len(words) + 1)
    breaks[len(words) // 2] = 1
    for name, layout in [
        (
            "fixed",
            PageLayout(
                baseline_jitter=0, spacing_jitter=0, size_jitter=0, rotation_deg=0
            ),
        ),
        ("varied", PageLayout()),
    ]:
        builder = PageBuilder(canvas_h=32, canvas_w=128, layout=layout)
        page = builder.build(words, breaks, 42)
        assert np.array_equal(page, builder.build(words, breaks, 42))
        Image.fromarray(page).save(Path(folder) / (name + ".png"), dpi=(150, 150))


def log_inspector(writer, step, real_logits, fake_logits):
    from models.discriminator import inspector_metrics

    metrics = inspector_metrics(real_logits.detach(), fake_logits.detach())
    if metrics["fake_hinge"] < 1e-6:
        metrics.pop("real_to_fake_hinge_ratio", None)
    for key, value in metrics.items():
        writer.add_scalar("Inspector/" + key, value, step)
