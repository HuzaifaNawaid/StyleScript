"""Match only verified pixels and source coordinates. No decisions during detection."""

from pathlib import Path
import hashlib, json
import numpy as np
from PIL import Image


def fingerprints(folder):
    boxes = json.loads((folder / "report.json").read_text())["selected"]
    with Image.open(folder / "review.png") as im:
        pix = np.asarray(im.convert("L"))
    if pix.shape != (480, 768) or len(boxes) != 10:
        raise ValueError("Unexpected review grid")
    for j, b in enumerate(boxes):
        x, y = 384 * (j % 2), 96 * (j // 2)
        yield hashlib.sha256(
            str(b["xywh"]).encode() + pix[y : y + 96, x : x + 384].tobytes()
        ).hexdigest()


def apply_reviews(run, manifest, archive):
    if not archive.is_file():
        print("No private review file. Use section 06.")
        return
    records = json.loads(archive.read_text())
    for key, (_, digest) in manifest.items():
        folder = run / key
        if not (folder / "auto/review.png").exists():
            print(key, "No automatic grid. Manual review required.")
            continue
        reviewed = records.get(digest, {})
        path = folder / "marks.txt"
        old = path.read_text().strip() if path.exists() else "?" * 10
        if len(old) != 10 or set(old) - set("01?"):
            raise ValueError("Invalid marks")
        ids = list(fingerprints(folder / "auto"))
        marks = "".join(
            (
                old[j]
                if old[j] != "?"
                else reviewed.get(f, "?") if ids.count(f) == 1 else "?"
            )
            for j, f in enumerate(ids)
        )
        if marks != old:
            path.write_text(marks)
        print(key, marks, "Review in 06" if "?" in marks else "checked")
