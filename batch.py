"""Run-level exports. Raw decisions stay separate from manual overrides."""

import json
import pandas as pd
import torch
from PIL import Image
from vision.assignment import build_assignment


def batch(run, manifest):
    rows = []
    for key, (name, digest) in manifest.items():
        d = run / key
        pointer = d / "latest.txt"
        label = pointer.read_text().strip() if pointer.exists() else "auto"
        if label != "auto" and (
            not label.startswith("manual_") or "/" in label or ".." in label
        ):
            raise ValueError("Invalid reference directory")
        folder = d / label
        try:
            t = torch.load(folder / "refs.pt", map_location="cpu", weights_only=True)
            if t.shape != (10, 1, 32, 128):
                raise ValueError("Invalid tensor shape")
            layout = [dict(text="word " * 5)] * 2
            for style in ("fixed", "varied"):
                out = folder / "layouts" / style
                build_assignment(
                    t, layout, out, varied=style == "varied", reference=True
                )
                with Image.open(out / "page_001.png") as im:
                    assert im.size == (1240, 1754)
                    im.verify()
            rows.append([key, name, label, 2, "ok"])
        except (OSError, ValueError, RuntimeError, AssertionError) as error:
            rows.append([key, name, label, 0, str(error)])
    df = pd.DataFrame(
        rows, columns=["photo", "input", "source", "verified_pages", "status"]
    )
    df.to_csv(run / "pages.csv", index=False)
    return df


def evaluate(run, manifest):
    rows = []
    for key, (name, digest) in manifest.items():
        d = run / key
        auto = d / "auto"
        present = (auto / "refs.pt").exists()
        marks = (
            (d / "marks.txt").read_text().strip()
            if (d / "marks.txt").exists()
            else "?" * 10
        )
        if not present:
            marks = "0" * 10
        if len(marks) != 10 or set(marks) - set("10?"):
            raise ValueError("Invalid marks for " + key)
        state = "fail" if "0" in marks else "pending" if "?" in marks else "pass"
        rows.append(
            [
                key,
                name,
                digest,
                present,
                marks,
                marks.count("1"),
                marks.count("?"),
                state,
                (d / "latest.txt").exists(),
            ]
        )
    frame = pd.DataFrame(
        rows,
        columns=[
            "photo",
            "input",
            "sha256",
            "extracted",
            "marks",
            "correct",
            "pending",
            "auto",
            "manual",
        ],
    )
    unique = frame.drop_duplicates("sha256")
    n = len(unique)
    message = f"{n} distinct inputs. {unique.pending.sum()} unchecked word slots."
    if not unique.pending.sum():
        message += f" Correct slots {unique.correct.sum()/(10*n):.2%}. Complete sets {(unique.auto=='pass').mean():.2%}."
    frame.to_csv(run / "segmentation.csv", index=False)
    (run / "evaluation.html").write_text(
        '<meta charset="utf-8"><h1>V9.1 automatic evaluation</h1><p>'
        + message
        + "</p>"
        + frame.to_html(index=False)
    )
    print(message)
    return frame
