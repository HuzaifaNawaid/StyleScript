"""Independent checks. Stress cases never enter the volunteer denominator."""

import csv, json, tempfile
from pathlib import Path
import cv2, numpy as np
from PIL import Image
from workflow import cutter


def stress(photo, out):
    out.mkdir(exist_ok=True, parents=True)
    gray = cv2.imread(str(photo), 0)
    w = gray.shape[1]
    short = np.full((460, 900), 255, np.uint8)
    cv2.putText(short, "Only three words", (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, 0, 4)
    cases = {
        "low_light": gray * 0.44,
        "shadow": gray
        * (1 - 0.65 * np.exp(-(((np.linspace(-1, 1, w) - 0.18) / 0.32) ** 2))),
        "blur": cv2.GaussianBlur(gray, (0, 0), 18),
        "blank": short * 0 + 255,
        "too_few": short,
        "corrupt": None,
    }
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        for key, a in cases.items():
            p = Path(temp) / (key + ".png")
            if a is None:
                p.write_bytes(b"bad")
            else:
                Image.fromarray(a.astype("uint8")).save(p)
            try:
                refs, preview, report = cutter.cut(p)
                Image.fromarray(preview).save(out / (key + "_preview.png"))
                grid = (
                    refs[:, 0]
                    .reshape(5, 2, 32, 128)
                    .transpose(1, 2)
                    .reshape(160, 256)
                    .numpy()
                )
                Image.fromarray(((grid + 1) * 127.5).astype("uint8")).resize(
                    (512, 320)
                ).save(out / (key + "_grid.png"))
                rows.append([key, "extracted", "Check ten slots visually"])
            except ValueError as e:
                rows.append([key, "rejected", str(e)])
    with open(out / "stress.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "result", "detail"])
        writer.writerows(rows)
    return rows


def replay(metrics, out):
    from torch.utils.tensorboard import SummaryWriter
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    with open(metrics) as f:
        rows = list(csv.DictReader(f))
    out.mkdir(parents=True, exist_ok=True)
    with SummaryWriter(str(out)) as writer:
        for row in rows:
            for name, v in row.items():
                if name == "step" or (
                    name == "real_to_fake_hinge_ratio"
                    and float(row["fake_hinge"]) < 1e-6
                ):
                    continue
                writer.add_scalar("S5/" + name, float(v), int(row["step"]))
    events = EventAccumulator(str(out)).Reload()
    for name in rows[0]:
        if name == "step":
            continue
        expected = [
            (int(r["step"]), float(r[name]))
            for r in rows
            if name != "real_to_fake_hinge_ratio" or float(r["fake_hinge"]) >= 1e-6
        ]
        if expected:
            values = {x.step: x.value for x in events.Scalars("S5/" + name)}
            if not all(s in values and np.isclose(values[s], v) for s, v in expected):
                raise ValueError(name)
    tags = events.Tags()["scalars"]
    (out / "readback.json").write_text(
        json.dumps(
            dict(source="Historical S5 CSV replay", steps=len(rows), tags=tags),
            indent=2,
        )
    )
    return tags


def segmentation(run, frame, cohort):
    """Report original automatic outcomes independently of manual recovery."""
    from collections import Counter

    unique = frame.drop_duplicates("sha256")
    counts = Counter()
    table = []
    for row in unique.itertuples():
        folder = run / row.photo
        reason = ""
        if not row.extracted:
            path = folder / "status.json"
            reason = (
                json.loads(path.read_text())
                if path.exists()
                else "Missing reference file"
            )
            counts["Extraction failed"] += 1
        elif row.auto == "fail":
            note = folder / "reason.txt"
            reason = (
                note.read_text().strip()
                if note.exists()
                else "Rejected crop, review reason needed"
            )
            counts[reason] += 1
        elif row.auto == "pending":
            counts["Awaiting review"] += 1
        reason = str(reason).replace("|", "/").replace("\n", " ")
        table.append(
            f"| {row.photo} | {row.marks} | {row.auto} | {row.manual} | {reason} |"
        )
    n = len(unique)
    passes = int((unique.auto == "pass").sum())
    lines = [
        "# Module 4 • Segmentation",
        "",
        f"Input group — {cohort}",
        f"{n} distinct inputs, {len(frame)-n} duplicate files excluded. {passes} complete automatic sets. {int(unique.pending.sum())} unchecked slots.",
        "",
        "Pass requires ten distinct, complete single-word crops. Manual sets never alter the automatic score.",
        "",
        "| ID | Marks | Automatic | Manual saved | Issue |",
        "|---|---|---|---|---|",
        *table,
        "",
        "## Failure and review counts",
        "",
    ]
    lines.extend(
        [f"- {name} — {num}" for name, num in counts.items()]
        or ["No recorded automatic failures."]
    )
    if n and not unique.pending.sum():
        lines += ["", f"Observed complete-set rate {passes/n:.1%}."]
    lines += [
        "",
        "Official EV-08 requires twenty consented volunteers and verified IDs. T09 also requires full inference. File hashes alone do not establish either.",
    ]
    dest = run / "reports"
    dest.mkdir(exist_ok=True)
    (dest / "segmentation.md").write_text("\n".join(lines) + "\n")
    return dest / "segmentation.md"


def volunteer_summary(records):
    """Blank template rows are pending. Do not infer consent or outcomes from filenames."""
    ids = {f"V{i:02}" for i in range(1, 21)}
    if len(records) != 20 or {r["id"] for r in records} != ids:
        raise ValueError("Require V01 through V20 exactly once")
    import re

    digests = set()
    for r in records:
        if r["consent"] != "yes" or not re.fullmatch("[0-9a-f]{64}", r["sha256"]):
            raise ValueError("Verify consent and original file hash for each ID")
        digests.add(r["sha256"])
        if r["auto"] not in ("pass", "fail") or r["pipeline"] not in ("pass", "fail"):
            raise ValueError("Incomplete review")
        if "fail" in (r["auto"], r["pipeline"]) and not r["reason"].strip():
            raise ValueError("Describe failures")
    if len(digests) != 20:
        raise ValueError("Duplicate file")
    successes = sum(r["auto"] == "pass" for r in records)
    return dict(
        automatic=successes,
        EV08=successes / 20,
        target_met=successes >= 16,
        pipeline_passes=sum(r["pipeline"] == "pass" for r in records),
    )
