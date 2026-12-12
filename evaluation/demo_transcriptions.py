"""Run the T8 workflow with synthetic images and simulated readings."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from data.loader import load_config
from .prepare_transcriptions import CATALOG_COLUMNS, RESPONSE_COLUMNS, SOURCES, prepare_transcriptions, write_table
from .score_transcriptions import score_transcriptions


def demo_transcriptions(cfg, out_dir, seed):
    out_dir = Path(out_dir)
    inputs = out_dir / "synthetic_inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    rows, intended = [], {}
    font = ImageFont.load_default(size=20)
    for source in SOURCES:
        for index, text in enumerate(("clear", "paper", "writing"), start=1):
            sample_id = f"sample-{source}-{index}"
            image = Image.new("L", (cfg["canvas_w"], cfg["canvas_h"]), 255)
            ImageDraw.Draw(image).text((7, 4), text, fill=0, font=font)
            image.save(inputs / f"{sample_id}.png")
            rows.append((source, sample_id, f"{sample_id}.png", text, "", "", ""))
            intended[sample_id] = text
    catalog = inputs / "catalog.csv"
    write_table(catalog, CATALOG_COLUMNS, rows)
    study = out_dir / "synthetic_study"
    if not study.exists():
        prepare_transcriptions(catalog, study, cfg, seed=seed, per_source=3)
    evidence = json.loads((study / "private" / "study.json").read_text(encoding="utf-8"))
    if evidence["seed"] != seed:
        raise ValueError("Choose a new demo output directory for a different seed.")
    readings = []
    for index, item in enumerate(evidence["items"]):
        ref = intended[item["sample_id"]]
        readings.append((item["item_id"], "demo-1", ref))
        if index != 1:
            readings.append((item["item_id"], "demo-2", "" if index == 0 else ref[:-1]))
    responses = inputs / "simulated_responses.csv"
    write_table(responses, RESPONSE_COLUMNS, readings)
    report = score_transcriptions([responses], study / "private" / "answer_key.csv", cfg, seed,
                                  out_dir / "scores", resamples=100)
    rows = report["by_source"].values()
    if (
        sum(row["items"] for row in rows) != 9 or sum(row["responses"] for row in rows) != 17
        or sum(row["submitted_blanks"] for row in rows) != 1
        or sum(row["missing_readings_to_minimum"] for row in rows) != 1
    ):
        raise RuntimeError("Synthetic T8 coverage check failed.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    report = demo_transcriptions(load_config(args.config), args.out_dir, args.seed)
    print(json.dumps({
        "dry_run_passed": True, "mode": report["mode"],
        "items": sum(group["items"] for group in report["by_source"].values()),
        "responses": sum(group["responses"] for group in report["by_source"].values()),
        "submitted_blanks": sum(group["submitted_blanks"] for group in report["by_source"].values()),
        "missing_readings": sum(group["missing_readings_to_minimum"] for group in report["by_source"].values()),
        "report": str(Path(args.out_dir) / "scores" / "transcription_report.md"),
    }, indent=2))


if __name__ == "__main__":
    main()
