"""Check a local handwriting photo and optionally save its numbered preview."""

import argparse
from pathlib import Path

from data.loader import load_config
from vision.page_style import save_styled_png
from vision.word_cutter import WordCutter


DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path, help="a local PNG or JPEG photo")
    parser.add_argument("--preview", type=Path, help="optional PNG with numbered crop boxes")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="project config")
    args = parser.parse_args()

    try:
        config = load_config(str(args.config))
        cutter = WordCutter(
            canvas_h=config["canvas_h"],
            canvas_w=config["canvas_w"],
            num_refs=config["num_refs"],
        )
        if args.preview is not None and args.preview.resolve() == args.photo.resolve():
            raise ValueError("Choose a preview filename different from your photo.")

        crops, preview, report = cutter.cut(args.photo)
        if args.preview is not None:
            save_styled_png(preview, args.preview)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    print(f"Selected crops: {crops.shape[0]}")
    print(f"Candidate words found: {report['num_candidates']}")
    if args.preview is not None:
        print(f"Saved numbered preview to {args.preview.resolve()}")


if __name__ == "__main__":
    main()
