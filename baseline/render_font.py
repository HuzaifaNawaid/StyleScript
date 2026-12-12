"""Render a seeded handwriting-font baseline with the shared IAM word geometry."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen

from PIL import Image, ImageDraw, ImageFont

from data.loader import load_config
from data.preprocess import ink_bounds, preprocess_word, to_grayscale


DEFAULT_CANVAS = {"canvas_h": 32, "canvas_w": 128}
DEFAULT_LINES = ("written by hand", "letters form words", "quick brown fox")
DEFAULT_FONTS = {
    "Caveat": ("caveat", "Caveat[wght].ttf"),
    "Kalam": ("kalam", "Kalam-Regular.ttf"),
    "Patrick Hand": ("patrickhand", "PatrickHand-Regular.ttf"),
}


def cached_download(path, url, validate):
    if path.is_file():
        data = path.read_bytes()
        validate(data)
        return sha256(data).hexdigest()
    with urlopen(url, timeout=30) as response:
        data = response.read()
    validate(data)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return sha256(data).hexdigest()


def validate_ofl(data):
    if b"SIL OPEN FONT LICENSE Version 1.1" not in data:
        raise ValueError("Expected a SIL Open Font License 1.1 document.")


def download_default_fonts(fonts_dir):
    """Fetch the three Google Fonts and keep their copyright and license files."""
    fonts_dir = Path(fonts_dir)
    records = []
    for name, (family, filename) in DEFAULT_FONTS.items():
        source = f"https://raw.githubusercontent.com/google/fonts/main/ofl/{family}"
        directory = fonts_dir / family
        directory.mkdir(parents=True, exist_ok=True)
        font, license_file = directory / filename, directory / "OFL.txt"
        font_url, license_url = f"{source}/{quote(filename)}", f"{source}/OFL.txt"
        license_hash = cached_download(license_file, license_url, validate_ofl)
        font_hash = cached_download(font, font_url, lambda data: ImageFont.truetype(BytesIO(data), 60))
        records.append({
            "family": name, "font": font.relative_to(fonts_dir).as_posix(),
            "font_url": font_url, "font_sha256": font_hash, "license": "OFL-1.1",
            "license_file": license_file.relative_to(fonts_dir).as_posix(),
            "license_url": license_url, "license_sha256": license_hash,
        })
    (fonts_dir / "font_sources.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    return records


def render_word_with_width(text, font_path, seed, cfg):
    if not text or any(character.isspace() for character in text):
        raise ValueError("A word image requires one nonempty token.")
    rng = random.Random(seed)
    font = ImageFont.truetype(str(font_path), 60)
    left, top, right, bottom = font.getbbox(text)
    image = Image.new("L", (max(1, right - left) + 16, max(1, bottom - top) + 16), 255)
    ImageDraw.Draw(image).text((8 - left, 8 - top), text, font=font, fill=0)
    image = image.rotate(rng.uniform(-2.5, 2.5), Image.Resampling.BICUBIC, expand=True, fillcolor=255)
    word, geometry = preprocess_word(image, cfg)
    _, top, _, bottom = ink_bounds(to_grayscale(word))
    shift = rng.randint(-min(top, 2), min(cfg["canvas_h"] - bottom, 2))
    if shift:
        word = word.roll(shift, dims=1)
        if shift > 0:
            word[:, :shift, :] = 1
        else:
            word[:, shift:, :] = 1
    return word, geometry.fitted_width


def render_word(text: str, font_path: str, seed: int, *, cfg=None):
    """Return a float32 [1,32,128] grayscale word tensor for the Page Builder."""
    return render_word_with_width(text, font_path, seed, cfg or DEFAULT_CANVAS)[0]


def render_line_with_words(text, font_path, seed, cfg):
    tokens = text.split()
    if not tokens:
        raise ValueError("A line requires at least one word.")
    rng = random.Random(seed)
    words, tiles, gaps = [], [], []
    for token in tokens:
        word_seed = rng.randrange(2**32)
        tensor, fitted_width = render_word_with_width(token, font_path, word_seed, cfg)
        image = to_grayscale(tensor)
        words.append((token, word_seed, fitted_width, image))
        tiles.append(image.crop((0, 0, fitted_width, cfg["canvas_h"])))
        if len(tiles) < len(tokens):
            gaps.append(rng.randint(7, 11))
    line = Image.new("L", (sum(tile.width for tile in tiles) + sum(gaps), cfg["canvas_h"]), 255)
    x = 0
    for tile, gap in zip(tiles, [*gaps, 0]):
        line.paste(tile, (x, 0))
        x += tile.width + gap
    return line, words


def render_line(text: str, font_path: str, seed: int, *, cfg=None) -> Image.Image:
    """Compose a line from trimmed copies of the shared word canvases."""
    return render_line_with_words(text, font_path, seed, cfg or DEFAULT_CANVAS)[0]


def make_sample_sheet(fonts_dir, lines, seed, out_dir, cfg, *, sources=None):
    fonts_dir, out_dir = Path(fonts_dir), Path(out_dir)
    if sources is None:
        files = sorted(path for path in fonts_dir.rglob("*") if path.suffix.lower() in {".ttf", ".otf"})
        sources = [{"family": path.stem, "font": path.relative_to(fonts_dir).as_posix(),
                    "font_sha256": sha256(path.read_bytes()).hexdigest()} for path in files]
    lines = [line.strip() for line in lines if line.strip()]
    if not sources or not lines:
        raise ValueError("Provide at least one font and one nonempty line.")
    out_dir.mkdir(parents=True, exist_ok=True)
    previews, samples = [], []
    for font_index, font in enumerate(sources):
        for line_index, text in enumerate(lines):
            line_seed = seed + font_index * len(lines) + line_index
            line, words = render_line_with_words(text, fonts_dir / font["font"], line_seed, cfg)
            sample_name = f"font-{font_index + 1:02d}-line-{line_index + 1:02d}"
            line.save(out_dir / f"{sample_name}.png")
            exported_words = []
            for index, (token, word_seed, width, image) in enumerate(words, start=1):
                filename = f"{sample_name}-word-{index:02d}.png"
                image.save(out_dir / filename)
                exported_words.append({"text": token, "file": filename, "seed": word_seed, "fitted_width": width})
            previews.append((font["family"], line))
            samples.append({"family": font["family"], "text": text, "line_file": f"{sample_name}.png",
                            "line_seed": line_seed, "words": exported_words})
    row_height = cfg["canvas_h"] + 22
    sheet = Image.new("L", (max(128, max(image.width for _, image in previews) + 12),
                            row_height * len(previews)), 255)
    draw = ImageDraw.Draw(sheet)
    for index, (label, line) in enumerate(previews):
        draw.text((6, index * row_height + 2), label, fill=0)
        sheet.paste(line, (6, index * row_height + 16))
    sheet.save(out_dir / "font_sample_sheet.png")
    report = {
        "seed": seed, "canvas": [cfg["canvas_h"], cfg["canvas_w"]],
        "fonts": sources, "lines_per_font": len(lines), "sample_sheet": "font_sample_sheet.png",
        "samples": samples,
    }
    (out_dir / "font_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--fonts-dir", required=True)
    parser.add_argument("--text-file", type=Path, help="One line of intended text per line in the file")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--download-default-fonts", action="store_true")
    args = parser.parse_args()
    sources = download_default_fonts(args.fonts_dir) if args.download_default_fonts else None
    lines = args.text_file.read_text(encoding="utf-8-sig").splitlines() if args.text_file else DEFAULT_LINES
    report = make_sample_sheet(args.fonts_dir, lines, args.seed, args.out_dir, load_config(args.config), sources=sources)
    print(json.dumps({
        "fonts": [font["family"] for font in report["fonts"]],
        "lines": len(report["samples"]),
        "word_images": sum(len(sample["words"]) for sample in report["samples"]),
        "canvas": report["canvas"], "report": str(Path(args.out_dir) / "font_report.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
