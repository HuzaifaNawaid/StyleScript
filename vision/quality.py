"""Protect the automatic route against unreadable inputs before OCR."""

from PIL import Image, ImageOps
import cv2, numpy as np


def validate(path):
    try:
        with Image.open(path) as im:
            if (
                im.format not in ("PNG", "JPEG")
                or min(im.size) < 80
                or im.width * im.height > 40000000
            ):
                raise ValueError(
                    "Retry with a clear PNG/JPEG page between 80 px per side and 40 MP."
                )
            gray = np.asarray(ImageOps.exif_transpose(im).convert("L"))
    except (OSError, Image.DecompressionBombError) as e:
        raise ValueError("Unreadable file. Retry with a PNG or JPEG photo.") from e
    if gray.max() - int(gray.min()) < 12:
        raise ValueError("No clear ink. Retry with visible words and even lighting.")
    if cv2.Laplacian(gray, cv2.CV_32F).var() < 2:
        raise ValueError("Too blurry. Retry in focus with the page flat.")
