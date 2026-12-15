# StyleScript Module 4

**Owner** M. Jalal Gul

StyleScript aims to take a sample of your handwriting, then draw new words you type in a similar style on a fresh page. Module 4 prepares the sample, helps judge the drawing model during training, and lays out the finished page.

## What you can use today

| Component | What it does | How to try it |
| --- | --- | --- |
| Inspector | Scores whether word images resemble real handwriting during model training. | Run the three Inspector tests. |
| Word Cutter | Finds ten sample words in a reference photo and can show you the selected boxes. | Run `check_reference.py` with your own photo. |
| Page Builder | Places word images in order, wraps long lines, and keeps explicit line breaks. | Run the tests or make a sample page. |
| Paper and ink | Applies plain, cream, or ruled paper and black, blue, or red ink. | Run `preview_page.py` with your choices. |

The preview draws ordinary OpenCV lettering. The trained Generator and Style Encoder are needed to draw your new text in your handwriting. Both commands read the project’s shared `config.yaml`. The two previews are independent. You can test your photo separately from your choice of paper and ink.

## Set up on Windows

Open PowerShell in the repository root, where `config.yaml` and `requirements-lock.txt` are located. Use Python 3.12.

For a fresh setup, run these commands in order:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

If you already set up Python in the older Module 4 folder, you can run commands from this new folder using the full path to the old environment's Python executable.

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q .\tests\test_discriminator.py .\tests\test_vision.py .\tests\test_page_style.py
```

Expect **11 passed**. These checks use synthetic data to test scoring, gradients, crop detection, page order, wrapping, colors, and PNG export. To run only the Inspector tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q .\tests\test_discriminator.py
```

## Make a sample page

```powershell
.\.venv\Scripts\python.exe .\preview_page.py --text "see you tomorrow" --paper cream --ink red --out "$env:USERPROFILE\Downloads\stylescript-preview.png"
```

Open `stylescript-preview.png` in Paint. Look for red words on a cream background. Try `--paper ruled --ink blue` for a different combination. Use lowercase English words of 1–10 letters. If you give only `--text`, the preview uses white paper and black ink and writes `preview.png` in the project folder.

## Check a reference photo

Use a photo of your own handwriting or one you have permission to use. Choose dark ink, clear spaces between words, and even lighting. If the original photo has dark edges or a visible table, crop around the handwriting and leave a small white margin. Keep your original photo separate.

```powershell
.\.venv\Scripts\python.exe .\check_reference.py "$env:USERPROFILE\Downloads\reference-cropped.jpg" --preview "$env:USERPROFILE\Downloads\stylescript-crops.png"
```

Change the input filename if needed. The script processes the photo locally. If it reports `Selected crops: 10`, open the preview and look at all ten boxes. They should each contain one complete word. If it reports too few crops, try a brighter photo or more space between words. Omit `--preview` to check the count without saving an image.

## Files at a glance

| File | Purpose |
| --- | --- |
| `models/discriminator.py` | Inspector network, training losses, and metrics. |
| `vision/word_cutter.py` | Photo cleanup, crop selection, and numbered preview. |
| `vision/page_builder.py` | Grayscale page layout and PNG export. |
| `vision/page_style.py` | Paper templates, ink colors, and RGB PNG export. |
| `preview_page.py` and `check_reference.py` | Local commands you can run without the other modules. |
| `tests/` | Automated checks for Module 4. |
| `reports/` | Inspector monitoring notes and the reference-photo evaluation template. |

## Next steps

1. **Try your cropped handwriting photo.** Look at all ten selections. Record the reason if the cutter misses words or includes shadows.
2. **Try a few more photos before the formal evaluation.** Use separate development photos for troubleshooting. The project’s provisional target is 16 successful automatic crop sets out of 20 consented volunteer photos. Each successful set must contain ten usable words.
3. **Connect the training and generation modules.** Run the Inspector with real IAM training words when those are available. When you have a trained Style Encoder and Generator, feed the cutter’s ten crops into the Style Encoder, generate the typed words, and send the resulting word images to the Page Builder. Add the paper and ink choices to the full inference command at that point.

## Interfaces for team integration

- The Inspector scores batches of `float32` images shaped `[B, 1, 32, 128]` and returns raw scores shaped `[B, 1]`. The trainer owns the optimizer, fake-image detaching during the Inspector step, and allowing gradients to reach the Generator during its step.
- `WordCutter.cut(path)` returns crops shaped `[10, 1, 32, 128]`, an RGB preview, and a report. Inference adds the batch dimension with `refs.unsqueeze(0)`. The word images use white at +1 and dark ink toward −1. Confirm the crop margin and vertical placement with the loader owner.
- `PageBuilder.build(word_images, breaks, seed)` takes ordered words shaped `[1, 32, 128]` and returns a grayscale `uint8` page. The proposed newline contract uses one count before each word and one after the last word. For `one two\n\nthree`, pass `[0, 0, 2, 0]`.
- If the user chooses paper or ink, call `style_page(page, layout, template=paper, ink=ink)` with the same layout, then export with `save_styled_png`. Existing callers can continue using the grayscale `save_png` path. Agree on the new choices before adding them to the shared inference interface.
