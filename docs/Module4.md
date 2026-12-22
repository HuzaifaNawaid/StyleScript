Run `notebooks/04_module4.ipynb` in Colab. For local use install Tesseract with English data and run `python -m pip install -r requirements-module4.txt` from the repository root. Use `python -m pytest tests/test_vision.py tests/test_discriminator.py tests/test_v91.py` for core checks.

**Private academic evaluation only.** Use your own writing or recorded permission. No signatures, impersonation or volunteer training. Keep data within the team and instructors. Delete withdrawn data. Uploads default to temporary runtime storage.

# StyleScript | Module 4 · Module Four

Run the V9.1 notebook in a fresh Google Colab CPU session. The notebook contains this source package. Use the ZIP for Git review or local development. No photos, checkpoints or credentials are bundled.

## Quick start

1. In Colab confirm permission for the input photos. Choose a new run name whenever inputs or detection code change.
2. Run sections 01–05. Development reads the existing Module4_V6/development_images folder. Teammates without that folder can select Upload. Resume reopens those uploads. The Inspector check is optional without the S5 checkpoint.
3. Review the original page, selected boxes and automatic grid in 06. Score each word left to right, top to bottom. A pass requires a complete single word without lost letters or distracting neighbor strokes. Punctuation is allowed. A new manual set never changes automatic marks.
4. Section 07 writes two ruled layouts per available set and reports failures. These ten-word sheets test placement only. Section 08 exports scores. Section 09 renders an example assignment. Section 10 accepts generated words.
5. Local development uses Python 3.12, Tesseract with English data and the packages in requirements-module4.txt. Run python -m pytest -q from the source root. For layout tests alone run python -m pytest tests/test_assignment.py -q.

## Team interfaces

| Owner | Input and output |
|---|---|
| Word Cutter | workflow.export(photo, new_folder) saves refs.pt, review.png, selected.png and report.json. Review proposals in vision/boundary.py and vision/edges.py and detector logic in vision/hybrid.py. |
| Style Encoder | Load an approved float32 tensor [10,1,32,128] and add the leading batch dimension. White is +1 and black is -1. |
| Inspector | models/discriminator.py returns logits. workflow.log_inspector records training metrics. Loading a checkpoint does not measure accuracy. |
| Generator | Use demo.tokens(blocks) in order. Return one grayscale word per token, including amounts, as [N,1,H,W] in [-1,1]. Do not pass an entire sentence as one image. |
| Page Builder | vision.assignment.build_assignment(words, blocks, folder) returns PIL pages, PDF, PNGs and layout.json with pixel bounds. Use a dedicated folder for each document. The legacy grayscale API is still in vision/page_builder.py. |

## Layout and scoring

Use title, meta, heading, body, bullet, total or row. Each block has text and may have an amount or separate debit and credit fields, plus new_page. Long lines wrap. A row reserves space for its amount. See demo.py for a full example. The synthetic demo uses the bundled Caveat typeface. Generated text requires the team's model. Token counts are checked, spelling is the Generator's responsibility.

With SAVE_TO_DRIVE enabled, outputs live under Module4_V9_1/runs/RUN_NAME. Otherwise outputs stay in temporary runtime storage. Each P folder holds original automatic evidence, any manual versions, the active pointer and notes. Layouts are under the active set. Export folders are regenerated on reruns. Do not commit runs, personal handwriting or checkpoints. For a nonstandard Drive root edit ROOT in 01.

Scoring counts 10 expected slots per unique file digest. No extraction counts as ten missed slots. A full file passes only with ten correct slots. Manual corrections are excluded. Byte-level duplicate removal cannot detect re-encoded images or repeated writers. Use new writers for an independent test. Ruling, shadows and joined cursive can still cause errors.
 
## V9.1 review workflow

Use a fresh Python 3.12 environment. Tesseract must be on PATH. The inherited Colab setup uses a compatibility override for RapidOCR on Python 3.13. Section 05B imports private AI reviews only when the source digest and individual crop pixels and coordinates match. Changed images and different detector versions stay pending. Keep V91_reviews.json in My Drive/StyleScript_S5/Module4_V9_1. Use Section 06 to replace only the faulty green boxes. The 13 photos were used to refine the code, so test unseen writers separately.

Section 09 saves tokens.json. Each block consumes text, debit, credit, then amount. Do not mix amount with debit or credit. Use a dedicated folder for each revision. Send the ordered tokens and a consented reference tensor to the Generator team. Section 10 accepts generated_words.pt as a plain tensor, shape [N,1,H,W], float in [-1,1] with white +1. The word count must match. The team can also pass a callable to generate_document in bridge.py. The demo uses synthetic example amounts and a licensed font. It never estimates handwriting from the text.

The new detector ranks connected components, checks boundaries and offers extra candidates on sparse pages. Manual review remains necessary for ambiguous gaps, signatures, clipped strokes and low contrast. Never upload signatures. Do not use these development scores as independent validation.

## V9.1 checks and limits

The cutter uses a local writing band to recover detached end strokes on ruled sheets and detect separated cursive groups. It chooses a complete reference, rather than transcribing the page. For manual input the coordinates remain under your control. Read crops in row order. Score one complete word as 1 and a clipped, merged or substantially contaminated crop as 0. Faint ruling and punctuation are acceptable. Matching uses each source SHA256, box and rendered crop, independent of slot order. Run 05B before editing marks. The review index is optional and is excluded from this source package.

Layout validation checks ordered word counts, bounds and intersections before saving. A stable document seed comes from the input pixels and labels unless you pass seed explicitly. The fixed style suppresses random variations. Keep reference=True for unlabelled word samples. Real Generator images should use the default reference=False. Use a separate output directory for each document.

Local validation used the same 13 development photographs used for tuning. All 130 selected automatic crops passed AI visual review. This is not a measure of unseen-writer performance, word recognition or recall. A faint rule can still survive. The layout demo uses a licensed typeface and sample accounting text. No Generator weights, examples of private handwriting, or cloud credentials are bundled.

## V9.1 additions

Use workflow.cutter for the full detector. The base WordCutter class alone omits refinements. The automatic quality gate checks format, resolution, visible contrast and gross blur. The Section 09 photo option estimates paper tone and lighting using bright tiles. It draws new ruling independently. Whole-page tilt is limited to ±1.5°. Use polygon coordinates when tilt is enabled. See reports/Module4_Status.md for evidence and outstanding dependencies.
