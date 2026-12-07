# StyleScript: Repo Setup Task for Coding Agent (Antigravity)

**Role:** Set up the project skeleton for Module 1 (Data and Reader) of StyleScript (GAN-based handwriting generator, AI Lab CSL 411, Bahria University Karachi).
**Owner:** Huzaifa Nawaid (Module 1: Data and Reader).
**GitHub repo (for later, see Section 5):** https://github.com/HuzaifaNawaid/StyleScript
**Source of truth:** `StyleScript_SRS_v2_0.md`, located in the **`docs/` folder** inside the project root (the folder you are working in). The other reference files are in `docs/` too: `Module1_Huzaifa_Roadmap_EN.md` and this instruction file. If anything here conflicts with the SRS, the SRS wins. Do not invent features that are not in the SRS.

## STEP ZERO: Analyze the SRS first

Before creating anything:
1. Read `docs/StyleScript_SRS_v2_0.md`. Focus on Section 6 (interface contracts), Section 7 (data), Section 8.5 (smoke tests), Section 9.0 and 9.1 (Module 1), and Section 4.5 (Reader design). Skim the rest.
2. Confirm in 5 to 8 lines what Module 1 owns (files, tasks M1-T1 to M1-T8, deliverables).
3. Check the folder structure in Section 3 below against the SRS file list in Section 9.1 ("Files you own"). If they differ, follow the SRS and tell the user.
4. Only then continue with the setup.

## 0. Scope of THIS task: setup only

Create the folder structure, config, ignore rules, stub files and stub tests **inside the current root folder**. Do **NOT** implement the dataset audit, writer mapping, loader, Reader network, font baseline or metrics. Stubs with `NotImplementedError` and TODO markers only.

**Git is OUT OF SCOPE for now.** Do not run `git init`, `git commit`, `git push`, `git clone`, or create branches or Pull Requests. The user will connect GitHub later. Only create the `.gitignore` file so it is ready.

No questions are needed before starting. Start with STEP ZERO.

## 1. Hard rules (never violate)

1. **Never commit** raw IAM images, `*.png`/`*.jpg`, checkpoints (`*.pt`, `*.pth`), volunteer photos, `.env` or tokens. Raw data never goes into Git.
2. No Git commands for now (see Section 0). When GitHub is connected later, work on branch `huzaifa/module1-data` and never commit directly to `main`.
3. Do not change any shape or convention from Section 2 below. Changes need team approval (SRS 12.4).
4. No hard-coded config values inside modules. Values come from `config.yaml`.
5. Every function that uses randomness takes a seed or a generator object.
6. Assert shapes at module boundaries with clear error messages.
7. Do not commit notebooks with outputs.
8. Do not create `train.py` or a second config file. One shared `train.py` and one `config.yaml` exist for the whole team (owned by Module 2).
9. **Never overwrite or move existing files**, especially the three files in `docs/` (they stay there, untouched). Only add missing files, and only append missing keys to `config.yaml`.

## 2. Fixed contracts (SRS Section 6, for use in stubs and tests)

| Item | Spec |
|---|---|
| Word image | float32 `[B,1,32,128]`, grayscale, white = +1, ink = -1, aspect ratio kept, pad on the right with +1, never stretch |
| Reference images | float32 `[B,10,1,32,128]`, 10 distinct crops from the SAME writer, any text (capitals, digits, punctuation allowed), never the target |
| Text ids | int64 `[B,10]`, 0 = PAD, 1..26 = a..z; lengths `[B]` (1..10); mask `[B,10]` bool (True = real letter) |
| Reader output | log-probs `[32,B,27]` (T,B,C order), input lengths `[B]`; class 0 = CTC blank, 1..26 = a..z; PAD never passed to CTC as target |
| Writer labels | int64 `[B]`, index of training writer; test writers never appear |
| Manifest columns | `word_id, image_path, form_id, writer_id, text, text_len, is_target_eligible, split` |
| Dataset item | `dataset[i]` returns `refs, target, ids, length, mask, writer_idx, sample_ids` |
| Reader API | `Reader(image)` returns log-probs and lengths; `reader_loss(images, ids, lengths)` |

Conventions: float32 in [-1,1] internally; uint8 only when saving pictures; no hidden resize/normalise/flip outside the data loader; frozen networks use `eval()` and `requires_grad=False` but gradients must still flow through them to the input image.

## 3. Target folder structure

```
<project root>/                      (the folder you are in)
├── README.md
├── requirements.txt
├── config.yaml
├── .gitignore
├── data/
│   ├── __init__.py
│   ├── loader.py              (stub)
│   └── README.md              (stub: describes manifests)
├── models/
│   ├── __init__.py
│   └── reader.py              (stub)
├── baseline/
│   ├── __init__.py
│   └── render_font.py         (stub)
├── evaluation/
│   ├── __init__.py
│   └── metrics.py             (stub: CER/WER)
├── tests/
│   ├── __init__.py
│   └── test_data.py           (stub tests, skipped)
├── notebooks/
│   └── .gitkeep
└── docs/                            (already exists, DO NOT touch its files)
    ├── StyleScript_SRS_v2_0.md
    ├── Module1_Huzaifa_Roadmap_EN.md
    └── StyleScript_Setup_Agent_Instructions.md
```
`docs/` already contains the three reference files. Do not move, rename, edit or delete them. If `docs/` is missing, tell the user instead of creating it.

`models/` and `evaluation/` are shared with other members later. Only add Module 1's files in them.

## 4. File contents

### 4.1 `.gitignore`
```
# data and artifacts (never commit)
data/raw/
data/iam_words/
volunteers/
*.png
*.jpg
*.jpeg
*.pt
*.pth
*.ckpt
runs/
checkpoints/
# python / env
__pycache__/
*.pyc
.ipynb_checkpoints/
.venv/
.env
*.egg-info/
# OS
.DS_Store
Thumbs.db
```
Do NOT ignore `*.csv` or `*.json`: manifests and hashes are small and must be committable.

### 4.2 `requirements.txt`
```
torch
torchvision
numpy
pandas
pillow
opencv-python-headless
pyyaml
matplotlib
pytest
jiwer
```
`jiwer` is only for cross-checking CER/WER (the real implementation is hand-written, SRS M1-T8). `torchvision`: transforms only, no pretrained weights.

### 4.3 `config.yaml`
Add only missing keys. Do not invent values for other modules' keys.
```yaml
seed: 42
canvas_h: 32
canvas_w: 128
max_len: 10
num_refs: 10
batch_size: 32
split_hash: null
# Module 1 keys
min_eligible_targets: 20
min_reference_candidates: 10
split_ratio: [0.8, 0.1, 0.1]   # train / val / test, split by WRITER
aug_rotation_deg: 3
aug_stretch: 0.10
# Other modules add: style_dim, emb_dim, noise_dim, lr_g, lr_d, betas,
# lambda_adv, lambda_style, lambda_text, ckpt_dir
```

### 4.4 `data/loader.py`
```python
"""IAM dataset + loader. Owner: Huzaifa (Module 1). Spec: SRS 6, 7.4, 7.5.

TODO (M1-T5): implement IAMWordDataset.
dataset[i] -> refs [10,1,32,128], target [1,32,128], ids [10], length,
mask [10], writer_idx, sample_ids. float32 in [-1,1], white = +1.
Augmentation: training only. Never augment val/test.
"""
import yaml


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


class IAMWordDataset:
    def __init__(self, manifest_path: str, split: str, cfg: dict,
                 train: bool = False, seed: int = 0):
        raise NotImplementedError("M1-T5")

    def __len__(self):
        raise NotImplementedError("M1-T5")

    def __getitem__(self, i):
        raise NotImplementedError("M1-T5")
```

### 4.5 `data/README.md`
```markdown
# data/

Owner: Huzaifa (Module 1).

- `master_manifest.csv`: word_id, image_path, form_id, writer_id, text, text_len, is_target_eligible, split
- `manifest_train.csv`, `manifest_val.csv`, `manifest_test.csv` + hashes (test manifest is LOCKED once created)
- `writer_map.csv`: word, form, writer
- Raw IAM images are NEVER committed. On Kaggle they live in /kaggle/input/iam-handwriting-word-database/.
```

### 4.6 `models/reader.py`
```python
"""Reader Check (CNN + CTC). Owner: Huzaifa. Spec: SRS 4.5, 6.1, 9.1.

TODO (M1-T6):
- CNN reduces [B,1,32,128] to 32 time steps, Conv1d layers to 27 classes
  (0 = blank, 1..26 = a..z), then log_softmax.
- Output log-probs [32,B,27] (T,B,C) and input lengths [B].
- reader_loss uses nn.CTCLoss(blank=0, zero_infinity=True).
- After training: eval(), requires_grad_(False), gradients must still flow
  to the input image.
"""


class Reader:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("M1-T6")


def reader_loss(images, ids, lengths):
    raise NotImplementedError("M1-T6")
```

### 4.7 `baseline/render_font.py`
```python
"""Font baseline renderer. Owner: Huzaifa. Spec: SRS 9.1 (M1-T7).

TODO: choose 3-5 free handwriting fonts (check licences), render words and
lines with small random shifts/tilts (seeded), through the SAME 32x128
preprocessing pipeline as real images.
"""


def render_word(text: str, font_path: str, seed: int):
    raise NotImplementedError("M1-T7")
```

### 4.8 `evaluation/metrics.py`
```python
"""CER / WER. Owner: Huzaifa. Spec: SRS 9.1 (M1-T8).

TODO: implement by hand (edit distance), cross-check with jiwer in tests.
Example: ref "hello", hyp "hallo" -> CER = 1/5 = 0.2.
"""


def cer(ref: str, hyp: str) -> float:
    raise NotImplementedError("M1-T8")


def wer(ref: str, hyp: str) -> float:
    raise NotImplementedError("M1-T8")
```

### 4.9 `tests/test_data.py`
```python
import pytest

pytestmark = pytest.mark.skip(reason="Module 1 not implemented yet")


def test_leakage_T01():
    """Writers disjoint across splits; refs from target's writer; target not in refs."""


def test_shapes_and_range():
    """refs [10,1,32,128], target [1,32,128], float32, values in [-1,1]."""


def test_eligible_labels():
    """is_target_eligible only for labels matching ^[a-z]{1,10}$ exactly, labels unchanged."""
```

### 4.10 `README.md` (root)
Create only if missing. Keep short:
```markdown
# StyleScript
Writing text in a person's own handwriting style using GANs.
AI Lab (CSL 411), Bahria University Karachi. The full specification is in `docs/StyleScript_SRS_v2_0.md`.
Repo: https://github.com/HuzaifaNawaid/StyleScript

## Workflow
- Write code locally (.py files), push to GitHub.
- Run on Kaggle Notebook: `!git clone <repo>` or `!git pull`, dataset is attached there.
- Never commit raw data, checkpoints or volunteer photos.
- Work on your own branch, open a Pull Request, get it reviewed.
```

## 5. Git (LATER, not part of this task)

Do not do any of this now. For the user's reference only: the repo is https://github.com/HuzaifaNawaid/StyleScript (collaborators already added). Later the user will connect this folder to it and work on branch `huzaifa/module1-data`.

## 6. Virtual environment and verification

Create an isolated environment inside the root folder named `.venv` (already in `.gitignore`). Detect the OS and use the matching commands.

```bash
# 1. check Python (3.10 to 3.12 recommended)
python --version            # on Linux/Mac use python3 if python is missing

# 2. create the virtual environment
python -m venv .venv

# 3. activate it
#   Windows (PowerShell):  .venv\Scripts\Activate.ps1
#   Windows (cmd):         .venv\Scripts\activate.bat
#   Linux / Mac:           source .venv/bin/activate

# 4. install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 5. verify
python -c "import torch, torchvision, numpy, pandas, cv2, yaml; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available())"
pytest -q
```

Notes:
- If PowerShell blocks activation ("running scripts is disabled"), run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use the cmd activation line instead.
- No local GPU is needed. Training runs on Kaggle. If `torch` is too large or fails, install the CPU build: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`. If it still fails, skip torch, run `pytest -q` anyway, and tell the user.
- Always use the `.venv` interpreter for this project. In the IDE, select `.venv` as the Python interpreter.
- After a successful install, run `pip freeze > requirements-lock.txt` (optional, for reproducibility; do not overwrite `requirements.txt`).

Expected result: imports work, all tests are skipped (not failed).

## 7. Final checklist (report back to user)

- [ ] STEP ZERO done: short summary of Module 1 given to the user, any SRS-vs-structure mismatch reported
- [ ] Folder structure matches Section 3; the three files in `docs/` untouched
- [ ] `.gitignore` created (blocks images, checkpoints, volunteers, raw data)
- [ ] `config.yaml` has all keys from 4.3
- [ ] `.venv` created, activated, `requirements.txt` installed, import check printed torch version and cuda status
- [ ] `pytest -q` runs without errors (all skipped), or torch install skipped and reported
- [ ] Told the user how to activate `.venv` on their OS and to select it as the IDE interpreter
- [ ] No Git commands were run
- [ ] Reminder to user: next task is **M1-T1 Dataset audit**, done in a Kaggle notebook with the dataset attached

Do not start M1-T1 or any later task. Stop after reporting.
