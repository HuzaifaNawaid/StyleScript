![Bahria University crest](media/media/56e826bad4dffdb2eb9d7760e6268897295a34e3.png)

**BAHRIA UNIVERSITY KARACHI CAMPUS**

**Department of Software Engineering**

Artificial Intelligence Lab (CSL 411) \| BSE – 5B \| Fall 2026

> **SOFTWARE REQUIREMENTS SPECIFICATION**
>
> **StyleScript**
>
> Writing text in a person’s own handwriting style using GANs

**Version 2.0 \| 6 December 2026 \| Team baseline for approval**

| **Team member**         | **Enrollment** | **Owns**                                          |
|-------------------------|----------------|---------------------------------------------------|
| **Huzaifa Nawaid**      | 02-131242-090  | Module 1: Data and Reader                         |
| **Zaid Ali Khan**       | 02-131242-123  | Module 2: Generator and Trainer                   |
| **Muhammad Amaanullah** | 02-131242-108  | Module 3: Style, Pipeline and Human Studies       |
| **Jalal Gul**           | 02-131242-078  | Module 4: Inspector, Word Cutter and Page Builder |

> **Rule of this document**
>
> If a feature, tool or change is not written here, it is **out of scope** until all four members approve it through change control (Section 12.4). If you are unsure what to build, look here first.

# Contents and reading guide

This document is long on purpose: it is the only reference the team needs while building. You do not have to read all of it. Use the tables below to jump to what you need. Anyone proposing a change should start with Section 12.4.

| **Section** | **Title**                 | **What you will find**                                                                 |
|-------------|---------------------------|----------------------------------------------------------------------------------------|
| **1**       | Introduction              | What StyleScript is in plain words, how to use this document, what changed since v1.0. |
| **2**       | Overall description       | The problem, users, environment, and the Must / Should / Could / Won’t scope list.     |
| **3**       | Technology rules          | Exactly what to use and what NOT to use.                                               |
| **4**       | System architecture       | Block diagram with owners, step-by-step data flow, starting network designs.           |
| **5**       | Requirements              | Numbered functional (FR), non-functional (NFR) and responsible-use (RU) requirements.  |
| **6**       | Interface contracts       | Tensor shapes, file formats, function names and config keys that everyone must follow. |
| **7**       | Data specification        | The dataset, what is verified and what is still open, splits, volunteer photo set.     |
| **8**       | Training specification    | Loss, update order, starting settings, checkpoints, smoke tests.                       |
| **9**       | Module specifications     | Who does what: effort balance, then a task card for each of the four members.          |
| **10**      | Evaluation                | Metrics, provisional targets, and the realism test protocol.                           |
| **11**      | Testing and traceability  | Test matrix and requirement-to-owner-to-test table.                                    |
| **12**      | Project management        | Phases, gates, weekly routine, definition of done, change control.                     |
| **13**      | Risks and fallbacks       | Risk register and the agreed fallback plans.                                           |
| **14**      | Deliverables and approval | Final checklist and sign-off.                                                          |
| **A–D**     | Appendices                | Glossary, volunteer instructions and consent text, realism test form, references.      |

## Who should read what

| **If you are…**                     | **Read this**                                                                                     |
|-------------------------------------|---------------------------------------------------------------------------------------------------|
| **A teammate building your module** | Sections 3, 4.5, 6 and your own module in Section 9, then 10 and 11 for how your work is tested.  |
| **A teammate integrating**          | Sections 4, 6, 8 and 11. Check every contract in Section 6 before merging.                        |
| **An instructor or outside reader** | Sections 1, 2, 4.1, 7, 10 and 13. Start with the glossary (Appendix A) if any term is unfamiliar. |

# 1. Introduction

## 1.1 Purpose of this document

This Software Requirements Specification (SRS) defines what the StyleScript team will build, how the parts connect, who builds each part, how success is measured, and what is deliberately left out. It exists so that, during the build, any member can open it and know the next step without guessing and without drifting out of scope.

It is based on the team’s project proposal (Reference \[P\], Appendix D) and on the decisions recorded in Section 1.4.

## 1.2 StyleScript in plain words

> **The idea in five lines**
>
> • A person photographs a few lines of their own handwriting and types the text they want written.
>
> • The system cuts the photo into word pictures, learns the person’s style from ten of them, and draws each requested word in that style.
>
> • It assembles the drawn words into a page image. No extra training is needed for a new person.
>
> • The drawing model is a GAN (two networks competing) trained once on thousands of handwriting samples from the IAM dataset.
>
> • Success is measured with numbers: readability, variation, style match, and a blind realism test with real people.

**What makes it different from a handwriting font:** a font draws the same letter shape every time, on perfectly straight lines. StyleScript is trained to draw each word fresh, so repeated letters differ slightly, and it takes the style from the user’s own sample instead of from a fixed font.

**What it is not:** a perfect copy of anyone’s handwriting, a tool for signatures, a mobile app, or a product for release. It is an academic experiment, and the report must say honestly how well it worked.

## 1.3 How to use this document

- **Builders:** your module card in Section 9 lists tasks in order, each with a “done when” test. Follow the contracts in Section 6 exactly.

- **Everyone:** requirement IDs (FR-xx, NFR-xx, RU-xx, DATA-xx, EV-xx, T-xx) are used in code comments, commits and reports so work can be traced back here.

- **Colours:** each member has a colour used in diagrams and tables: Huzaifa (teal), Zaid (orange), Amaanullah (green), Jalal (purple).

- **Provisional values:** anything marked “starting value” or “provisional” is an engineering estimate, not a proven setting. It will be confirmed or changed at the gate named next to it.

## 1.4 Decisions record

These are the agreed decisions this SRS is built on. A change to any of them needs change control (Section 12.4).

| **\#** | **Decision**                                                                                                                                           | **Source**          |
|--------|--------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------|
| **D1** | Core vocabulary is lowercase English letters a–z, 1 to 10 letters per word. Spaces and newlines only separate words.                                   | Team discussion     |
| **D2** | Words are generated as fixed-size grayscale images (32 × 128). Pages are assembled from words.                                                         | Team discussion     |
| **D3** | Only CNN-based networks (plus a text embedding). No transformers, diffusion or language models.                                                        | Proposal; Section 3 |
| **D4** | Generated images carry no visible label or watermark. This is a team decision (6 December 2026). Responsible-use safeguards are listed in Section 5.3. | Team decision       |
| **D5** | The blind realism test (real or computer-made?) is the primary realism measure. It is restored from the proposal.                                      | Team decision       |
| **D6** | The baseline is a handwriting font with small random shifts (not letter pasting).                                                                      | Proposal revision   |
| **D7** | The dataset is the Kaggle IAM word mirror. The writer mapping is not yet verified (Section 7).                                                         | Dataset check       |
| **D8** | Schedule is phase-based with gates. The team considers the deadline manageable, so no calendar dates are fixed here.                                   | Team decision       |

## 1.5 What changed since SRS v1.0

| **\#** | **Change**                                                                                                                            |
|--------|---------------------------------------------------------------------------------------------------------------------------------------|
| **1**  | Visible “AI-generated” label requirement (old FR-07) removed. FR-07 is now page realism (small irregularities in spacing and height). |
| **2**  | Realism test restored as EV-06, with a full protocol (Section 10.2). Style matching is a separate test (EV-04).                       |
| **3**  | Volunteer phone-photo test set added (DATA-04) so the “from a photo” claim is actually tested.                                        |
| **4**  | Reference crops must be unfiltered words from the same writer (DATA-02), matching what the Word Cutter produces at use time.          |
| **5**  | Dataset findings from the Kaggle page added; writer mapping marked OPEN with three resolution paths and a fallback (Section 7).       |
| **6**  | Starting network designs, loss weights and training settings added (Sections 4.5 and 8).                                              |
| **7**  | Provisional numeric targets and the Gate G3 criteria added (Sections 10 and 12).                                                      |
| **8**  | Review cycle corrected so every module has exactly one reviewer. Effort-balance table and shared-task numbers restored (Section 9.0). |
| **9**  | Risk register, glossary, traceability table, and proper references added. Chat transcript removed as a reference.                     |

# 2. Overall description

## 2.1 Problem and objective

AI handwriting tools usually look fake for simple reasons: every copy of a letter has the same shape, the lines are perfectly straight, and the style is not the user’s own. Handwriting fonts and “text to handwriting” tools are built this way.

**Objective:** build and honestly evaluate a system that takes a photo of a person’s handwriting and a typed text, and produces a page in a similar style, where repeated words and letters vary naturally and the written text stays correct. Because the model must work on writers it has never seen, evaluation uses writers held out from training.

**Honest expectation:** with only 657 training writers, a small image size and free GPUs, we expect to capture general style (slant, thickness, size, spacing) and not every fine letter detail. The report must state results as measured, including failures.

## 2.2 Users and scenarios

| **Actor**             | **What they do**                                                 | **What the system must give them**                                    |
|-----------------------|------------------------------------------------------------------|-----------------------------------------------------------------------|
| **End user (writer)** | Provides a photo of their own handwriting and the text to write. | A page image in a similar style, or a clear error saying what to fix. |
| **Team evaluator**    | Runs scripts on locked test data.                                | Reproducible metrics, saved configuration and sample outputs.         |
| **Rater (volunteer)** | Views anonymous pages and answers short questions.               | A clear, short form. No personal data collected.                      |

> **Typical run**
>
> The user opens the command (or the optional simple interface), confirms the photo is their own writing, sees the 10 extracted word crops, types a short lowercase paragraph, and receives a PNG page. If fewer than 10 usable words are found, or the text has unsupported characters, a clear message explains what to change.

## 2.3 Operating environment and constraints

| **Item**                   | **Rule**                                                                                                                                                                                                                       |
|----------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Compute**                | Free tiers only: Google Colab (T4 GPU) and Kaggle notebooks. Sessions can end without warning, so everything must save and resume. Free GPU availability and limits change, so check current quotas before planning long runs. |
| **Budget**                 | Zero. No paid services, cloud APIs or paid datasets.                                                                                                                                                                           |
| **Team**                   | Four members, equal effort (Section 9.0). Everyone reviews one other module.                                                                                                                                                   |
| **Language and framework** | Python 3.10 or newer and PyTorch. One framework only.                                                                                                                                                                          |
| **Image size**             | Words are 32 × 128 grayscale. A change needs change control because it touches every module.                                                                                                                                   |
| **Privacy**                | Reference photos are processed locally, not uploaded to external services, and not stored by default.                                                                                                                          |

## 2.4 Assumptions and dependencies

- The Kaggle IAM mirror is complete enough to use (about 115k word images). **Verified so far:** file count from the Kaggle summary. **Not yet verified:** writer mapping, label file format, license (Section 7).

- A writer-ID mapping can be obtained from an official or published source, or the agreed fallback F1 is used (Section 13).

- A free GPU is available for several training sessions. Training runs must be small enough to survive disconnects.

- At least 20 volunteers (5 per member) and 20 raters can be recruited.

- All members complete their module on time, or the weekly meeting rebalances (Section 12.2).

## 2.5 Scope: Must / Should / Could / Won’t

Priority legend: **MUST** = required for the core result. **SHOULD** = expected if the Must items are on track. **COULD** = only after the core gate. **WON’T** = excluded from this project.

| **ID**   | **Capability**                                                                                                               | **Priority** | **Owner**     |
|----------|------------------------------------------------------------------------------------------------------------------------------|--------------|---------------|
| **S-01** | Word-level generation of lowercase a–z words (1 to 10 letters) conditioned on 10 reference crops, with no per-user training. | **MUST**     | Zaid          |
| **S-02** | Training on IAM with a writer-wise split, Inspector, Writer Check and Reader Check.                                          | **MUST**     | Zaid          |
| **S-03** | Word Cutter: photo to 10 usable word crops, with clear failure messages.                                                     | **MUST**     | Jalal         |
| **S-04** | Page Builder: ordered words, margins, wrapping, newlines, PNG export.                                                        | **MUST**     | Jalal         |
| **S-05** | End-to-end command-line pipeline infer.py.                                                                                   | **MUST**     | Amaanullah    |
| **S-06** | Font baseline and CER/WER metrics.                                                                                           | **MUST**     | Huzaifa       |
| **S-07** | Evaluation: readability, variation, style match, and the blind realism test.                                                 | **MUST**     | All (see 9.0) |
| **S-08** | Volunteer phone-photo test set (20 writers).                                                                                 | **MUST**     | All           |
| **S-09** | Page realism: small seeded irregularities in baseline, spacing and word size.                                                | **SHOULD**   | Jalal         |
| **S-10** | Second independent recognizer for evaluation (in addition to manual transcription).                                          | **COULD**    | Huzaifa       |
| **S-11** | Paper background and colour copied from the photo; slight page tilt.                                                         | **COULD**    | Jalal         |
| **S-12** | Simple Gradio or Streamlit interface.                                                                                        | **COULD**    | Amaanullah    |
| **S-13** | Pretrained ResNet18 start for the Style Encoder, and one controlled ablation.                                                | **COULD**    | Amaanullah    |
| **S-14** | Uppercase, digits, punctuation, words longer than 10 letters, Urdu or other scripts.                                         | **WON’T**    | —             |
| **S-15** | Signatures, exact identity replication, mobile app, cloud deployment, public release.                                        | **WON’T**    | —             |
| **S-16** | Transformers, diffusion models, language models, full-page neural generation.                                                | **WON’T**    | —             |

# 3. Technology rules: what to use and what not to use

> **Why this section exists**
>
> Most scope creep starts with “what if we just use this library or this pretrained model”. This table settles those questions once. If a tool is not listed, ask before using it (Section 12.4).

## 3.1 Allowed tools

| **Tool**                           | **Decision** | **Purpose and rule**                                                                                  | **Owner**           |
|------------------------------------|--------------|-------------------------------------------------------------------------------------------------------|---------------------|
| **Python 3.10+**                   | **USE**      | All code. Core logic lives in .py modules so it can be tested. Notebooks only run or visualise.       | All                 |
| **PyTorch**                        | **USE**      | All networks and training. Pin the version in requirements.txt (match the Colab/Kaggle version).      | All                 |
| **torchvision**                    | **USE**      | Only for small utilities (transforms). No pretrained weights except the optional ResNet18 (S-13).     | Huzaifa, Amaanullah |
| **OpenCV (cv2)**                   | **USE**      | Photo cleaning, thresholding, line and word cutting, page drawing.                                    | Jalal, Huzaifa      |
| **NumPy, pandas**                  | **USE**      | Arrays, manifests and metric tables.                                                                  | All                 |
| **Pillow**                         | **USE**      | Reading images and rendering the baseline font.                                                       | Huzaifa             |
| **matplotlib**                     | **USE**      | Sample grids and result charts.                                                                       | All                 |
| **TensorBoard**                    | **USE**      | Loss curves and sample images during training.                                                        | Zaid                |
| **PyYAML**                         | **USE**      | One shared config.yaml.                                                                               | All                 |
| **pytest**                         | **USE**      | Contract tests and unit tests (Section 11).                                                           | All                 |
| **Git and GitHub**                 | **USE**      | Private repository, feature branches, peer review.                                                    | All                 |
| **Kaggle notebooks, Colab**        | **USE**      | GPU training. The dataset can be attached directly in Kaggle. Save checkpoints to persistent storage. | Zaid                |
| **Google Forms**                   | **USE**      | Realism and style studies, transcription sheets.                                                      | Amaanullah          |
| **SciPy (stats only)**             | **OPTIONAL** | Confidence intervals. Plain formulas are also fine.                                                   | Amaanullah          |
| **Gradio or Streamlit**            | **OPTIONAL** | Simple interface, only after the core gate (S-12).                                                    | Amaanullah          |
| **Pretrained ResNet18 (ImageNet)** | **OPTIONAL** | Start for the Style Encoder, compared with scratch training. One ablation maximum (S-13).             | Amaanullah          |

## 3.2 Not allowed, or allowed only in a limited way

| **Item**                                                        | **Decision**   | **Reason and rule**                                                                                                                                                                     |
|-----------------------------------------------------------------|----------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **TensorFlow, Keras, JAX**                                      | **DO NOT USE** | One framework keeps code compatible and the team able to review each other.                                                                                                             |
| **Transformers, attention models, ViT, TrOCR in the system**    | **DO NOT USE** | Not taught, heavy for a free GPU, and the project promises CNN-based models. An off-the-shelf OCR may be used only as an extra independent evaluator (S-10), never as the Reader Check. |
| **Diffusion models, StyleGAN, CLIP, language models**           | **DO NOT USE** | Out of scope (S-16). Too heavy and unrelated to the taught material.                                                                                                                    |
| **Released code or weights of GANwriting, ScrabbleGAN, HiGAN**  | **STUDY ONLY** | Read the papers and code to understand the ideas. Write your own implementation and cite the papers. Copying code or loading their weights as the generator is not allowed.             |
| **Training on volunteer photos or the test split**              | **DO NOT USE** | Volunteers and the locked test split are for testing only. Tuning on test data invalidates every result.                                                                                |
| **Lowercasing labels of uppercase handwriting**                 | **DO NOT USE** | A capital “A” labelled “a” teaches the model the wrong letter shape. Exclude such images from target training instead.                                                                  |
| **Visible labels or watermarks on generated images**            | **DO NOT USE** | Team decision D4. Safeguards are procedural (Section 5.3).                                                                                                                              |
| **Paid services, external APIs, uploading user photos**         | **DO NOT USE** | Zero budget and privacy rule NFR-04.                                                                                                                                                    |
| **Putting raw dataset, checkpoints or volunteer photos in Git** | **DO NOT USE** | Large, licensed or private. Keep scripts and manifests in Git only.                                                                                                                     |
| **Notebook-only code for core components**                      | **DO NOT USE** | Core logic must be in .py modules with tests.                                                                                                                                           |

# 4. System architecture

## 4.1 Block diagram and ownership

Figure 1 shows the whole system. Block colours show who owns each part. The dashed grey box is what runs when a user generates a page; the dashed purple box is used only while training.

![Figure 1: StyleScript block diagram, coloured by module owner](media/media/947994587ccc18d4a6ddc8d0a1d81623bfadd715.png)

*Figure 1: StyleScript block diagram, coloured by module owner*

## 4.2 Use-time data flow

| **Step** | **Component**        | **Input**                                    | **Output**                            | **Owner**  |
|----------|----------------------|----------------------------------------------|---------------------------------------|------------|
| **1**    | Input check          | Photo path, typed text, consent confirmation | Accepted request or clear error       | Amaanullah |
| **2**    | Word Cutter          | Photo (PNG/JPEG)                             | 10 crops \[10,1,32,128\] plus preview | Jalal      |
| **3**    | Text validation      | Typed text                                   | List of words, ids \[10\] each        | Zaid       |
| **4**    | Style Encoder        | 10 crops                                     | Style vector \[1,128\], computed once | Amaanullah |
| **5**    | Generator (per word) | ids, mask, style, fresh noise                | Word image \[1,1,32,128\]             | Zaid       |
| **6**    | Page Builder         | Ordered word images, line breaks, seed       | Page PNG (no label)                   | Jalal      |
| **7**    | Save                 | Page, seed, checkpoint ID                    | PNG and a small run record            | Amaanullah |

No weights are updated at use time. The only per-user information is the style vector computed in step 4.

## 4.3 Training architecture

Training teaches the Generator and Style Encoder using three judges. Figure 2 shows one generator step.

![Figure 2: How the three judges teach the Generator](media/media/9b3e4303750241ea44c15376d2bb9d48486493d2.png)

*Figure 2: How the three judges teach the Generator*

## 4.4 Roles of the three judges

| **Judge**                     | **Owner**  | **Question it answers**                                     | **Why it is needed**                                                                          |
|-------------------------------|------------|-------------------------------------------------------------|-----------------------------------------------------------------------------------------------|
| **Inspector (discriminator)** | Jalal      | Does this look like real handwriting?                       | Without it the Generator can draw blurry averages that satisfy the other judges.              |
| **Writer Check**              | Amaanullah | Does this look like it was written by the reference writer? | Forces the Generator to actually use the style information. Trained on training writers only. |
| **Reader Check**              | Huzaifa    | Does the image really say the typed word?                   | The Inspector alone cannot tell if the word is correct. Uses CTC loss on a frozen recognizer. |

> **Two important cautions**
>
> • The Writer Check is trained on training writers. It cannot identify an unseen person, and it must not be the only style test (see EV-04).
>
> • A frozen Reader can be fooled by images that it reads correctly but humans cannot. This is why readability is also checked by independent human transcription (EV-02).

## 4.5 Starting network designs

These are **starting designs** to get all four members building in compatible shapes. They are not proven. Tune them using validation results only. Any change to input or output shapes needs change control.

| **Network** | **Owner** | **Starting design** |
|---|---|---|
| **Text Encoder** | Zaid | ids \[B,10\] to Embedding(27, 32, padding_idx=0) to \[B,10,32\], multiplied by the mask.<br>Order is kept (no averaging) so that words like stop and post differ. |
| **Style Encoder** | Amaanullah | Per crop: 4 convolution blocks (32, 64, 128, 256 channels, stride 2, GroupNorm, LeakyReLU), global average pool to 256, Linear to 128.<br>Then mean over the 10 crops to give style \[B,128\]. The mean makes the result independent of crop order. |
| **Generator** | Zaid | 1\. Per position, join embedding (32), noise (8) and projected style (32) then Linear to 128 with ReLU. Zero the padded positions.<br>2\. Two Conv1d layers (kernel 3) along the letter positions so neighbouring letters can influence each other.<br>3\. Resample the 10 positions to 16 columns by linear interpolation to get a map of shape \[B,128,1,16\].<br>4\. Decoder of transposed convolutions: two height-only steps (1 × 16 to 4 × 16), then three doubling steps (8 × 32, 16 × 64, 32 × 128). Final Conv to 1 channel and Tanh.<br>Keep it to a few million parameters at most. Print the count. |
| **Inspector** | Jalal | 4 convolution blocks (kernel 4, stride 2, 64 to 256 channels, LeakyReLU 0.2) with spectral normalisation (a standard trick that keeps the Inspector from overpowering the Generator), global pool, Linear to one logit.<br>Hinge loss to start. |
| **Writer Check** | Amaanullah | Same body as the Style Encoder (separate weights), Linear to the number of training writers. Cross-entropy loss. Train on real images, then freeze. |
| **Reader Check** | Huzaifa | CNN reduces the image to 32 time steps, then Conv1d layers to 27 classes (blank + a–z), log_softmax, CTCLoss(blank=0, zero_infinity=True).<br>Start with convolution only. Add one small bidirectional recurrent layer only if real-image CER stays above target (a documented exception to the CNN-only rule). |

# 5. Requirements

## 5.1 Functional requirements (FR)

| **ID**    | **Requirement**                                                                                                                                                           | **Priority** | **Owner**                 | **Test** |
|-----------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------|---------------------------|----------|
| **FR-01** | Accept a PNG or JPEG reference photo. Show the intended-use notice and require the user to confirm it is their own handwriting or that they have the writer’s permission. | **MUST**     | Amaanullah                | T05      |
| **FR-02** | Reject unreadable or invalid files. Extract and preview 10 distinct usable word crops. If fewer than 10 are found, say so and ask for another photo.                      | **MUST**     | Jalal                     | T05      |
| **FR-03** | Accept lowercase text with spaces and newlines. Collapse repeated spaces. Reject unsupported characters or words over 10 letters, naming the word.                        | **MUST**     | Zaid                      | T02      |
| **FR-04** | Encode the 10 crops once and generate each word without updating any weights.                                                                                             | **MUST**     | Amaanullah, Zaid          | T06      |
| **FR-05** | Use fresh noise for every generated word. Allow a recorded seed for reproducible runs.                                                                                    | **MUST**     | Zaid                      | T06      |
| **FR-06** | Place words in input order after trimming padding, wrap lines at the margins, keep explicit newlines, export a PNG.                                                       | **MUST**     | Jalal                     | T07      |
| **FR-07** | Page realism: apply small seeded irregularities to baseline, spacing and word size.                                                                                       | **SHOULD**   | Jalal                     | T07      |
| **FR-08** | Return clear errors for a missing checkpoint, wrong tensor shape, failed segmentation and failed inference.                                                               | **MUST**     | Amaanullah                | T05, T06 |
| **FR-09** | Run all evaluations on locked splits and store metrics, configuration, seeds and sample outputs.                                                                          | **MUST**     | Huzaifa and metric owners | T08      |
| **FR-10** | Provide infer.py with arguments for reference photo, text (or text file), output path, seed and checkpoint folder.                                                        | **MUST**     | Amaanullah                | T06      |
| **FR-11** | Copy paper colour and background from the photo; add a slight page tilt.                                                                                                  | **COULD**    | Jalal                     | T07      |
| **FR-12** | Provide a simple Gradio or Streamlit interface that calls the same functions as infer.py.                                                                                 | **COULD**    | Amaanullah                | Manual   |

## 5.2 Non-functional requirements (NFR)

| **ID**     | **Requirement**                                                                                                 |
|------------|-----------------------------------------------------------------------------------------------------------------|
| **NFR-01** | Inference must run on CPU. Report latency per word and per page on CPU and GPU.                                 |
| **NFR-02** | Every run records seed, split version, configuration and checkpoint ID.                                         |
| **NFR-03** | Invalid input is never silently truncated or changed. The user sees what was rejected and why.                  |
| **NFR-04** | Reference photos are not sent to external services and are not stored by default.                               |
| **NFR-05** | Code is modular, documented and consistently formatted, with pinned dependencies and a runnable smoke test.     |
| **NFR-06** | Training can resume after interruption with optimizer state, step count, random state and split version intact. |
| **NFR-07** | Models fit and train on a free T4 GPU at the chosen batch size without running out of memory.                   |

## 5.3 Responsible use and data protection (RU)

Team decision D4: generated images carry no visible text. The safeguards below are procedural and apply to everyone.

| **ID**    | **Requirement**                                                                                                                                                                                                                                            |
|-----------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **RU-01** | Reference photos are used only with the writer’s consent: their own handwriting, or written or recorded permission. The intended-use notice is shown by infer.py, the optional interface and the README before processing. It is not written on any image. |
| **RU-02** | Signature generation is not supported. Inputs that are signatures are out of scope.                                                                                                                                                                        |
| **RU-03** | Checkpoints, volunteer photos and study pages stay inside the team and instructors. The repository is private. Nothing is publicly released.                                                                                                               |
| **RU-04** | Volunteers give consent, are labelled V01 to V20, can ask for deletion, and are used for testing and studies only, never for training.                                                                                                                     |
| **RU-05** | Raters in the realism test are told that some pages are computer-generated. No personal data is collected from them.                                                                                                                                       |
| **RU-06** | The report states limitations honestly and does not claim exact identity replication.                                                                                                                                                                      |
| **RU-07** | IAM is for non-commercial research. Cite the IAM paper and name the Kaggle mirror. Do not commit the raw dataset.                                                                                                                                          |

*Note: an invisible provenance note inside the PNG file metadata is technically possible. It is **off by default** and would need approval through change control.*

# 6. Interface contracts

> **Why contracts matter**
>
> Four people are building four separate networks. They only fit together if every tensor has the agreed shape, range and meaning. **Do not change a shape inside your module.** Propose the change through Section 12.4, then everyone updates together.

## 6.1 Tensors and data

B = batch size. K = 10 reference crops. PyTorch channel-first order.

| **Object**           | **Type and shape**                         | **Meaning and rules**                                                                                                                                           |
|----------------------|--------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Word image**       | float32 \[B,1,32,128\]                     | Grayscale. White background = +1, dark ink = −1. Aspect ratio kept. If the word is too wide, scale it down to fit 128. Pad on the right with +1. Never stretch. |
| **Reference images** | float32 \[B,10,1,32,128\]                  | 10 distinct crops from the same writer. Any word text, including capitals and punctuation (see DATA-02). Same normalisation.                                    |
| **Text ids**         | int64 \[B,10\]                             | 0 = PAD, 1 to 26 = a to z. Also lengths \[B\] (1 to 10) and mask \[B,10\] (True where a real letter).                                                           |
| **Text embeddings**  | float32 \[B,10,32\]                        | Ordered, not averaged. PAD positions zeroed.                                                                                                                    |
| **Style vector**     | float32 \[B,128\]                          | One vector per reference set.                                                                                                                                   |
| **Noise**            | float32 \[B,10,8\]                         | From a normal distribution. Seed recorded. Starting value, tuned in Phase 3.                                                                                    |
| **Generator output** | float32 \[B,1,32,128\]                     | Same range and orientation as real images (Tanh).                                                                                                               |
| **Writer labels**    | int64 \[B\]                                | Index of the training writer. Mapping file stored. Test writers never appear.                                                                                   |
| **Reader output**    | log-probs \[32,B,27\], input lengths \[B\] | Class 0 = CTC blank, classes 1 to 26 = a to z. PAD is never passed to CTC as a target.                                                                          |
| **Inspector output** | float32 \[B,1\]                            | One real/fake logit per image.                                                                                                                                  |
| **Page canvas**      | uint8 1754 × 1240                          | A4 at 150 dpi. Starting margins 100 px, line height 96 px, word images scaled about 2× (config values).                                                         |

## 6.2 Conventions everyone follows

- Convert to uint8 only when saving a picture. Inside code, always use \[-1,1\] float32.

- No hidden resizing, normalising or flipping inside any module. If you need it, it is in the data loader, and documented.

- Frozen networks (Reader Check, Writer Check) are set to eval() and have requires_grad turned off, but gradients must still flow **through** them to the generated image.

- Every function that uses randomness takes a seed or a generator object.

- All shapes are asserted at module boundaries in code, so mismatches fail early with a clear message.

## 6.3 Function interfaces

| **Component**       | **Call**                                                                       | **Owner**  |
|---------------------|--------------------------------------------------------------------------------|------------|
| **Dataset item**    | dataset\[i\] returns refs, target, ids, length, mask, writer_idx, sample ids   | Huzaifa    |
| **Text encoder**    | TextEncoder(ids, mask) returns \[B,10,32\]                                     | Zaid       |
| **Style Encoder**   | StyleEncoder(refs) returns \[B,128\]                                           | Amaanullah |
| **Generator**       | Generator(ids, mask, style, noise) returns \[B,1,32,128\]                      | Zaid       |
| **Word generation** | generate_word(text, style, seed) returns \[1,32,128\]                          | Zaid       |
| **Reader Check**    | Reader(image) returns log-probs and lengths; reader_loss(images, ids, lengths) | Huzaifa    |
| **Writer Check**    | WriterCheck(image) returns logits; writer_loss(images, writer_idx)             | Amaanullah |
| **Inspector**       | Discriminator(image) returns logit; d_loss(real, fake); g_adv_loss(fake)       | Jalal      |
| **Word Cutter**     | WordCutter.cut(path) returns crops \[10,1,32,128\], preview image, report      | Jalal      |
| **Page Builder**    | PageBuilder.build(word_images, breaks, seed) returns page array                | Jalal      |
| **Full pipeline**   | python infer.py --reference P --text T --out O --seed S --ckpt C               | Amaanullah |

## 6.4 Manifest and configuration

**Manifest columns** (master_manifest.csv, created by Huzaifa): word_id, image_path, form_id, writer_id, text, text_len, is_target_eligible, split. Split manifests contain only train, val or test rows and are hashed once locked.

**Shared configuration keys** (config.yaml): seed, canvas_h (32), canvas_w (128), max_len (10), num_refs (10), style_dim (128), emb_dim (32), noise_dim (8), batch_size, lr_g, lr_d, betas, lambda_adv, lambda_style, lambda_text, ckpt_dir, split_hash. Nobody hard-codes these values inside modules.

# 7. Data specification

> **In one paragraph**
>
> We train on IAM word images (English handwriting, 657 writers, about 115,000 words). The team found a copy on Kaggle because the official site would not load. The images look complete, but **the file that says which writer wrote which word is missing from the file list.** Without it we cannot split by writer or train the Writer Check honestly. Section 7.3 shows how to fix this, and Section 13 gives the fallback.

## 7.1 What we know about the Kaggle dataset

Source: Kaggle dataset iam_handwriting_word_database by user nibinv23 (a third-party upload, not the official IAM site). Findings below come from the team’s screenshots of the Kaggle page.

| **Item**             | **What the page shows**                                                                                                                                                                                                 | **Status**            |
|----------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------|
| **Version and size** | Version 2, 1.16 GB.                                                                                                                                                                                                     | Recorded              |
| **Files**            | A folder iam_words and a text file words_new.txt. Summary: about 115k files, of which about 115k are PNG and 2 are TXT.                                                                                                 | Recorded              |
| **Folder preview**   | Kaggle’s preview says the iam_words directory is empty, although the summary shows 115k PNGs. Most likely a preview limit with a huge folder.                                                                           | Confirm in a notebook |
| **Description**      | Copy of the official IAM text: 657 writers, 1,539 pages, 5,685 sentences, 13,353 lines, 115,320 words, scanned at 300 dpi, 256 gray levels. It also mentions XML label files, which are not in this mirror’s file list. | Recorded              |
| **License field**    | “Unknown” on Kaggle. The original IAM database is for non-commercial research use only.                                                                                                                                 | Document in report    |
| **Community**        | About 55 upvotes and 38 public notebooks, which can show how others read these files.                                                                                                                                   | Optional help         |

## 7.2 Data acceptance gate (DATA-01)

Owner: Huzaifa, with one reviewer (Zaid). Do this in a Kaggle notebook with the dataset attached, before any training code is written.

| **Check**                                                                      | **Result so far**                                       | **Status**  |
|--------------------------------------------------------------------------------|---------------------------------------------------------|-------------|
| Word-image count is about 115,320                                              | Kaggle summary says 115k PNG. Exact count not measured. | **PENDING** |
| File names follow the IAM pattern (form-line-word, for example a01-000u-00-00) | Not yet inspected.                                      | **PENDING** |
| Label file gives the typed word for each image                                 | words_new.txt exists. Its columns are unknown.          | **PENDING** |
| The second TXT file is identified                                              | Unknown.                                                | **PENDING** |
| Writer mapping (which writer wrote which form or word)                         | No forms.txt, XML or writer column in the file list.    | **OPEN**    |
| Spot check: 20 random image and label pairs match                              | Not done.                                               | **PENDING** |
| License conditions written down                                                | Kaggle: Unknown. IAM: non-commercial research.          | **PENDING** |

## 7.3 How to resolve the writer mapping

A **form ID is not a writer ID**. IAM has 1,539 pages from 657 writers, so one writer can have several forms. Splitting by form would put the same writer in train and test. Try these in order:

| **Path** | **What to do**                                                                                                                                                                                      | **Watch out for**                                                                                                                                                                                  |
|----------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **A**    | Get the official IAM ascii/forms.txt (maps each form to its writer). Register on the official IAM site and retry the download.                                                                      | The site was not loading for the team. Try again at another time or network. It needs free registration.                                                                                           |
| **B**    | Use published writer-labelled word lists, for example the IAM word lists from the FragNet writer-identification work. Their file names begin with the writer ID (format 000-a01-107u-00-01-We.png). | Third-party files. Check how many of our images they cover. Use them only for the word-to-writer mapping, not their train/test split, because writer-identification splits reuse the same writers. |
| **C**    | Look for another IAM copy that includes the ascii folder.                                                                                                                                           | Verify counts and a few images before trusting it. Do not mix two copies.                                                                                                                          |
| **F1**   | If A to C all fail, use the agreed fallback (Section 13): treat each form as a pseudo-writer for training only, and make all unseen-writer claims on the volunteers.                                | Needs approval from all four members. IAM-internal results then cannot claim unseen writers.                                                                                                       |

## 7.4 Filtering, references and splits (DATA-02)

- **Target words:** an image is a valid training target only if its label is exactly 1 to 10 lowercase letters a–z. Do not change case or remove punctuation to make a label fit. Everything else is simply not a target.

- **Reference crops:** the 10 references for a sample are 10 distinct images from the **same writer**, with **any** label (capitals, digits and punctuation included), never including the target. This matches what the Word Cutter produces from a real photo. If training used only clean lowercase references, the model would see a different kind of input at use time.

- **Writer eligibility:** a writer needs at least min_eligible_targets valid targets (starting value 20) and at least 10 reference candidates. Others are excluded and logged.

- **Split:** 80% / 10% / 10% of writers for train / validation / test, deterministic with a fixed seed. No writer appears in two splits. Save the three manifests and a hash. The test manifest is locked once created.

- **Seen and unseen words:** on held-out writers, report results separately for words that appear in the training vocabulary and words that do not.

- **Sampling:** sample evenly across writers (each writer capped per epoch) so a few prolific writers do not dominate. Count and report letter and word-length frequencies.

- **Leakage test (T01):** automated check that writers are disjoint, references come from the target’s writer, and the target is not among its references.

## 7.5 Preprocessing and augmentation (DATA-03)

1.  Read as grayscale. Keep the raw files unchanged.

2.  Crop to the ink with a small margin.

3.  Scale to height 32 keeping the aspect ratio. If the width then exceeds 128, scale down to fit 128.

4.  Pad on the right with white. Map to \[-1,1\] (white = +1).

5.  Record the original width so the Page Builder can trim padding later.

6.  Training only: small rotation (about ±3°), small shear, small horizontal stretch (about ±10%), small brightness and contrast change. No flips. Nothing that erases style, such as heavy blur. **Never augment validation or test data.**

> **Check in Phase 1**
>
> At 32 × 128, a 10-letter word is scaled down quite a lot. Look at 20 real 8 to 10 letter words after preprocessing. If they are not legible, raise the issue at once: options are fewer letters (for example 8) or a larger canvas, both through change control.

## 7.6 Volunteer phone-photo set (DATA-04)

This is the only real test that the system works from a phone photo of a person outside IAM. Each member collects 5 volunteers (20 in total).

| **Item**                       | **Rule**                                                                                                                                                                                |
|--------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **What each volunteer does**   | Writes one page on plain paper with their normal pen, using the printed paragraph in Appendix B (it contains every letter and about 50 words). Writes some extra free lines at the end. |
| **Photo**                      | Taken with a phone, in daylight, no flash, page flat and fully visible. Save as PNG or JPEG.                                                                                            |
| **Consent and IDs**            | Consent text in Appendix B. Volunteers are labelled V01 to V20. No names in file names. Store photos privately, outside Git.                                                            |
| **How the photos are used**    | Reference photos for the full pipeline, the Word Cutter test, the readability test and the realism and style studies. Never for training or tuning.                                     |
| **Reference versus test text** | Reference crops come from a different part of the page than the lines used as real stimuli in the realism test.                                                                         |

## 7.7 Data deliverables

Dataset audit report, writer map, master and split manifests with hashes, preprocessing script, sample preview, data loader with tests, rejection report, license note, automated leakage test, and the volunteer collection log. Raw data never goes into Git.

# 8. Training specification

## 8.1 Order of work

Build bottom-up so every piece is tested alone before it is combined:

1.  Data loader and manifests (Huzaifa). Everyone uses it.

2.  Reader Check trained on real images, then frozen (Huzaifa).

3.  Writer Check trained on real images, then frozen (Amaanullah).

4.  Generator, Style Encoder and Inspector forward-pass tests with random data (Zaid, Amaanullah, Jalal).

5.  Smoke tests S1 to S7 (Section 8.5).

6.  Joint training on a small vocabulary, then the gate G3 review (Section 12).

7.  Full training with the best settings, then freeze the checkpoint.

## 8.2 Update rules

**Inspector step:**

- Generate fake images and **detach** them so the Generator is not updated in this step.

- Loss: hinge, mean(relu(1 - D(real))) + mean(relu(1 + D(fake))). Update the Inspector only.

**Generator step:**

- Generate fake images again. **Do not detach** them here.

- Loss: L_G = a × L_adv + b × L_style + c × L_text, where L_adv = -mean(D(fake)), L_style is cross-entropy of the Writer Check against the reference writer’s label, and L_text is the CTC loss of the Reader Check against the typed word.

- The Writer Check and Reader Check are frozen (eval(), no weight updates) but gradients flow through them. Update the Generator and Style Encoder only.

## 8.3 Starting settings

These are common GAN defaults used as a starting point. They are not tuned for this project.

| **Setting**              | **Starting value**                                                                                                                           |
|--------------------------|----------------------------------------------------------------------------------------------------------------------------------------------|
| **Optimizer**            | Adam, learning rate 2e-4 for Generator/Style Encoder and for the Inspector, betas (0.5, 0.999).                                              |
| **Batch size**           | 32\. Reduce if out of memory.                                                                                                                |
| **Loss weights a, b, c** | 1.0, 1.0, 1.0. Change one at a time, at most 3 values each, judged on validation only.                                                       |
| **Mixed precision**      | Off at first (CTC and GAN training are easier to debug in full precision).                                                                   |
| **Run length**           | Run in blocks short enough that a session loss wastes little, with a checkpoint after every epoch. Set a GPU-hour budget per run in Phase 3. |
| **Seeds**                | Fixed seed for data splits and a different recorded seed per run.                                                                            |

## 8.4 Checkpoints and compute

- Save Generator, Style Encoder, Inspector, optimizers, step and epoch, random states, configuration and split hash. Keep the last 3 and the best by validation.

- Save to storage that survives the session: Google Drive for Colab, or the notebook output and a Kaggle dataset for Kaggle. Copy the best checkpoint out before a session ends.

- Test resume once on purpose (T04): stop a run, restart it, and confirm the loss curve continues smoothly.

- Only one training script (train.py) and one config file are used by everyone. No private copies.

## 8.5 Smoke tests (Phase 1)

| **ID** | **Test**                                                                  | **Passes when**                                                                                           | **Owner**  |
|--------|---------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------|------------|
| **S1** | Load 32 samples and save a preview grid.                                  | Shapes and range match Section 6. Images look like words.                                                 | Huzaifa    |
| **S2** | Reader overfits 200 real words.                                           | CER on those 200 words is near zero.                                                                      | Huzaifa    |
| **S3** | Generator memorises 200 words using a plain reconstruction loss (no GAN). | Outputs are recognisably the right words.                                                                 | Zaid       |
| **S4** | Writer Check overfits a few writers.                                      | Training accuracy near 100%.                                                                              | Amaanullah |
| **S5** | Inspector separates real images from noise images.                        | Accuracy near 100% within a few steps.                                                                    | Jalal      |
| **S6** | One joint step on a small batch.                                          | All losses finite. Gradients reach Generator and Style Encoder. Frozen networks have no weight gradients. | Zaid       |
| **S7** | Stop and resume a training run.                                           | Step, optimizer and split hash restored.                                                                  | Zaid       |

If S3 fails, do not start GAN training. Fix the data path, shapes and gradients first.

## 8.6 Experiment policy

- Tune on validation writers only. The test split is opened once, after the protocol is frozen (Section 10.5).

- Log every run: configuration, seed, checkpoint ID, GPU hours, and sample grids.

- At most one controlled ablation (S-13) and only after the core gate.

- Report failed runs and failure images. A negative result with evidence is an acceptable result.

## 8.7 Troubleshooting guide

| **Symptom**                                           | **Likely cause**                                         | **First thing to try**                                               |
|-------------------------------------------------------|----------------------------------------------------------|----------------------------------------------------------------------|
| **Every word looks the same, whatever the text**      | Generator ignores the text, or the mask is wrong         | Raise c (text loss). Check the mask and embeddings.                  |
| **The same word looks identical for different seeds** | Noise ignored (collapse)                                 | Check the variation score. Weaken the Inspector or raise noise size. |
| **Output is grey and blurry**                         | Adversarial signal too weak                              | Raise a. Confirm the Inspector is training.                          |
| **Inspector accuracy close to 100%**                  | Inspector too strong                                     | Lower its learning rate. Confirm spectral normalisation is active.   |
| **Changing the style vector changes nothing**         | Style weight too low or no gradient to the Style Encoder | Raise b. Check gradients reach the Style Encoder.                    |
| **CTC loss is infinite or NaN**                       | Output too short for the label, or wrong lengths         | Use zero_infinity=True. Check input and target lengths.              |

# 9. Module specifications

## 9.0 How the work is split fairly

**Rule:** every member owns at least one neural network that they build, train and validate, plus at least one substantial engineering or evaluation component, plus the same shared duties. The table scores each component by difficulty (1 to 5) and planned effort (points). The scores are the author’s planning estimates, not measurements. Recalibrate them at the end of Phase 1 using real hours (Section 12.2).

| **Component**                                        | **Diff.** | **Effort** | **Owner**  | **Type**        |
|------------------------------------------------------|-----------|------------|------------|-----------------|
| IAM data pipeline, manifests, leakage tests          | 2         | 3          | Huzaifa    | Engineering     |
| Reader Check (CNN + CTC)                             | 5         | 5          | Huzaifa    | Neural network  |
| Font baseline, CER/WER, transcription tools          | 2         | 2.5        | Huzaifa    | Evaluation      |
| Text Encoder + Generator                             | 5         | 5          | Zaid       | Neural network  |
| Trainer: loop, loss mixing, checkpoint/resume        | 3         | 4          | Zaid       | Engineering     |
| Variation score, sample grids, seed tests            | 2         | 1.5        | Zaid       | Evaluation      |
| Style Encoder + Writer Check                         | 4         | 4          | Amaanullah | Neural network  |
| Style-match evaluation                               | 3         | 1.5        | Amaanullah | Evaluation      |
| Human studies, volunteer protocol, statistics        | 2         | 3          | Amaanullah | Evaluation      |
| Pipeline integration, infer.py, errors, consent flow | 3         | 2.5        | Amaanullah | Engineering     |
| Inspector + adversarial loss + stability             | 4         | 4          | Jalal      | Neural network  |
| Word Cutter (classical vision)                       | 4         | 4          | Jalal      | Computer vision |
| Page Builder                                         | 3         | 3          | Jalal      | Computer vision |

| **Member**              | **Total effort** | **Neural networks owned** | **Why the total is set this way**                                                                            |
|-------------------------|------------------|---------------------------|--------------------------------------------------------------------------------------------------------------|
| **Huzaifa Nawaid**      | 10.5             | 1                         | Reader is the hardest single recognizer task; data work is large but well defined.                           |
| **Zaid Ali Khan**       | 10.5             | 1                         | Hardest network and on the critical path. Slightly fewer side tasks because training time eats the schedule. |
| **Muhammad Amaanullah** | 11               | 2                         | Two small CNNs plus integration and all human studies.                                                       |
| **Jalal Gul**           | 11               | 1                         | Adversarial training plus the hardest classical vision task.                                                 |

### Shared tasks (identical for every member)

| **Task**                                                                          | **Amount per member**                 |
|-----------------------------------------------------------------------------------|---------------------------------------|
| **Collect volunteer handwriting**                                                 | 5 volunteers each (20 in total)       |
| **Recruit realism-test raters**                                                   | At least 6 each (24 or more in total) |
| **Write the report sections for your own module**                                 | Your module                           |
| **Review one other member’s module**                                              | Exactly one (cycle below)             |
| **Weekly meeting, effort log and issue log**                                      | Every week                            |
| **Present part of the final demo and answer viva questions on the whole project** | Equal time each                       |

### Review cycle (each module has exactly one reviewer)

| **Reviewer**   | **Reviews**           | **What the review must check**                                                               |
|----------------|-----------------------|----------------------------------------------------------------------------------------------|
| **Zaid**       | Module 1 (Huzaifa)    | Splits, leakage tests, loader shapes and range, Reader checkpoint and loss API.              |
| **Amaanullah** | Module 2 (Zaid)       | Generator shapes, conditioning on style, trainer update order, checkpoint resume.            |
| **Jalal**      | Module 3 (Amaanullah) | Style Encoder, Writer Check training labels, infer.py error handling.                        |
| **Huzaifa**    | Module 4 (Jalal)      | Inspector loss and shapes, Word Cutter on varied photos, Page Builder trimming and wrapping. |

**If someone is overloaded:** say so at the weekly meeting. Tasks move between members only by a recorded decision, and the effort table is updated so the total stays balanced.

## 9.1 Module 1: Data and Reader

> **Module 1: Data and Reader**
>
> Owner: Huzaifa Nawaid

> **In plain words**
>
> Make sure everyone gets clean, correctly labelled, leak-free data, and build the judge that checks whether the generated image really says the word that was typed.

| **Item**                  | **Detail**                                                                          |
|---------------------------|-------------------------------------------------------------------------------------|
| **Owner**                 | Huzaifa Nawaid (02-131242-090)                                                      |
| **Neural network**        | Reader Check (CNN with CTC loss)                                                    |
| **Other components**      | IAM data pipeline, font baseline, CER/WER metrics, transcription sheets             |
| **Planned effort**        | 10.5 points                                                                         |
| **Reviewed by / reviews** | Reviewed by Zaid. Reviews Module 4 (Jalal).                                         |
| **Phases**                | P0 audit, P1 loader and Reader overfit, P2 Reader target, P5 readability evaluation |

### Task list (do in this order)

| **ID**    | **Task**                  | **What to do**                                                                                                                                                                                                      | **Done when**                                                                              |
|-----------|---------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------|
| **M1-T1** | Dataset audit             | In a Kaggle notebook, count PNGs, read both TXT files, print the first lines, view 20 random image and label pairs, compare counts with the official numbers (115,320 words, 657 writers). Note the license.        | One-page audit report with every row of Section 7.2 filled in and reviewed by Zaid.        |
| **M1-T2** | Writer mapping            | Follow Section 7.3: paths A, B, C in order. Build writer_map.csv (word, form, writer). Trigger fallback F1 only with team approval.                                                                                 | Every kept image has a writer ID, or F1 is approved and recorded.                          |
| **M1-T3** | Master manifest           | Parse labels. Create the manifest (Section 6.4). Mark is_target_eligible for labels matching 1 to 10 letters a–z exactly. Do not change any label.                                                                  | No missing files. Table of letter and length counts.                                       |
| **M1-T4** | Splits and leakage test   | Deterministic 80/10/10 writer split with fixed seed. Exclude writers with too few samples. Save manifests and hash. Write test T01.                                                                                 | T01 passes. Test manifest hash is recorded and locked.                                     |
| **M1-T5** | Dataset and loader        | Return refs \[10,1,32,128\], target, ids, length, mask, writer index, sample ids. Preprocess as Section 7.5. Training-only augmentation. Even sampling across writers.                                              | Shape and range tests pass. Preview grid saved. Loader does not starve the GPU.            |
| **M1-T6** | Reader Check              | Build the Section 4.5 design. Train on real train images, validate CER on val. Expose Reader(image) and reader_loss. Check that loss.backward() gives finite gradients on the input image while weights are frozen. | Real validation CER at or below 20% (provisional). Smoke test S2 passes. Checkpoint saved. |
| **M1-T7** | Font baseline             | Choose 3 to 5 free handwriting fonts (check licences). Render words and lines with small random shifts and tilts, through the same 32 × 128 pipeline.                                                               | baseline/render_font.py and a sample sheet.                                                |
| **M1-T8** | Metrics and transcription | Implement CER and WER yourself and cross-check with a library. Create the transcription sheet (Section 10.4) and the scoring script.                                                                                | Tests on known strings pass. Report template ready.                                        |

### Inputs and outputs

| **Direction** | **Detail**                                                                                                |
|---------------|-----------------------------------------------------------------------------------------------------------|
| **Receives**  | Kaggle dataset, writer mapping, shared config, contracts (Section 6).                                     |
| **Provides**  | Loader and manifests to everyone; Reader and reader_loss to Zaid; CER/WER and baseline to the evaluation. |

### Files you own

data/ scripts and manifests, data/loader.py, models/reader.py, baseline/render_font.py, evaluation/metrics.py, tests/test_data.py.

### Common mistakes to avoid

- Treating a form ID as a writer ID.

- Filtering the reference crops to lowercase only (they must be any words from the writer).

- Lowercasing capital-letter labels so they pass the filter.

- Forgetting log_softmax, or giving CTC the wrong tensor order \[T,B,C\].

- Using validation or test images when training the Reader.

## 9.2 Module 2: Generator and Trainer

> **Module 2: Generator and Trainer**
>
> Owner: Zaid Ali Khan

> **In plain words**
>
> Build the network that draws the word and the training loop that teaches it using feedback from the three judges. This module is on the critical path: if it slips, everything slips, so everyone helps debug their own judge.

| **Item**                  | **Detail**                                                                                     |
|---------------------------|------------------------------------------------------------------------------------------------|
| **Owner**                 | Zaid Ali Khan (02-131242-123)                                                                  |
| **Neural network**        | Text Encoder and Generator                                                                     |
| **Other components**      | Trainer, checkpoint and resume, variation score, sample grids                                  |
| **Planned effort**        | 10.5 points                                                                                    |
| **Reviewed by / reviews** | Reviewed by Amaanullah. Reviews Module 1 (Huzaifa).                                            |
| **Phases**                | P1 text pipeline and overfit test, P2 trainer, P3 joint training and gate G3, P4 full training |

### Task list (do in this order)

| **ID**    | **Task**               | **What to do**                                                                                                                                                                   | **Done when**                                                                                     |
|-----------|------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------|
| **M2-T1** | Text pipeline          | Validate text (a–z, 1 to 10 letters, clear errors naming the word). Produce ids \[10\], length and mask. Embedding with padding_idx=0.                                           | T02 passes. Stop and post give different embeddings.                                              |
| **M2-T2** | Generator              | Build the Section 4.5 design. Accept ids, mask, style and noise. Output \[B,1,32,128\] in \[-1,1\]. Print parameter count.                                                       | Forward test with random inputs: shape, range, finite values. PAD positions do not change output. |
| **M2-T3** | Overfit smoke test     | With a plain reconstruction loss (no GAN), make the Generator memorise 200 words from the loader.                                                                                | S3 passes: outputs are recognisably the right words. If not, stop and debug.                      |
| **M2-T4** | Trainer                | One train.py and one config. Inspector step then Generator step (Section 8.2). Frozen judges in eval(). TensorBoard logging of losses and sample grids.                          | S6 passes: finite losses, gradients reach the Generator and Style Encoder.                        |
| **M2-T5** | Checkpoint and resume  | Save and restore everything in Section 8.4. Keep last 3 and best.                                                                                                                | T04 passes after a deliberate interruption.                                                       |
| **M2-T6** | Variation and samples  | generate_word(text, style, seed). Variation score: mean pairwise difference of 10 generations of the same word with different seeds. Log it during training as a collapse alarm. | EV-05 script works. Same seed gives the same image.                                               |
| **M2-T7** | Controlled experiments | Run the baseline setting, then tune a, b, c on validation (at most 3 values each). Keep a failure gallery and a GPU-hour log.                                                    | Training report with curves, samples, failures and runtime.                                       |
| **M2-T8** | Interface hand-off     | Stable load_generator(ckpt) and generate_word for infer.py. Short README.                                                                                                        | Amaanullah can generate a word with two lines of code.                                            |

### Inputs and outputs

| **Direction** | **Detail**                                                                                                |
|---------------|-----------------------------------------------------------------------------------------------------------|
| **Receives**  | Loader and Reader (Huzaifa), Style Encoder and Writer Check (Amaanullah), Inspector and its loss (Jalal). |
| **Provides**  | Generator, trainer, checkpoints, generate_word, variation score.                                          |

### Files you own

models/text_encoder.py, models/generator.py, train.py, configs/, evaluation/variation.py, tests/test_generator.py.

### Common mistakes to avoid

- Forgetting to detach fake images in the Inspector step, or detaching them in the Generator step.

- Leaving frozen networks in train() mode (batch norm then changes).

- Changing a tensor shape on your own instead of through change control.

- Tuning on the test split, or reading test metrics during training.

- Waiting until the end to test resume. Test it in Phase 1.

## 9.3 Module 3: Style, Pipeline and Human Studies

> **Module 3: Style, Pipeline and Human Studies**
>
> Owner: Muhammad Amaanullah

> **In plain words**
>
> Teach the system to read a person’s style from their sample words, check that style is really used, connect every part into one working program, and run the human tests that show whether it works.

| **Item**                  | **Detail**                                                                |
|---------------------------|---------------------------------------------------------------------------|
| **Owner**                 | Muhammad Amaanullah (02-131242-108)                                       |
| **Neural networks**       | Style Encoder and Writer Check                                            |
| **Other components**      | Style evaluation, infer.py, human studies, volunteer protocol, statistics |
| **Planned effort**        | 11 points                                                                 |
| **Reviewed by / reviews** | Reviewed by Jalal. Reviews Module 2 (Zaid).                               |
| **Phases**                | P1 networks, P2 Writer Check target, P4 integration, P5 studies           |

### Task list (do in this order)

| **ID**    | **Task**                     | **What to do**                                                                                                                                                        | **Done when**                                                                                                |
|-----------|------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------|
| **M3-T1** | Style Encoder                | Build the Section 4.5 design: shared CNN per crop, then the mean over 10 crops to \[B,128\]. Use GroupNorm.                                                           | Shape test passes. Shuffling the 10 crops gives the same style vector.                                       |
| **M3-T2** | Writer Check                 | CNN classifier on single word images, trained with cross-entropy on training writers only. Store the writer-index mapping. Freeze after training. Expose writer_loss. | Validation top-1 at or above 25% (provisional; chance is reported). S4 passes. No test writer in the labels. |
| **M3-T3** | Style loss interface         | Agree with Zaid how L_style is computed. Verify gradients reach the generated image while the Writer Check weights stay frozen.                                       | S6 gradient check passes.                                                                                    |
| **M3-T4** | Style swap test              | Generate the same word with style vectors from two different writers. Check that the output and the Writer Check prediction change.                                   | Visible and measurable difference reported. If none, tell Zaid (risk R6).                                    |
| **M3-T5** | infer.py pipeline            | Connect consent prompt, Word Cutter, text validation, Style Encoder, per-word generation, Page Builder, save and run record. Clear errors (FR-08).                    | T05 and T06 pass on CPU and GPU with sample inputs.                                                          |
| **M3-T6** | Volunteer protocol           | Write the instruction sheet and consent text (Appendix B). Track the 20 volunteers, IDs and storage.                                                                  | 20 volunteer photos collected and logged.                                                                    |
| **M3-T7** | Human studies                | Build the realism test and style-match forms (Section 10.2, 10.3). Rotate stimuli. Write the analysis script with confidence intervals.                               | At least 20 raters finished. Results table with counts and intervals.                                        |
| **M3-T8** | Independent style evaluation | Implement the independent style measure of EV-04 (human matching task plus an automatic similarity). Do not use the Writer Check as the only evidence.                | Protocol and results documented with uncertainty.                                                            |
| **M3-T9** | Optional interface           | Only after the core gate: a Gradio or Streamlit wrapper around the infer.py functions.                                                                                | Runs the same pipeline. Not required for approval.                                                           |

### Inputs and outputs

| **Direction** | **Detail**                                                                                           |
|---------------|------------------------------------------------------------------------------------------------------|
| **Receives**  | Same-writer reference sets (Huzaifa), generator interface (Zaid), crops and page functions (Jalal).  |
| **Provides**  | Style Encoder and Writer Check to the trainer, the integrated infer.py, and all human-study results. |

### Files you own

models/style_encoder.py, models/writer_check.py, infer.py, evaluation/style.py, evaluation/human_study.py, studies/ forms, tests/test_pipeline.py.

### Common mistakes to avoid

- Leaving the Style Encoder in training mode at use time.

- Evaluating style only with the Writer Check (it was used in training, so it is not independent).

- Showing raters pages that differ in resolution or paper, which gives the answer away (see Section 10.2).

- Using volunteer photos for anything except testing.

- Spending time on the optional interface before the pipeline is solid.

## 9.4 Module 4: Inspector, Word Cutter and Page Builder

> **Module 4: Inspector, Word Cutter and Page Builder**
>
> Owner: Jalal Gul

> **In plain words**
>
> Build the judge that forces images to look like real handwriting, the tool that turns a phone photo into clean word images, and the page builder that assembles the final page.

| **Item**                  | **Detail**                                                                       |
|---------------------------|----------------------------------------------------------------------------------|
| **Owner**                 | Jalal Gul (02-131242-078)                                                        |
| **Neural network**        | Inspector (discriminator)                                                        |
| **Other components**      | Word Cutter (OpenCV), Page Builder, stability monitoring                         |
| **Planned effort**        | 11 points                                                                        |
| **Reviewed by / reviews** | Reviewed by Huzaifa. Reviews Module 3 (Amaanullah).                              |
| **Phases**                | P1 Inspector sanity, P2 Word Cutter on volunteers, P3 stability, P4 page realism |

### Task list (do in this order)

| **ID**    | **Task**                | **What to do**                                                                                                                                                                                                                                                                                                                                | **Done when**                                                                                                 |
|-----------|-------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------|
| **M4-T1** | Inspector               | Build the Section 4.5 design with spectral normalisation. Write d_loss(real, fake) (hinge) and g_adv_loss(fake).                                                                                                                                                                                                                              | S5 passes. Gradients are finite. Real and fake labels tested.                                                 |
| **M4-T2** | Stability monitoring    | Log Inspector accuracy, mean real and fake logits, and loss ratio. Write the rules for what to try when the Inspector wins (Section 8.7) and agree them with Zaid.                                                                                                                                                                            | Monitoring plots in TensorBoard. One-page rules document.                                                     |
| **M4-T3** | Photo cleaning          | Validate the file, convert to gray, estimate and fix skew, remove noise and uneven lighting, and threshold to an ink mask. Handle ruled paper lines by removing long horizontal strokes.                                                                                                                                                      | Works on at least 10 different phone photos with clean masks.                                                 |
| **M4-T4** | Line and word cutting   | Find text lines (row profile), then words (horizontal dilation scaled to letter height, then connected components). Merge or split bad boxes. Crop from the grayscale image, not the binary mask, to keep stroke look. Convert to the 32 × 128 contract. Filter bad crops and choose 10 distinct crops spread over the lines. Save a preview. | At least 80% of volunteer photos give 10 usable crops (provisional). Clear failure message otherwise (FR-02). |
| **M4-T5** | Page Builder core       | Trim the white padding from each word image first (otherwise gaps are huge). Place words in order, wrap at margins, keep newlines, scale words, and export a PNG.                                                                                                                                                                             | T07 passes: no clipping, correct order and newlines.                                                          |
| **M4-T6** | Page realism (Should)   | Seeded small changes: baseline drift, spacing jitter, word size and rotation. Compare with and without.                                                                                                                                                                                                                                       | Same seed gives the same page. Visual comparison saved.                                                       |
| **M4-T7** | Optional extras (Could) | Only after the core gate: paper colour and background from the photo, slight tilt.                                                                                                                                                                                                                                                            | Does not break T07.                                                                                           |
| **M4-T8** | Segmentation report     | Test on varied photos (poor light, shadows, ruled paper, too few words). Record failures instead of accepting bad crops.                                                                                                                                                                                                                      | Report with failure types and counts.                                                                         |

### Inputs and outputs

| **Direction** | **Detail**                                                                                             |
|---------------|--------------------------------------------------------------------------------------------------------|
| **Receives**  | Image contract and processed real images (Huzaifa), generated images (Zaid), photo files (volunteers). |
| **Provides**  | Inspector loss to the trainer, crops to infer.py, page images to evaluation and the realism test.      |

### Files you own

models/discriminator.py, vision/word_cutter.py, vision/page_builder.py, tests/test_vision.py, reports/segmentation.md.

### Common mistakes to avoid

- Cutting from a binary mask (loses stroke thickness, which is part of style).

- Dilating too far, so two lines merge into one box (common with cursive and tall letters).

- Forgetting to trim padding before placing words on the page.

- Letting the Inspector win by a wide margin without telling Zaid.

- Silently accepting poor crops. A clear failure is better than a bad style vector.

# 10. Evaluation

## 10.1 Metrics and provisional targets

> **How to read the targets**
>
> Targets marked provisional are the author’s estimates, not proven values. They will be confirmed or changed after the validation pilot (end of Phase 3) and **before the test split is opened** (Section 10.5). A missed target is reported, not hidden.

| **ID**    | **Metric**             | **Method**                                                                                                                       | **Provisional target**                                                        | **Owner**           |
|-----------|------------------------|----------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|---------------------|
| **EV-01** | Leakage                | Writer sets are disjoint. No target image is in its own reference set. Automated test T01.                                       | Zero overlap                                                                  | Huzaifa             |
| **EV-02** | Readability            | CER and WER from human transcription of 200 generated, 200 real and 200 font words (Section 10.4).                               | Generated CER ≤ 30%                                                           | Huzaifa             |
| **EV-03** | Seen vs unseen words   | Exact-match and CER reported separately on held-out writers.                                                                     | Report only                                                                   | Huzaifa             |
| **EV-04** | Style match            | Human same-writer choice test (Section 10.3), plus an automatic similarity as a secondary measure.                               | Correct ≥ 60% (chance 50%)                                                    | Amaanullah          |
| **EV-05** | Variation              | Generate each word 10 times with different seeds. Mean pairwise difference and visual check. Same seed must give the same image. | At least 9 of 10 words visibly differ; no loss of readability                 | Zaid                |
| **EV-06** | Realism test           | Blind real-or-computer-made study (Section 10.2).                                                                                | Ours judged human more often than the font baseline; clear if gap ≥ 15 points | Amaanullah          |
| **EV-07** | Pipeline and usability | Valid input gives a correctly ordered page. Invalid input gives an understandable error. Report latency and memory.              | All test cases pass                                                           | Amaanullah          |
| **EV-08** | Word Cutter            | Share of volunteer photos giving 10 usable crops.                                                                                | ≥ 80%                                                                         | Jalal               |
| **EV-09** | Component checks       | Reader CER on real validation words. Writer Check top-1 accuracy on validation words.                                            | ≤ 20% and ≥ 25%                                                               | Huzaifa, Amaanullah |

*FID can be reported as an optional extra \[9\]. It is unreliable on small handwriting sets and must never be the only evidence for style.*

## 10.2 The realism test (EV-06)

> **What it is, in plain words**
>
> A blind test. People look at handwritten pages, one at a time, with no hints, and answer one question: **“Was this written by a human or generated by a computer?”**
>
> Some pages are real handwriting, some are made by StyleScript, some are made by the font baseline. If StyleScript pages are judged “human” more often than font pages, the system is more realistic than what exists today. This is the direct test of the project’s original claim.

| **Design item**                  | **Rule**                                                                                                                                                                                                                    |
|----------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Page types**                   | R real: the volunteer’s own words, cut from their page. G generated by StyleScript from that volunteer’s reference. B font baseline.                                                                                        |
| **Same text, same pipeline**     | R, G and B for one question use the same short text (2 to 3 lines), the same page size, margins, background and the same Page Builder settings.                                                                             |
| **Equal resolution rule**        | R words are also passed through the 32 × 128 preprocessing and the Page Builder, so sharpness is not a giveaway. Otherwise raters would simply spot the blurrier pages.                                                     |
| **References versus stimuli**    | G uses reference crops from a different part of the page than the text shown as R, so the model never saw the stimulus words.                                                                                               |
| **Each rater sees**              | 12 pages: 4 R, 4 G, 4 B, in random order, one at a time. Use at least 12 different texts. Rotate so each text appears as R, G and B across different raters, never twice for the same rater.                                |
| **Instructions to raters**       | “Some pages are handwritten by people and some were generated by a computer. For each page, choose Human or Computer.” Do not say how many of each. No personal data is collected.                                          |
| **Raters**                       | At least 20 (at least 6 recruited per member). Run a pilot with 3 people first to check the instructions.                                                                                                                   |
| **Analysis**                     | Percentage judged “Human” for R, G and B, with 95% confidence intervals (Wilson interval \[Appendix D\]). The R rate shows how well raters do on real pages and so sets the practical ceiling.                              |
| **How much can 20 raters show?** | 20 raters × 4 pages = 80 ratings per page type. One rate is then uncertain by about ±11 points, and the difference between two types by about ±15 points. Gaps smaller than that must be reported as “no clear difference”. |
| **Pass**                         | Minimum: G judged human more often than B. Clear result: gap of at least 15 points. Report the result either way.                                                                                                           |
| **Handling the pages**           | Study pages are shown only to raters and kept inside the team (RU-03).                                                                                                                                                      |

## 10.3 Style match test (EV-04)

Two-choice test with chance level 50%. The rater sees one real sample of a writer, then two generated pages of the same text: one generated from that writer’s reference and one from another writer’s reference. Question: “Which page looks written by the same person as the sample?” Use 4 questions per rater (80 trials with 20 raters). Report the percentage correct with a 95% interval. The Writer Check is shown as a secondary number, labelled as not independent.

## 10.4 Readability by transcription (EV-02)

1.  Pick 200 generated words (random, from held-out writers, valid vocabulary), 200 real words and 200 font-baseline words. Choose by seed, not by looks.

2.  Show each word image alone, in random order, without saying which type it is.

3.  At least 2 different people type what they read for each word.

4.  Compute CER and WER against the intended text. Report real, generated and font separately.

5.  Optional extra (S-10): an independent off-the-shelf recognizer as a second reading. Note that some recognizers were trained on IAM and may have seen your test writers.

## 10.5 Statistics and locking rules

- Always report counts and sample sizes, not only percentages. Give 95% intervals.

- Freeze the evaluation protocol (this section, final targets, stimuli lists, seeds) in a signed note before opening the test split.

- Open the test split once. If a bug is found afterwards, fix it and report that the test was re-run, with the reason.

- Figures show randomly chosen samples. Best-case examples may be added only if labelled as best cases, next to failures.

- Never tune on test writers, volunteers or study pages.

# 11. Testing and traceability

## 11.1 Test matrix

| **ID**  | **Test**         | **Expected result**                                                                                                        | **Owner**         |
|---------|------------------|----------------------------------------------------------------------------------------------------------------------------|-------------------|
| **T01** | Data split       | Writer sets are disjoint. References come from the target’s writer. Target is not among its references.                    | Huzaifa           |
| **T02** | Text input       | cat, hello and a 10-letter word pass. Empty, uppercase, punctuation and 11-letter words are rejected with a clear message. | Zaid              |
| **T03** | Models           | Forward shapes agree with Section 6. Losses are finite. Gradients reach the intended parameters only.                      | Each owner        |
| **T04** | Train resume     | Restart restores optimizer, step, configuration and split hash. Loss curve continues smoothly.                             | Zaid              |
| **T05** | Reference photo  | A good photo gives 10 usable crops. A poor photo prompts a retry. Consent confirmation is required.                        | Jalal, Amaanullah |
| **T06** | Inference        | No weight updates. Correct output range. Ordered words. Same seed gives the same image.                                    | Amaanullah, Zaid  |
| **T07** | Page             | Wrapping without clipping. Newlines kept. Padding trimmed. Same seed gives the same irregularities.                        | Jalal             |
| **T08** | Evaluation       | CER and WER correct on known strings. Test split locked. Metrics exported with configuration.                              | Huzaifa           |
| **T09** | Volunteer photos | Word Cutter and full pipeline run on all 20 volunteer photos. Failures are logged.                                         | Jalal, Amaanullah |
| **T10** | Realism dry run  | Pilot with 3 people: instructions understood, forms work, rotation correct.                                                | Amaanullah        |

## 11.2 Traceability

| **Requirement**         | **Owner**        | **Verified by**  | **Evidence to save**                                     |
|-------------------------|------------------|------------------|----------------------------------------------------------|
| **FR-01, FR-08**        | Amaanullah       | T05, T06         | Run logs showing the notice, consent and error messages. |
| **FR-02**               | Jalal            | T05, T09, EV-08  | Preview images and segmentation report.                  |
| **FR-03**               | Zaid             | T02              | Test output.                                             |
| **FR-04, FR-05, FR-10** | Zaid, Amaanullah | T06              | Seeded sample outputs.                                   |
| **FR-06, FR-07**        | Jalal            | T07              | Page samples with and without irregularities.            |
| **FR-09**               | Huzaifa          | T08              | Metric files with configuration and seeds.               |
| **DATA-01**             | Huzaifa          | Audit report     | Report and writer map.                                   |
| **DATA-02, DATA-03**    | Huzaifa          | T01              | Manifests with hashes.                                   |
| **DATA-04**             | All              | T09              | Volunteer log (IDs only).                                |
| **EV-02, EV-03**        | Huzaifa          | Section 10.4     | Transcription sheets and scores.                         |
| **EV-04, EV-06**        | Amaanullah       | T10, studies     | Form export, analysis script and results table.          |
| **EV-05**               | Zaid             | T06              | Variation grids and scores.                              |
| **RU-01 to RU-07**      | All              | Review checklist | README notice, consent forms, repository privacy.        |

# 12. Project management

## 12.1 Phases and gates

The deadline is considered manageable, so no calendar dates are fixed. The **order of phases and the gates are fixed**. Use about one week per phase as a planning unit and stretch only if a gate is not met.

![Figure 3: Phase roadmap with exit criteria](media/media/dabfd5347ed43345a189e582c1017fda8e14c475.png)

*Figure 3: Phase roadmap with exit criteria*

| **Phase** | **Main work**                 | **Exit criteria**                                                                                                                                                 |
|-----------|-------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **P0**    | Setup and dataset gate        | Repository, environments and shared config ready. DATA-01 complete. Writer mapping solved, or F1 formally agreed. This SRS approved.                              |
| **P1**    | Contracts and smoke tests     | Loader, networks and trainer skeleton run. Smoke tests S1 to S7 pass. 20 real 8 to 10 letter words checked for legibility at 32 × 128. Effort table recalibrated. |
| **P2**    | Component validation          | Reader and Writer Check meet EV-09. Inspector sanity passes. Word Cutter meets EV-08 on collected photos. Volunteer collection finished.                          |
| **P3**    | Joint training and gate G3    | First joint runs completed. Gate G3 decision below.                                                                                                               |
| **P4**    | Full training and integration | infer.py works end to end. Page realism done. Checkpoint chosen and evaluation protocol frozen.                                                                   |
| **P5**    | Evaluation and report         | Locked test run, realism and style studies, transcription done. Report, demo and viva preparation complete.                                                       |

> **Gate G3 (end of Phase 3): continue or switch to the fallback**
>
> Continue with the full GAN plan only if all three hold on the **validation** writers (provisional criteria):
>
> • Readable: the Reader Check reads at least half of the generated words correctly (CER on generated words at most 50%).
>
> • Not collapsed: the variation score shows different outputs for different seeds and the Inspector is not saturated.
>
> • Style is used: swapping the style vector between two writers visibly changes the output (test M3-T4).
>
> If any criterion fails after the troubleshooting steps in Section 8.7, switch to fallback F2 (Section 13). Record the decision with evidence.

## 12.2 Weekly routine and repository rules

- **Weekly integration meeting** (30 to 45 minutes): demo each module, run the contract tests together, review the issue log, update the effort log.

- **Effort log:** each member records hours per task. The weekly meeting compares totals to the plan and rebalances if needed.

- **Branches:** one feature branch per task. Merge into main only after the assigned reviewer approves and contract tests pass.

- **Repository layout:** configs/, data/ (scripts and manifests only), models/, vision/, baseline/, evaluation/, studies/, tests/, reports/, train.py, infer.py, README.md, requirements.txt. Checkpoints, raw data and volunteer photos stay outside Git.

- **Single source of truth:** one config.yaml and this SRS. If code and SRS disagree, fix one of them the same day.

## 12.3 Definition of done

A task is done only when: its tests pass, its “done when” condition in Section 9 is met, the code is merged after review, the README for the module explains how to run it, no paths or settings are hard-coded, and the evidence file listed in Section 11.2 is saved.

## 12.4 Change control

Needs change control: any change to character set, word length, image size, tensor shapes, model family, dataset, evaluation method, targets, priorities in Section 2.5, or a new tool not listed in Section 3.

1.  The proposer writes the change: what, why, which modules and tests are affected.

2.  The affected owners reply within the next weekly meeting.

3.  All four members approve. Record it in the table below.

4.  Update this SRS and the code on the same day. Increase the version number.

| **\#** | **Date** | **Change** | **Reason** | **Owners affected** | **Approved** |
|--------|----------|------------|------------|---------------------|--------------|
| **1**  |          |            |            |                     |              |
| **2**  |          |            |            |                     |              |
| **3**  |          |            |            |                     |              |

# 13. Risks and fallbacks

## 13.1 Risk register

| **ID**  | **Risk**                                    | **Likely** | **Impact** | **Mitigation**                                                                   | **Owner**        |
|---------|---------------------------------------------|------------|------------|----------------------------------------------------------------------------------|------------------|
| **R1**  | No verified writer mapping for the dataset  | **HIGH**   | **HIGH**   | Paths A to C (Section 7.3), then fallback F1.                                    | Huzaifa          |
| **R2**  | GAN unstable, blurry, or outputs identical  | **HIGH**   | **HIGH**   | Smoke tests, spectral normalisation, variation alarm, gate G3, fallback F2.      | Zaid, Jalal      |
| **R3**  | Reader Check too weak or CTC fails to train | **MED**    | **HIGH**   | Convolution first, then one small recurrent layer, lower target, fallback F3.    | Huzaifa          |
| **R4**  | Free GPU sessions end or quotas run out     | **HIGH**   | **MED**    | Checkpoint every epoch, small models, use both Colab and Kaggle.                 | Zaid             |
| **R5**  | Word Cutter fails on phone photos           | **MED**    | **HIGH**   | Photo guidelines, ruled-line removal, tests on 20 photos, fallback F4.           | Jalal            |
| **R6**  | Generator ignores the style vector          | **MED**    | **HIGH**   | Writer loss weight, style swap test M3-T4, gradient checks.                      | Amaanullah, Zaid |
| **R7**  | Modules do not fit together                 | **MED**    | **HIGH**   | Contracts, contract tests, weekly integration, one reviewer each.                | All              |
| **R8**  | Too few volunteers or raters                | **MED**    | **MED**    | Each member recruits; start collection in P0.                                    | Amaanullah       |
| **R9**  | A member is overloaded or falls behind      | **MED**    | **MED**    | Weekly effort log and rebalancing rule.                                          | All              |
| **R10** | 10-letter words illegible at 32 × 128       | **MED**    | **MED**    | Legibility check in P1; reduce max letters or enlarge canvas via change control. | Huzaifa          |
| **R11** | Licence or privacy problem                  | **LOW**    | **MED**    | Licence note, consent forms, private repository, no release.                     | All              |
| **R12** | Test data used for tuning                   | **LOW**    | **HIGH**   | Locked manifest hash, frozen protocol, one-time test run.                        | Huzaifa          |

## 13.2 Fallback plans

| **ID** | **Trigger** | **Plan** |
|---|---|---|
| **F1** | No writer mapping from paths A to C. | Use each form as a pseudo-writer for training the Writer Check and for sampling references (a form has one writer).<br>Because IAM writers can then appear in several splits, IAM-internal results cannot claim unseen writers. The unseen-writer claim rests on the 20 volunteers only.<br>Needs approval of all four members and a note in the report. |
| **F2** | Gate G3 not met. | Step 1: restrict to lowercase words up to 6 letters and a small word list.<br>Step 2: switch to a simpler conditional model: the same networks trained directly to reproduce words, without the Inspector.<br>Compare it with the baseline and partial GAN results and report honestly. Claims shrink to what is shown. |
| **F3** | Reader cannot be trained to a usable level. | Lower the text-loss weight and the Reader target.<br>If still unusable, remove the text loss, rely on conditioning, and measure correctness only by transcription. Do not claim correct text without evidence. |
| **F4** | Word Cutter below target on phone photos. | Provide a manual crop-picking script for demos and evaluation, and report the Word Cutter failure rate separately. |

# 14. Deliverables and approval

## 14.1 Final deliverables

- Dataset audit, writer map, preprocessing scripts and split manifests with hashes.

- Source code for all four modules with tests, requirements.txt and a runnable smoke test.

- Trained checkpoints and documented resume and inference commands.

- Working infer.py that produces a page from a photo and text.

- Evaluation report: baseline, held-out writers, seen and unseen words, readability, variation, style match, realism test, limitations and runtime.

- Module documentation, effort log, issue log and change log.

- Consent forms, volunteer log (IDs only) and data-handling note.

- Final presentation and demo.

## 14.2 Approval record

By signing, each member confirms they have read the SRS, accept their module, and agree to follow the change-control process.

| **Member**              | **Module**                                  | **Signature** | **Date** |
|-------------------------|---------------------------------------------|---------------|----------|
| **Huzaifa Nawaid**      | 1\. Data and Reader                         |               |          |
| **Zaid Ali Khan**       | 2\. Generator and Trainer                   |               |          |
| **Muhammad Amaanullah** | 3\. Style, Pipeline and Human Studies       |               |          |
| **Jalal Gul**           | 4\. Inspector, Word Cutter and Page Builder |               |          |

# Appendix A: Glossary

| **Term**                      | **Plain meaning**                                                                                                                                               |
|-------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **GAN**                       | Generative Adversarial Network. Two networks trained against each other: one draws images, the other tries to tell real from fake.                              |
| **CNN**                       | Convolutional Neural Network. A network that is good at understanding images.                                                                                   |
| **Generator**                 | The network that draws the word image.                                                                                                                          |
| **Inspector / discriminator** | The network that decides whether an image is real handwriting or drawn by the Generator.                                                                        |
| **Style Encoder**             | Turns 10 sample word images into a short list of numbers (128) describing the handwriting style.                                                                |
| **Writer Check**              | A classifier that guesses which training writer wrote a word image. Used to push the Generator to follow the style.                                             |
| **Reader Check**              | A recognizer that reads the word in an image. Used to push the Generator to write the correct word.                                                             |
| **CTC**                       | Connectionist Temporal Classification: a way to train a reader without marking where each letter is.                                                            |
| **CER / WER**                 | Character / Word Error Rate: the share of characters or words that are wrong when compared to the intended text.                                                |
| **Tensor**                    | A block of numbers with a shape, such as \[B,1,32,128\] for B images 32 pixels high and 128 wide. B is the batch size: how many samples are processed together. |
| **Logit**                     | A raw score before it is turned into a probability.                                                                                                             |
| **Frozen network**            | A network whose weights are not changed, but which is still used to compute a loss.                                                                             |
| **Detach**                    | Cut the link back to the Generator so a step does not update it.                                                                                                |
| **Checkpoint**                | A saved snapshot of training that lets you resume later.                                                                                                        |
| **Smoke test**                | A tiny, quick test that shows whether the basic path works at all.                                                                                              |
| **Overfit test**              | Deliberately training on a tiny set to prove the model can learn it. If it cannot, something is broken.                                                         |
| **Mode collapse**             | The Generator produces nearly the same output whatever the input.                                                                                               |
| **Held-out writer**           | A writer whose data is never used for training or tuning.                                                                                                       |
| **Leakage**                   | When test information accidentally reaches training, making results look better than they are.                                                                  |
| **Baseline**                  | The simple method we compare against: a handwriting font with small random shifts.                                                                              |
| **Ablation**                  | An experiment that removes or changes one part to see its effect.                                                                                               |
| **IAM**                       | A public English handwriting dataset: 657 writers, about 115,000 labelled word images.                                                                          |
| **Pseudo-writer**             | Using a form ID as if it were a writer ID. Only for fallback F1.                                                                                                |

# Appendix B: Volunteer instruction sheet and consent text

### Instructions for the volunteer

1.  Use plain white paper and your normal pen. Write naturally, as you would for a note.

2.  Copy the paragraph below once, in your own handwriting.

3.  Then write 3 or 4 extra lines about anything you like.

4.  The photographer places the page flat, in daylight, no flash, whole page in view, and takes one photo.

> **Paragraph to copy**
>
> The quick brown fox jumps over the lazy dog while seven quiet farmers carry fresh bread across the old bridge. My neighbour keeps a small garden where tomatoes, peppers and herbs grow every summer. After lunch we walked to the market, bought some fruit, and watched the boats leave the harbour just before sunset.

### Consent text

I agree that a photo of my handwriting may be used by the StyleScript student team only for testing the project and for showing computer-generated pages to a small group of raters. My photo will be identified only by a number, kept privately, and not published or used to train any model. I can ask for it to be deleted at any time.

Volunteer ID: \_\_\_\_\_\_ Date: \_\_\_\_\_\_ Signature or recorded verbal consent: \_\_\_\_\_\_\_\_\_\_\_\_\_\_

# Appendix C: Study form templates

### Realism test (EV-06)

Introduction shown to raters: “You will see 12 handwritten pages, one at a time. Some were written by people and some were generated by a computer. For each page, choose Human or Computer. There are no right or wrong answers and we do not collect your name.”

Per page: image, then **one required question:** “This page was written by:” with options **Human** and **Computer**.

### Style match test (EV-04)

Per question: Image A (real sample of a writer). Image B and Image C (two generated pages of the same text). Question: “Which page, B or C, looks written by the same person as Image A?” Randomise whether the correct page is B or C.

### Transcription sheet (EV-02)

Per item: one word image and a text box. Instruction: “Type the word you see. If you cannot read it, type your best guess.”

# Appendix D: References

\[P\] StyleScript team, “StyleScript: Writing Any Text in a Person’s Own Handwriting Using GANs”, Lab Project Proposal, Bahria University Karachi, 2026.

\[1\] I. Goodfellow et al., “Generative Adversarial Nets,” in Advances in Neural Information Processing Systems (NeurIPS), vol. 27, 2014.

\[2\] L. Kang, P. Riba, Y. Wang, M. Rusiñol, A. Fornés and M. Villegas, “GANwriting: Content-Conditioned Generation of Styled Handwritten Word Images,” in Proc. ECCV, 2020.

\[3\] S. Fogel, H. Averbuch-Elor, S. Cohen, S. Mazor and R. Litman, “ScrabbleGAN: Semi-Supervised Varying Length Handwritten Text Generation,” in Proc. CVPR, 2020.

\[4\] J. Gan and W. Wang, “HiGAN: Handwriting Imitation Conditioned on Arbitrary-Length Texts and Disentangled Styles,” in Proc. AAAI, 2021.

\[5\] A. K. Bhunia et al., “Handwriting Transformers,” in Proc. ICCV, 2021.

\[6\] U.-V. Marti and H. Bunke, “The IAM-database: an English sentence database for offline handwriting recognition,” Int. J. Document Analysis and Recognition, vol. 5, pp. 39–46, 2002.

\[7\] A. Graves, S. Fernández, F. Gomez and J. Schmidhuber, “Connectionist temporal classification: labelling unsegmented sequence data with recurrent neural networks,” in Proc. ICML, 2006.

\[8\] B. Shi, X. Bai and C. Yao, “An End-to-End Trainable Neural Network for Image-Based Sequence Recognition and Its Application to Scene Text Recognition,” IEEE TPAMI, 2017.

\[9\] M. Heusel et al., “GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium,” in NeurIPS, vol. 30, 2017.

\[10\] T. Miyato, T. Kataoka, M. Koyama and Y. Yoshida, “Spectral Normalization for Generative Adversarial Networks,” in Proc. ICLR, 2018.

\[11\] E. B. Wilson, “Probable inference, the law of succession, and statistical inference,” J. American Statistical Association, vol. 22, 1927.

\[12\] A. Paszke et al., “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” in NeurIPS, vol. 32, 2019.

\[13\] G. Bradski, “The OpenCV Library,” Dr. Dobb’s Journal of Software Tools, 2000.

\[14\] Kaggle, “iam_handwriting_word_database” (user nibinv23), https://www.kaggle.com/datasets/nibinv23/iam-handwriting-word-database (third-party IAM mirror; contents and permissions to be verified).

\[15\] IAM Handwriting Database, FKI, https://fki.tic.heia-fr.ch/databases/iam-handwriting-database (official source).

\[16\] S. He and L. Schomaker, “FragNet: Writer Identification using Deep Fragment Networks,” IEEE Trans. Information Forensics and Security, 2020; word lists at https://www.ai.rug.nl/~sheng/writeridataset.html (third-party; verify before use).
