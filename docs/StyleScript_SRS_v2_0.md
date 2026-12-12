
**BAHRIA UNIVERSITY KARACHI CAMPUS**

**Department of Software Engineering**

Artificial Intelligence Lab (CSL 411) \| BSE – 5B \| Fall 2026

> **SOFTWARE REQUIREMENTS SPECIFICATION**
>
> **StyleScript**
>
> Writing text in a person’s own handwriting style using GANs

**Version 2.1 | 10 December 2026 | Review draft**

| **Team member**         | **Enrollment** | **Owns**                                          |
|-------------------------|----------------|---------------------------------------------------|
| **Huzaifa Nawaid**      | 02-131242-090  | Module 1: Data and Reader                         |
| **Zaid Ali Khan**       | 02-131242-123  | Module 2: Generator and Trainer                   |
| **Muhammad Amaanullah** | 02-131242-108  | Module 3: Style, Pipeline and Human Studies       |
| **Jalal Gul**           | 02-131242-078  | Module 4: Inspector, Word Cutter and Page Builder |

> **Rule of this document**
>
> This SRS defines requirements and shared interfaces. The [Module 1 roadmap](Module1_Huzaifa_Roadmap_EN.md) gives Huzaifa’s execution sequence. Section 12.4 governs changes. Section 14.2 records team sign-off.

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

- **Ownership:** the architecture and module tables identify the owner of each interface and the assigned reviewer.

- **Provisional values:** anything marked “starting value” or “provisional” is an engineering estimate, not a proven setting. It will be confirmed or changed at the gate named next to it.

## 1.4 Decisions record

These are the agreed decisions this SRS is built on. A change to any of them needs change control (Section 12.4).

| **\#** | **Decision**                                                                                                                                           | **Source**          |
|--------|--------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------|
| **D1** | Core vocabulary is lowercase English letters a–z, 1 to 10 letters per word. Spaces and newlines only separate words.                                   | Team discussion     |
| **D2** | Words are generated as fixed-size grayscale images (32 × 128). Pages are assembled from words.                                                         | Team discussion     |
| **D3** | CNN-based models plus text embeddings. Section 4.5 defines the limited Reader recurrence exception. | Proposal and Sections 3 and 4.5 |
| **D4** | Generated images carry no visible label or watermark. This is a team decision (6 December 2026). Responsible-use safeguards are listed in Section 5.3. | Team decision       |
| **D5** | The blind realism test (real or computer-made?) is the primary realism measure. It is restored from the proposal.                                      | Team decision       |
| **D6** | The baseline is a handwriting font with small random shifts (not letter pasting).                                                                      | Proposal revision   |
| **D7** | The dataset is the Kaggle IAM word mirror. The writer mapping is not yet verified (Section 7).                                                         | Dataset check       |
| **D8** | Phase-based schedule with evidence gates. | Team decision |
| **D9** | Google Colab is the runtime for IAM data and model training. Kaggle supplies the archive. | Runtime decision reported by Huzaifa |
| **D10** | The source repository is public. Research artifacts and participant material remain restricted. | Repository status confirmed by Huzaifa. See RU-03. |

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

## 1.6 Version 2.1 revision

This revision aligns the Colab workflow, public source repository, module handoffs, evaluation and test-lock rules. It retains the tensor sizes, label IDs, datasets and provisional thresholds. The implementation and scoring conventions specified in this review draft are subject to team sign-off in Section 14.2.

# 2. Overall description

## 2.1 Problem and objective

AI handwriting tools usually look fake for simple reasons: every copy of a letter has the same shape, the lines are perfectly straight, and the style is not the user’s own. Handwriting fonts and “text to handwriting” tools are built this way.

**Objective:** build and honestly evaluate a system that takes a photo of a person’s handwriting and a typed text, and produces a page in a similar style, where repeated words and letters vary naturally and the written text stays correct. Because the model must work on writers it has never seen, evaluation uses writers held out from training.

**Expected limits:** the original IAM collection reports 657 writers in total. The retained training subset depends on the archive audit and split. Small images and free GPU time limit how much style detail the model can capture. Report measured results and failures.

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
| **Compute**                | Use the free Google Colab GPU runtime for real-data work and model training. Sessions can end without warning, so save checkpoints to Google Drive and support resume. Check GPU availability and limits before planning long runs. |
| **Budget**                 | Zero. No paid services, cloud APIs or paid datasets.                                                                                                                                                                           |
| **Team**                   | Four members, equal effort (Section 9.0). Everyone reviews one other module.                                                                                                                                                   |
| **Language and framework** | Python 3.10 or newer and PyTorch. One framework only.                                                                                                                                                                          |
| **Image size**             | Words are 32 × 128 grayscale. A change needs change control because it touches every module.                                                                                                                                   |
| **Privacy** | Process end-user and consented volunteer photo files locally. Colab runs IAM data and training work. Sections 5.3 and 7.6 govern study material. |

## 2.4 Assumptions and dependencies

- The Kaggle listing reports about 115k images. The archive contents, actual counts, label format and writer mapping remain to be verified in Colab. Record the licence field and original IAM terms in DATA-01.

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
| **S-14** | Generating uppercase, digits, punctuation, words longer than 10 letters, Urdu or other scripts. DATA-02 allows mixed text in reference crops. | **WON’T** | — |
| **S-15** | Signatures, exact identity replication, mobile app, deployed service and public release of trained artifacts or study material. RU-03 covers the public source repository. | **WON’T** | — |
| **S-16** | Transformers, diffusion models, language models, full-page neural generation.                                                | **WON’T**    | —             |

# 3. Technology rules: what to use and what not to use

> **Why this section exists**
>
> Most scope creep starts with “what if we just use this library or this pretrained model”. This table settles those questions once. If a tool is not listed, ask before using it (Section 12.4).

## 3.1 Allowed tools

| **Tool**                           | **Decision** | **Purpose and rule**                                                                                  | **Owner**           |
|------------------------------------|--------------|-------------------------------------------------------------------------------------------------------|---------------------|
| **Python 3.10+**                   | **USE**      | All code. Core logic lives in .py modules so it can be tested. Notebooks only run or visualise.       | All                 |
| **PyTorch**                        | **USE**      | All networks and training. Pin the version in requirements.txt to match the Colab runtime.            | All                 |
| **torchvision** | **USE** | Small utilities and transforms. S-13 is the only pretrained-weights exception inside the project models. | Huzaifa, Amaanullah |
| **OpenCV (cv2)**                   | **USE**      | Photo cleaning, thresholding, line and word cutting, page drawing.                                    | Jalal, Huzaifa      |
| **NumPy, pandas**                  | **USE**      | Arrays, manifests and metric tables.                                                                  | All                 |
| **Pillow**                         | **USE**      | Reading images and rendering the baseline font.                                                       | Huzaifa             |
| **matplotlib**                     | **USE**      | Sample grids and result charts.                                                                       | All                 |
| **TensorBoard**                    | **USE**      | Loss curves and sample images during training.                                                        | Zaid                |
| **PyYAML**                         | **USE**      | One shared config.yaml.                                                                               | All                 |
| **pytest**                         | **USE**      | Contract tests and unit tests (Section 11).                                                           | All                 |
| **Git and GitHub** | **USE** | Public source and documentation repository subject to RU-03. | All |
| **Google Colab** | **USE** | IAM data runs and GPU training. Persist checkpoints to restricted Google Drive. | Huzaifa, Zaid |
| **Kaggle client** | **USE** | Retrieve the specified IAM mirror in Colab using credentials from Colab Secrets. | Huzaifa |
| **jiwer** | **TEST ONLY** | Cross-check the team’s edit-distance CER/WER under T08 with the same tokenization. | Huzaifa |
| **Google Forms** | **USE** | Collect anonymous answers keyed by stimulus ID. Follow RU-03 for participant material. | Amaanullah |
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
| **Paid services, inference APIs, uploading reference photos** | **DO NOT USE** | Process inference locally. The Kaggle transfer is for IAM. Approved forms may collect anonymous answers. |
| **Putting restricted artifacts or credentials in Git** | **DO NOT USE** | RU-03 and RU-07 govern data, checkpoints, manifests, participant material and secrets. |
| **Notebook-only code for core components**                      | **DO NOT USE** | Core logic must be in .py modules with tests.                                                                                                                                           |

# 4. System architecture

## 4.1 Components and ownership

Amaanullah’s CLI checks consent, then Jalal’s Word Cutter produces ten crops. Amaanullah’s Style Encoder maps the crops to one style vector. Zaid’s Text Encoder and Generator produce each word image. Jalal’s Page Builder assembles the page. Section 4.4 covers the judges used during training.

## 4.2 Use-time data flow

| **Step** | **Component**        | **Input**                                    | **Output**                            | **Owner**  |
|----------|----------------------|----------------------------------------------|---------------------------------------|------------|
| **1**    | Input check          | Photo path, typed text, consent confirmation | Accepted request or clear error       | Amaanullah |
| **2**    | Word Cutter          | Photo (PNG/JPEG)                             | 10 crops \[10,1,32,128\] plus preview | Jalal      |
| **3**    | Text validation      | Typed text                                   | List of words, ids \[10\] each        | Zaid       |
| **4**    | Style Encoder        | 10 crops                                     | Style vector \[1,128\], computed once | Amaanullah |
| **5**    | Generator (per word) | ids, mask, style, fresh noise | Batched model image \[1,1,32,128\]. The per-word helper returns \[1,32,128\]. | Zaid |
| **6**    | Page Builder         | Ordered word images, line breaks, seed       | Page PNG (no label)                   | Jalal      |
| **7**    | Save                 | Page, seed, checkpoint ID                    | PNG and a small run record            | Amaanullah |

Inference leaves weights fixed. Hold the reference crops and derived style vector only for the active run. The default run record stores reproducibility metadata, with photo content and paths excluded.

## 4.3 Training architecture

Huzaifa’s loader supplies real targets, references, text and training writer indices. The Style Encoder and Generator produce a synthetic target. The Inspector compares real and generated images. The frozen Writer Check and Reader Check score generated images during the Generator update. Section 8.2 defines the update steps and their gradient boundaries.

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
| **FR-03** | Accept lowercase words separated by spaces or newlines. Collapse repeated spaces and preserve explicit line breaks. Reject empty input, unsupported characters or words over ten letters. Identify the offending word where applicable. | **MUST** | Zaid | T02 |
| **FR-04** | Encode the 10 crops once and generate each word without updating any weights.                                                                                             | **MUST**     | Amaanullah, Zaid          | T06      |
| **FR-05** | Use fresh noise for every generated word. Allow a recorded seed for reproducible runs.                                                                                    | **MUST**     | Zaid                      | T06      |
| **FR-06** | Place words in input order after trimming padding, wrap lines at the margins, keep explicit newlines, export a PNG.                                                       | **MUST**     | Jalal                     | T07      |
| **FR-07** | Page realism: apply small seeded irregularities to baseline, spacing and word size.                                                                                       | **SHOULD**   | Jalal                     | T07      |
| **FR-08** | Return clear errors for a missing checkpoint, wrong tensor shape, failed segmentation and failed inference.                                                               | **MUST**     | Amaanullah                | T05, T06 |
| **FR-09** | Evaluate against fixed split versions and the signed final protocol. Export metrics, configuration, split and lock identifiers, checkpoint ID, seeds and samples as applicable. | **MUST** | Huzaifa and metric owners | T08 |
| **FR-10** | Provide infer.py with arguments for reference photo, text (or text file), output path, seed and checkpoint folder.                                                        | **MUST**     | Amaanullah                | T06      |
| **FR-11** | Copy paper colour and background from the photo; add a slight page tilt.                                                                                                  | **COULD**    | Jalal                     | T07      |
| **FR-12** | Provide a simple Gradio or Streamlit interface that calls the same functions as infer.py.                                                                                 | **COULD**    | Amaanullah                | Manual   |

## 5.2 Non-functional requirements (NFR)

| **ID**     | **Requirement**                                                                                                 |
|------------|-----------------------------------------------------------------------------------------------------------------|
| **NFR-01** | Inference must run on CPU. Report latency per word and per page on CPU and GPU.                                 |
| **NFR-02** | Every run records seed, split version, configuration and checkpoint ID.                                         |
| **NFR-03** | Invalid input is never silently truncated or changed. The user sees what was rejected and why.                  |
| **NFR-04** | Process reference photo files locally. Default inference keeps the input, crops and preview only for the active run. Section 5.3 governs the separately collected volunteer set. |
| **NFR-05** | Code is modular, documented and consistently formatted, with pinned dependencies and a runnable smoke test.     |
| **NFR-06** | Training can resume after interruption with optimizer state, step count, random state and split version intact. |
| **NFR-07** | Models fit and train on a free T4 GPU at the chosen batch size without running out of memory.                   |

## 5.3 Responsible use and data protection (RU)

Team decision D4 keeps visible provenance labels and watermarks off generated images. The intended-use notice appears in the interface and README.

| **ID**    | **Requirement**                                                                                                                                                                                                                                            |
|-----------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **RU-01** | Reference photos are used only with the writer’s consent: their own handwriting, or written or recorded permission. The intended-use notice is shown by infer.py, the optional interface and the README before processing. It is not written on any image. |
| **RU-02** | Signature generation is not supported. Inputs that are signatures are out of scope.                                                                                                                                                                        |
| **RU-03** | The source repository is public and contains source, documentation and synthetic fixtures. Keep IAM exports and manifests, checkpoints, credentials, volunteer photos, consent records, study pages and response data in restricted storage. Share study stimuli only with participating raters under the agreed consent. |
| **RU-04** | Volunteers give consent, are labelled V01 to V20, can ask for deletion, and are used for testing and studies only, never for training.                                                                                                                     |
| **RU-05** | Raters in the realism test are told that some pages are computer-generated. No personal data is collected from them.                                                                                                                                       |
| **RU-06** | The report states limitations honestly and does not claim exact identity replication.                                                                                                                                                                      |
| **RU-07** | IAM is for non-commercial research. Cite the IAM paper and name the Kaggle mirror. Do not commit the raw dataset.                                                                                                                                          |

*Note: an invisible provenance note inside the PNG file metadata is technically possible. It is **off by default** and would need approval through change control.*

# 6. Interface contracts

> **Why contracts matter**
>
> Module boundaries use the shapes, ranges and meanings below. Changes to shared interfaces follow Section 12.4.

## 6.1 Tensors and data

B = batch size. K = 10 reference crops. PyTorch channel-first order.

| **Object**           | **Type and shape**                         | **Meaning and rules**                                                                                                                                           |
|----------------------|--------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Word image** | float32 \[B,1,32,128\] | Grayscale, white +1, dark ink −1. Use the geometry in Section 7.5. Training augmentation maintains the same canvas. |
| **Reference images** | float32 \[B,10,1,32,128\]                  | 10 distinct crops from the same writer. Any word text, including capitals and punctuation (see DATA-02). Same normalisation.                                    |
| **Text ids** | int64 \[B,10\] | 0 = PAD, 1 to 26 = a to z. Lengths are int64 \[B\] (1 to 10). Boolean mask \[B,10\] is True for a real letter. |
| **Text embeddings**  | float32 \[B,10,32\]                        | Ordered, not averaged. PAD positions zeroed.                                                                                                                    |
| **Style vector**     | float32 \[B,128\]                          | One vector per reference set.                                                                                                                                   |
| **Noise** | float32 \[B,10,8\] | Draw from a normal distribution and record the seed. Section 12.4 governs changes to the noise width. |
| **Generator output** | float32 \[B,1,32,128\]                     | Same range and orientation as real images (Tanh).                                                                                                               |
| **Writer labels** | int64 \[B\] when present | Contiguous training-writer indices from the stored mapping. The writer-classifier holdout in Section 7.4 uses this label space. IAM validation and test are outside it. |
| **Reader output**    | log-probs \[32,B,27\], input lengths \[B\] | Class 0 = CTC blank, classes 1 to 26 = a to z. PAD is never passed to CTC as a target.                                                                          |
| **Inspector output** | float32 \[B,1\]                            | One real/fake logit per image.                                                                                                                                  |
| **Page canvas**      | uint8 1754 × 1240                          | A4 at 150 dpi. Starting margins 100 px, line height 96 px, word images scaled about 2× (config values).                                                         |

## 6.2 Conventions everyone follows

- At network boundaries, use float32 images in \[-1,1\]. Image decoding, classical vision and rendering may use the pixel types they require. Convert explicitly between pixel data and model tensors.

- Keep resizing and normalization explicit. Use the documented word preprocessing where applicable. Declare train-only augmentation at the caller and preserve the Section 6.1 canvas.

- Frozen networks (Reader Check, Writer Check) are set to eval() and have requires_grad turned off, but gradients must still flow **through** them to the generated image.

- Every function that uses randomness takes a seed or a generator object.

- All shapes are asserted at module boundaries in code, so mismatches fail early with a clear message.

## 6.3 Function interfaces

| **Component**       | **Call**                                                                       | **Owner**  |
|---------------------|--------------------------------------------------------------------------------|------------|
| **Dataset item** | dataset\[i\] returns refs, target, ids, length, mask, writer_idx, sample_ids in that order. See below. | Huzaifa |
| **Text encoder**    | TextEncoder(ids, mask) returns \[B,10,32\]                                     | Zaid       |
| **Style Encoder**   | StyleEncoder(refs) returns \[B,128\]                                           | Amaanullah |
| **Generator**       | Generator(ids, mask, style, noise) returns \[B,1,32,128\]                      | Zaid       |
| **Word generation** | generate_word(text, style, seed) returns \[1,32,128\]                          | Zaid       |
| **Reader Check**    | Reader(image) returns log-probs and lengths; reader_loss(images, ids, lengths) | Huzaifa    |
| **Writer Check**    | WriterCheck(image) returns logits; writer_loss(images, writer_idx)             | Amaanullah |
| **Inspector**       | Discriminator(image) returns logit; d_loss(real, fake); g_adv_loss(fake)       | Jalal      |
| **Word Cutter**     | WordCutter.cut(path) returns crops \[10,1,32,128\], preview image, report      | Jalal      |
| **Page Builder**    | PageBuilder.build(word_images, breaks, seed) returns page array                | Jalal      |
| **Full pipeline** | `python infer.py --reference P --text T --out O --seed S --ckpt C`. Use `--text-file F` instead of `--text T` for text from a file. | Amaanullah |

Dataset items use refs `[10,1,32,128]`, target `[1,32,128]`, ids and mask `[10]`, and scalar length. Store `sample_ids` as `(target_word_id, reference_word_ids)`, with the ten reference IDs in tensor order. `writer_idx` is absent (`None`, with the tuple slot retained) for IAM validation and test. Evaluation collation preserves that absence. Call `writer_loss` only with valid training-writer indices.

## 6.4 Manifest and configuration

**Manifest columns** (in order): `word_id, image_path, form_id, writer_id, text, text_len, is_target_eligible, split`. Use UTF-8 CSV with a header, LF line endings, minimal CSV quoting and rows sorted by `word_id`. Store `image_path` relative to the IAM root with forward slashes. Preserve the transcription exactly in `text`. Store its character count in `text_len` and use `true` or `false` in `is_target_eligible`. Leave `split` empty before assignment. The final master contains assigned rows, including reference-only rows. Put exclusions and reasons in the rejection report. Split manifests use the same columns with only `train`, `val` or `test` rows respectively.

**Lock and version.** Store a SHA-256 digest of the exact bytes of each split CSV. In the shared config, `split_hash` is the SHA-256 of the UTF-8 lines `train:<digest>\nval:<digest>\ntest:<digest>\n` in that order, using lowercase hex digests and actual LF separators. Record the test CSV digest separately as its access lock (Section 10.5).

**Shared configuration keys** (one root `config.yaml`): `seed`, `canvas_h` (32), `canvas_w` (128), `max_len` (10), `num_refs` (10), `style_dim` (128), `emb_dim` (32), `noise_dim` (8), `batch_size`, `lr_g`, `lr_d`, `betas`, `lambda_adv`, `lambda_style`, `lambda_text`, `ckpt_dir`, `split_hash`. Owners fill their keys when integrating their modules. Module settings belong in the same file.

**IAM root.** A script that reads IAM accepts `--root` with `IAM_ROOT` as fallback and fails clearly when neither is set. `/content/iam` is the Colab bootstrap default. Python functions receive resolved paths.

# 7. Data specification

> **In one paragraph**
>
> We train on IAM word images (English handwriting, 657 writers, about 115,000 words). The team found a copy on Kaggle because the official site would not load. The images look complete, but **the file that says which writer wrote which word is missing from the file list.** Without it we cannot split by writer or train the Writer Check honestly. Section 7.3 shows how to fix this, and Section 13 gives the fallback.

## 7.1 What we know about the Kaggle dataset

Source: [Kaggle IAM word mirror](https://www.kaggle.com/datasets/nibinv23/iam-handwriting-word-database), dataset ID `nibinv23/iam-handwriting-word-database`. The listing details below come from the team’s recorded observations. Verify the archive in Colab.

| **Item**             | **What the page shows**                                                                                                                                                                                                 | **Status**            |
|----------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------|
| **Version and size** | Version 2, 1.16 GB.                                                                                                                                                                                                     | Recorded              |
| **Files**            | A folder iam_words and a text file words_new.txt. Summary: about 115k files, of which about 115k are PNG and 2 are TXT.                                                                                                 | Recorded              |
| **Folder preview**   | Kaggle’s preview says the iam_words directory is empty, although the summary shows 115k PNGs. Most likely a preview limit with a huge folder.                                                                           | Confirm in Colab      |
| **Description**      | Copy of the official IAM text: 657 writers, 1,539 pages, 5,685 sentences, 13,353 lines, 115,320 words, scanned at 300 dpi, 256 gray levels. It also mentions XML label files, which are not in this mirror’s file list. | Recorded              |
| **License field**    | “Unknown” on Kaggle. The original IAM database is for non-commercial research use only.                                                                                                                                 | Document in report    |

## 7.2 Data acceptance gate (DATA-01)

Owner: Huzaifa, with one reviewer (Zaid). Run this audit in Google Colab against the locally extracted IAM mirror before writing training code.

| **Check**                                                                      | **Result so far**                                       | **Status**  |
|--------------------------------------------------------------------------------|---------------------------------------------------------|-------------|
| Word-image count is about 115,320                                              | Kaggle summary says 115k PNG. Exact count not measured. | **PENDING** |
| File names follow the IAM pattern (form-line-word, for example a01-000u-00-00) | Not yet inspected.                                      | **PENDING** |
| Label file gives the typed word for each image                                 | words_new.txt exists. Its columns are unknown.          | **PENDING** |
| The second TXT file is identified                                              | Unknown.                                                | **PENDING** |
| Writer mapping (which writer wrote which form or word) | The listing did not confirm a usable mapping. Audit the actual TXT files and record the result. | **OPEN** |
| Spot check: 20 random image and label pairs match                              | Not done.                                               | **PENDING** |
| License conditions written down                                                | Kaggle: Unknown. IAM: non-commercial research.          | **PENDING** |

## 7.3 How to resolve the writer mapping

A writer can contribute multiple forms. Use verified writer IDs for standard splits. Use the following sources in order. Record coverage, provenance, ambiguous joins and exclusions.

| **Path** | **What to do**                                                                                                                                                                                      | **Watch out for**                                                                                                                                                                                  |
|----------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **A**    | Get the official IAM ascii/forms.txt (maps each form to its writer). Register on the official IAM site and retry the download.                                                                      | The site was not loading for the team. Try again at another time or network. It needs free registration.                                                                                           |
| **B**    | Use published writer-labelled word lists, for example the IAM word lists from the FragNet writer-identification work. Their file names begin with the writer ID (format 000-a01-107u-00-01-We.png). | Third-party files. Check how many of our images they cover. Use them only for the word-to-writer mapping, not their train/test split, because writer-identification splits reuse the same writers. |
| **C**    | Look for another IAM copy that includes the ascii folder.                                                                                                                                           | Verify counts and a few images before trusting it. Do not mix two copies.                                                                                                                          |
| **F1** | If A to C fail to resolve writer identity, propose form-based grouping under Section 13.2. | All four members approve before implementation. IAM metrics then carry the F1 claim limits. |

## 7.4 Filtering, references and splits (DATA-02)

- **Target words.** Accept an exact full match of 1–10 ASCII lowercase letters a–z. Keep the original transcription. Keep readable ineligible words as reference-only rows. Reject unreadable images and unresolved mappings with recorded reasons.
- **References.** Draw ten distinct images from the target’s writer and split, excluding the target image. Any transcription may be used as a reference. Require at least `min_eligible_targets` eligible targets (starting value 20) and ten usable reference candidates after excluding the current target. Log each excluded writer.
- **Splits.** Sort eligible writer IDs, then shuffle with a generator seeded from config. Allocate writers by the 80/10/10 ratios, using the largest fractional remainders after rounding down and breaking ties in train, validation, test order. Fail clearly if any split would be empty. Keep each writer in one split. Generate the stable manifests and digest record in Section 6.4. F1 substitutes approved form groups and records that true writer disjointness remains unverified.
- **Index and classifier holdout.** Assign contiguous indices starting at zero by sorted training-writer ID. To measure closed-set Writer Check EV-09, reserve a deterministic labelled holdout from within the IAM training partition before fitting the Writer Check. Prefer holding out whole forms where both fit and holdout remain possible. For single-form writers, hold out distinct image IDs. Keep each measured class represented in the fit subset. Save the holdout list and seed, and report class and sample coverage. The same holdout rule uses pseudo-writer classes under F1. Keep the ordinary IAM validation and test partitions writer-disjoint from training in standard mode.
- **Sampling.** Sample without target replacement within a writer and cap each writer per training epoch using a documented config value. Use seeded sampling per run and epoch. Preserve deterministic evaluation selection. Record letter and word-length frequencies.
- **T01.** Check disjoint writer sets, split integrity and reference distinctness, same-writer membership and target exclusion. Under approved F1, check form disjointness and same-form references. Report the writer-disjoint check as unverified under F1.



## 7.5 Preprocessing and augmentation (DATA-03)

1. Read grayscale pixels and leave raw files intact. Use an ink mask to find the bounding box. Use the grayscale crop for the model. Start with Otsu thresholding on dark ink and a small configurable margin. Report and exclude blank or unreadable inputs.
2. Fit the crop to height 32 and maximum width 128 with uniform scaling. Round each resized dimension to the nearest pixel, bounded by the canvas dimensions and at least one pixel. Place it flush left and vertically centered on the white canvas, with any odd vertical padding pixel below.
3. Use float32 in \[-1,1\], with white at +1. Record the source width and resized content width as preprocessing metadata. Use resized content width to trim right padding when it is available. Generated images have no source width and use Page Builder ink-based trimming. Metadata leaves the Section 6 dataset tuple and manifest unchanged.
4. For training only, apply seeded mild rotation (about ±3°), shear, horizontal stretch (about ±10%), brightness and contrast to retain handwriting detail. Refit the result to the canvas with white fill. Keep flips and heavy blur disabled. Use deterministic preprocessing for validation, test and the comparison baseline.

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
| **How the photos are used** | Run the Word Cutter and inference on local files for the phone-photo test and studies. Keep raw photos local and controlled. Use consented, coded study stimuli for readability, realism and style tests. Keep the volunteer set for assessment only. |
| **Reference versus test text** | Reference crops come from a different part of the page than the lines used as real stimuli in the realism test.                                                                         |

## 7.7 Data deliverables

Dataset audit report, writer map, master and split manifests with hashes, preprocessing script, sample preview, data loader with tests, rejection report, license note, automated leakage test, and the volunteer collection log. Raw data never goes into Git.

# 8. Training specification

## 8.1 Order of work

1. **P0:** finish DATA-01 and verify writer mapping or record approved F1.
2. **P1:** deliver manifests and loader. Run independent network forwards with synthetic data. Run S1–S5 individually, then S6–S7 with the tested small subset and frozen smoke checkpoints.
3. **P2:** train and validate the Reader and Writer Check independently under EV-09. Freeze their selected checkpoints. Complete phone-photo assessment locally.
4. **P3:** use the frozen validated Reader and Writer Check for small-vocabulary joint training. Evaluate on IAM validation groups and record G3. In standard mode the groups are writers. Under F1 they are forms.
5. **P4:** complete training and integration, select the checkpoint on validation evidence and sign the final protocol.
6. **P5:** run the authorized locked evaluation, studies and report.

## 8.2 Update rules

**Inspector step:**

- Generate fake images with their generator gradients detached. Keep Generator, Text Encoder and Style Encoder state unchanged during this Inspector-only update.

- Loss: hinge, mean(relu(1 - D(real))) + mean(relu(1 + D(fake))). Update the Inspector only.

**Generator step:**

- Generate fake images again. **Do not detach** them here.

- Loss: L_G = a × L_adv + b × L_style + c × L_text, where L_adv = -mean(D(fake)), L_style is cross-entropy of the Writer Check against the reference writer’s label, and L_text is the CTC loss of the Reader Check against the typed word.

- Set the Writer Check, Reader Check and Inspector to evaluation mode with their parameters frozen during the Generator update. Keep the graph through their outputs to the generated image. Update the Generator, Text Encoder and Style Encoder only. Restore Inspector training mode and parameters for its next update.

## 8.3 Starting settings

These are common GAN defaults used as a starting point. They are not tuned for this project.

| **Setting**              | **Starting value**                                                                                                                           |
|--------------------------|----------------------------------------------------------------------------------------------------------------------------------------------|
| **Optimizer** | Adam, learning rate 2e-4 for Generator, Text Encoder and Style Encoder and for Inspector, betas (0.5, 0.999). |
| **Batch size**           | 32\. Reduce if out of memory.                                                                                                                |
| **Loss weights a, b, c** | 1.0, 1.0, 1.0. Change one at a time, at most 3 values each, judged on validation only.                                                       |
| **Mixed precision**      | Off at first (CTC and GAN training are easier to debug in full precision).                                                                   |
| **Run length**           | Run in blocks short enough that a session loss wastes little, with a checkpoint after every epoch. Set a GPU-hour budget per run in Phase 3. |
| **Seeds**                | Fixed seed for data splits and a different recorded seed per run.                                                                            |

## 8.4 Checkpoints and compute

- Save every epoch to restricted Google Drive. Keep the latest three checkpoints and the best by validation. Include model and optimizer state, counters, random states, sampler progress when needed, configuration, split hash and the identities of external frozen checkpoints.
- Store the IAM archive in restricted Drive. Extract it to `/content/iam` on the Colab VM. The bootstrap checks the GPU, mounts Drive, obtains Kaggle credentials from Colab Secrets and exposes `IAM_ROOT`. Credentials stay out of cells, logs and versioned files. Use the archive inventory before assuming mirror paths.
- Run an intentional restart for T04/S7. Check that the next step and optimizer state are restored, the split/config match, and training continues. Apply the same resume requirements to the Reader.
- The team has one root `train.py` and one root `config.yaml`. Zaid owns the shared trainer. Keep Reader training and resume functions in `models/reader.py`. Any team CLI entry point belongs in the shared trainer and is coordinated with its owner.

## 8.5 Smoke tests (Phase 1)

| **ID** | **Test**                                                                  | **Passes when**                                                                                           | **Owner**  |
|--------|---------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------|------------|
| **S1** | Load 32 samples and save a preview grid.                                  | Shapes and range match Section 6. Images look like words.                                                 | Huzaifa    |
| **S2** | Reader overfits 200 eligible real training words. | Train-subset CER is near zero. | Huzaifa |
| **S3** | Generator memorises 200 words using a plain reconstruction loss (no GAN). | Outputs are recognisably the right words.                                                                 | Zaid       |
| **S4** | Writer Check overfits a few training classes. | Fit-subset accuracy near 100%. | Amaanullah |
| **S5** | Inspector separates real images from noise images.                        | Accuracy near 100% within a few steps.                                                                    | Jalal      |
| **S6** | Joint update on a small train batch using frozen smoke judges. | Losses finite. Gradients reach Generator, Text Encoder and Style Encoder on their step. Frozen judges get no parameter gradients. | Zaid |
| **S7** | Stop and resume a short run. | T04 state is restored and training continues. | Zaid |

If S3 fails, do not start GAN training. Fix the data path, shapes and gradients first.

## 8.6 Experiment policy

- Use the IAM validation partition for Reader and generator model selection and for G3 readability, variation and reference swaps. The Writer Check selects on the separate holdout inside the training partition. Writer-classification loss and accuracy are undefined on the ordinary IAM validation partition. Label validation as form-grouped under F1. Follow Section 10.5 for final access.

- Log every run’s configuration, seed, data or split version, checkpoint ID, GPU hours and sample grids as applicable. Record the diagnostic and the comparison run for changes to allowed settings.

- At most one controlled ablation (S-13) and only after the core gate.

- Report failed runs and failure images. A negative result with evidence is an acceptable result.

## 8.7 Troubleshooting guide

| **Symptom**                                           | **Likely cause**                                         | **First thing to try**                                               |
|-------------------------------------------------------|----------------------------------------------------------|----------------------------------------------------------------------|
| **Every word looks the same, whatever the text** | Generator ignores the text, or the mask is wrong | Check masks and embeddings. If needed, raise the text-loss weight on validation. |
| **The same word looks identical for different seeds** | Generator ignores noise | Check EV-05 and Inspector saturation. Tune allowed settings on validation. A change to noise dimensions requires Section 12.4. |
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
| **Phases** | P0 bootstrap, audit and mapping. P1 manifests, loader and Reader smoke test. P2 Reader validation and baseline. P3–P4 support. P5 evaluation. |

### Task list (do in this order)

| **ID**    | **Task**                  | **What to do**                                                                                                                                                                                                      | **Done when**                                                                              |
|-----------|---------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------|
| **M1-T1** | Dataset audit | Run DATA-01 in Colab after bootstrap. Inspect the tree, count PNGs, inspect both TXT files, compare with original IAM numbers, check 20 seeded image/label pairs, and record the licence. | One-page report covers Section 7.2. Zaid reviews it. Record mapping pending if it needs T2. |
| **M1-T2** | Writer mapping            | Follow Section 7.3: paths A, B, C in order. Build writer_map.csv (word, form, writer). Trigger fallback F1 only with team approval.                                                                                 | Every kept image has a writer ID, or F1 is approved and recorded.                          |
| **M1-T3** | Master manifest           | Parse labels. Create the manifest (Section 6.4). Mark is_target_eligible for labels matching 1 to 10 letters a–z exactly. Do not change any label.                                                                  | No missing files. Table of letter and length counts.                                       |
| **M1-T4** | Splits and leakage test | Apply Section 7.4 and the digests in Section 6.4. Save the training-writer index mapping and run creation-time T01 checks. | T01 evidence saved and the test manifest locked. |
| **M1-T5** | Dataset and loader        | Return refs \[10,1,32,128\], target, ids, length, mask, writer index, sample ids. Preprocess as Section 7.5. Training-only augmentation. Even sampling across writers.                                              | Shape and range tests pass. Preview grid saved. Loader does not starve the GPU.            |
| **M1-T6** | Reader Check | Run S2 in P1. In P2, train on real train images, select by validation CER and verify resume. Expose Reader(image) and reader_loss. Verify finite gradients through the frozen Reader to its input. | S2 and T03 pass. Reader reaches provisional EV-09 CER ≤20%. Frozen checkpoint and resume evidence saved. |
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
| **Phases** | P1 text pipeline, overfit, trainer smoke and resume. P2 component support. P3 joint training and G3. P4 full training and inference handoff. |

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

models/text_encoder.py, models/generator.py, train.py, evaluation/variation.py, tests/test_generator.py. Zaid coordinates the trainer keys in the root config.yaml.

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
| **Phases** | P0–P2 volunteer protocol and collection, P1 network smoke tests, P2 Writer Check validation, P3 style swap, P4 integration and protocol pilot, P5 studies. |

### Task list and dependencies

Start M3-T6 in P0 in parallel with the model work and finish collection by P2. Prepare and pilot the study protocol for P4 sign-off, then run the final studies in P5.

| **ID**    | **Task**                     | **What to do**                                                                                                                                                        | **Done when**                                                                                                |
|-----------|------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------|
| **M3-T1** | Style Encoder                | Build the Section 4.5 design: shared CNN per crop, then the mean over 10 crops to \[B,128\]. Use GroupNorm.                                                           | Shape test passes. Shuffling the 10 crops gives the same style vector.                                       |
| **M3-T2** | Writer Check | Train on real IAM training-writer images. Hold out distinct labelled images as in Section 7.4. Store the index mapping. Run S4 in P1 and freeze the selected checkpoint in P2. | S4 passes. Closed-set holdout top-1 ≥25% (provisional). Report chance, class coverage and sample counts. |
| **M3-T3** | Style loss interface         | Agree with Zaid how L_style is computed. Verify gradients reach the generated image while the Writer Check weights stay frozen.                                       | S6 gradient check passes.                                                                                    |
| **M3-T4** | Style swap test | Fix text and noise and change only the reference writer’s style vector. Inspect visible changes on IAM validation writers. Writer Check scores on known classes are optional diagnostics. | Seeded examples and visible difference documented. If none, tell Zaid (R6). |
| **M3-T5** | infer.py pipeline | Connect consent, Word Cutter, text validation, Style Encoder, generation, Page Builder, save and run record. Accept text or a text file and return clear errors. | T05 and T06 pass on CPU and GPU using permitted samples. T09 uses volunteers locally in P5. |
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

- Using volunteer photos outside the consented testing and studies protocol.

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
| **Phases** | P1 Inspector sanity, P2 Word Cutter assessment and segmentation report, P3 stability, P4 Page Builder and realism. |

### Task list and dependencies

Develop M4-T3 before M4-T4. Run the frozen Word Cutter assessment and produce the M4-T8 report in P2. Start stability logging with the Inspector smoke tests and use it during P3. In P4 finish M4-T5 before page realism or optional extras.

| **ID**    | **Task**                | **What to do**                                                                                                                                                                                                                                                                                                                                | **Done when**                                                                                                 |
|-----------|-------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------|
| **M4-T1** | Inspector               | Build the Section 4.5 design with spectral normalisation. Write d_loss(real, fake) (hinge) and g_adv_loss(fake).                                                                                                                                                                                                                              | S5 passes. Gradients are finite. Real and fake labels tested.                                                 |
| **M4-T2** | Stability monitoring    | Log Inspector accuracy, mean real and fake logits, and loss ratio. Write the rules for what to try when the Inspector wins (Section 8.7) and agree them with Zaid.                                                                                                                                                                            | Monitoring plots in TensorBoard. One-page rules document.                                                     |
| **M4-T3** | Photo cleaning | Validate, convert to gray, deskew, clean background and extract an ink mask. Remove ruled lines using classical vision. Develop on permitted samples outside the 20-person evaluation set. | At least ten varied development photos produce clean masks. |
| **M4-T4** | Line and word cutting | Find lines and word boxes, crop grayscale, reject unusable crops and return ten distinct crops across the page. Use the Section 6 canvas. Keep previews in memory by default. Freeze settings before the P2 volunteer check. | At least 80% of volunteer photos give ten usable crops (provisional), with clear errors otherwise. |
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
> Apply the stated provisional thresholds at their phase gates. Confirm the final protocol and targets using development evidence before opening the test split. Change a target only under Section 12.4. Report any miss.

| **ID**    | **Metric**             | **Method**                                                                                                                       | **Provisional target**                                                        | **Owner**           |
|-----------|------------------------|----------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|---------------------|
| **EV-01** | Leakage | Section 7.4 and T01 verify writer disjointness, reference distinctness and target exclusion. Report form-only enforcement under approved F1. | Zero writer overlap in standard mode | Huzaifa |
| **EV-02** | Readability            | CER and WER from human transcription of 200 generated, 200 real and 200 font words (Section 10.4).                               | Generated CER ≤ 30%                                                           | Huzaifa             |
| **EV-03** | Seen vs unseen words   | Exact-match and CER reported separately on held-out writers.                                                                     | Report only                                                                   | Huzaifa             |
| **EV-04** | Style match            | Human same-writer choice test (Section 10.3), plus an automatic similarity as a secondary measure.                               | Correct ≥ 60% (chance 50%)                                                    | Amaanullah          |
| **EV-05** | Variation | Generate each of ten fixed words ten times using different seeds, with writer and text fixed per word. Report mean pairwise pixel difference, repeat-seed reproducibility and the seeded visual check. | At least 9 of the 10 words show visible variation across their generations, with readability maintained | Zaid |
| **EV-06** | Realism test           | Blind real-or-computer-made study (Section 10.2).                                                                                | Ours judged human more often than the font baseline; clear if gap ≥ 15 points | Amaanullah          |
| **EV-07** | Pipeline and usability | Valid input gives a correctly ordered page. Invalid input gives an understandable error. Report latency and memory.              | All test cases pass                                                           | Amaanullah          |
| **EV-08** | Word Cutter            | Share of volunteer photos giving 10 usable crops.                                                                                | ≥ 80%                                                                         | Jalal               |
| **EV-09** | Component checks | Reader CER on real IAM validation words. Writer Check top-1 on the held-out images of known training classes in Section 7.4. Report the class count, chance level, coverage and sample sizes. | Reader CER ≤20%. Writer Check top-1 ≥25%. | Huzaifa, Amaanullah |

*FID is an optional descriptive metric [9]. Use it only with a team-approved method under Section 12.4. The primary style evidence remains EV-04.*

## 10.2 The realism test (EV-06)

> **What it is, in plain words**
>
> A blind test. People look at handwritten pages, one at a time, with no hints, and answer one question: **“Was this written by a human or generated by a computer?”**
>
> Compare the fraction judged human between StyleScript and the selected font baseline under the controlled stimulus conditions below.

| **Design item**                  | **Rule**                                                                                                                                                                                                                    |
|----------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Page types**                   | R real: the volunteer’s own words, cut from their page. G generated by StyleScript from that volunteer’s reference. B font baseline.                                                                                        |
| **Same text, same pipeline**     | R, G and B for one question use the same short text (2 to 3 lines), the same page size, margins, background and the same Page Builder settings.                                                                             |
| **Equal resolution rule**        | R words are also passed through the 32 × 128 preprocessing and the Page Builder, so sharpness is not a giveaway. Otherwise raters would simply spot the blurrier pages.                                                     |
| **References versus stimuli** | Choose real stimulus text whose actual handwritten transcription fits FR-03. Use reference crops from another part of the page, with no shared word images. Use the identical intended text for the generated and font versions. |
| **Each rater sees**              | 12 pages: 4 R, 4 G, 4 B, in random order, one at a time. Use at least 12 different texts. Rotate so each text appears as R, G and B across different raters, never twice for the same rater.                                |
| **Instructions to raters**       | “Some pages are handwritten by people and some were generated by a computer. For each page, choose Human or Computer.” Do not say how many of each. No personal data is collected.                                          |
| **Raters** | Recruit at least six per team member and obtain at least 20 completed study responses. Run the three-person T10 pilot first. Exclude pilot answers from the final result. |
| **Analysis** | Report the percentage judged Human and descriptive 95% Wilson intervals [11] for each of R, G and B. Report the G–B gap in percentage points and counts of people and ratings. Repeated ratings from one rater share a source of uncertainty. |
| **How much can 20 raters show?** | Twenty completed raters yield 80 ratings per page type. Under an independence approximation, uncertainty near a 50% rate can be about ±11 points per condition and ±15 points for the gap. Ratings from one rater are related. Treat the 15-point threshold as the project’s descriptive criterion. |
| **Pass**                         | Minimum: G judged human more often than B. Clear result: gap of at least 15 points. Report the result either way.                                                                                                           |
| **Handling the pages** | Show coded pages only to participating raters under the recorded consent. Keep stimulus files in controlled storage and collect responses by item ID under RU-03. |

## 10.3 Style match test (EV-04)

Use a two-choice test with chance level 50%. Show one real sample and two generated pages of the same text, one from the matching reference and one from a different writer. Randomize the correct page position. Use four questions per rater and report counts, accuracy and a 95% interval. For a secondary automatic diagnostic, report similarity between style embeddings with the method declared in the signed protocol. State that the training Style Encoder is model-dependent. Report Writer Check scores only for diagnostic examples with known training-class labels.

## 10.4 Readability by transcription (EV-02)

1. Choose by seed: 200 generated, 200 real and 200 font words. Use held-out writer references for generated IAM cases. Eligible intended words are exactly 1–10 lowercase ASCII letters. The training vocabulary is used for EV-03 stratification and does not restrict the eligible text in EV-02. Record the source, counts and selection seed for each group.
2. Show one image at a time in randomized order. Hide the source type and intended text. Keep an item ID and a private answer key.
3. Obtain independently typed responses from at least two different people per item. Ask for a best guess on hard items. Score submitted blanks as empty readings and track missing responses separately. Resolve recruitment shortfalls before claiming the required coverage.
4. Score against intended text. Trim outer whitespace and collapse internal whitespace runs to one space without changing case, characters or punctuation. Use Levenshtein edit distance on characters for CER and whitespace-delimited words for WER. Sum edits and divide by the total reference characters or words across valid responses. Report real, generated and font results separately, with item and response counts and 95% intervals. Keep repeated readings of one item together during interval resampling.
5. Report EV-03 exact match and CER on held-out writers, grouped by presence in the final training manifest’s eligible target vocabulary. Apply the F1 claim limits if relevant. S-10 is optional after the core gate. Document any overlap between an independent recognizer’s training set and IAM.

For Reader validation and S2, decode the most likely CTC class at each time step, collapse consecutive repeated classes, then discard blanks. Use the same corpus CER aggregation on intended IAM labels. This Reader metric supports development and G3. Human transcription supplies the independent readability evidence.

## 10.5 Statistics and locking rules

- Report counts, sample sizes and 95% intervals. In the signed protocol, state the aggregation, interval method and sampling unit for each outcome. Use the per-condition Wilson summary for EV-06. For image-based rates, account for repeated measurements from a writer or item as applicable.
- In T4, Huzaifa generates the split, verifies it as part of creation and records the test CSV digest. After that lock, restrict test manifest access to the authorized P5 evaluation. S1, S2 and development work use permitted train and validation data.
- Before P5 access, sign the final protocol with the checkpoint ID, targets, evaluation code/settings, seeds, study stimuli lists already available and a fixed selection rule for items derived from the locked test rows. Apply that rule during the authorized run to materialize and record those remaining item lists without inspecting alternatives.
- Huzaifa authorizes one P5 evaluation window after checking the digest. The team can perform the declared stages within that window. A bug fix and rerun require documenting the bug, reason, versions and what was rerun. Use validation for tuning. Keep volunteer data and study pages for assessment.
- For figures, use seeded selections. Label supplemental best cases and show failure examples. Archive the reproducibility evidence in restricted storage under RU-03.

# 11. Testing and traceability

## 11.1 Test matrix

| **ID**  | **Test**         | **Expected result**                                                                                                        | **Owner**         |
|---------|------------------|----------------------------------------------------------------------------------------------------------------------------|-------------------|
| **T01** | Data split | Writer disjointness, split membership, ten distinct references and exclusion of the target. Approved F1 uses form groups and leaves writer disjointness unverified. | Huzaifa |
| **T02** | Text input       | cat, hello and a 10-letter word pass. Empty, uppercase, punctuation and 11-letter words are rejected with a clear message. | Zaid              |
| **T03** | Models           | Forward shapes agree with Section 6. Losses are finite. Gradients reach the intended parameters only.                      | Each owner        |
| **T04** | Train resume | Restart restores model and optimizer state, counters, RNG state, configuration and split hash. Verify loss continuity. | Zaid |
| **T05** | Reference photo  | A good photo gives 10 usable crops. A poor photo prompts a retry. Consent confirmation is required.                        | Jalal, Amaanullah |
| **T06** | Inference        | No weight updates. Correct output range. Ordered words. Same seed gives the same image.                                    | Amaanullah, Zaid  |
| **T07** | Page             | Wrapping without clipping. Newlines kept. Padding trimmed. Same seed gives the same irregularities.                        | Jalal             |
| **T08** | Evaluation | CER/WER agree on known strings. Test manifest digest matches the lock. Exports include metrics and run metadata from FR-09. | Huzaifa |
| **T09** | Volunteer photos | In P2 assess the frozen Word Cutter on every volunteer locally for EV-08. In P5 run the frozen pipeline locally and report failures for all twenty. | Jalal, Amaanullah |
| **T10** | Realism dry run  | Pilot with 3 people: instructions understood, forms work, rotation correct.                                                | Amaanullah        |

## 11.2 Traceability

| **Requirement**         | **Owner**        | **Verified by**  | **Evidence to save**                                     |
|-------------------------|------------------|------------------|----------------------------------------------------------|
| **FR-01, FR-08**        | Amaanullah       | T05, T06         | Run logs showing the notice, consent and error messages. |
| **FR-02**               | Jalal            | T05, T09, EV-08  | Preview images and segmentation report.                  |
| **FR-03**               | Zaid             | T02              | Test output.                                             |
| **FR-04, FR-05, FR-10** | Zaid, Amaanullah | T06 | Seeded outputs, CLI parity for text and text-file input, and confirmation that weights stayed fixed. |
| **FR-06, FR-07**        | Jalal            | T07              | Page samples with and without irregularities.            |
| **FR-09** | Huzaifa | T08 | Signed protocol, digest check and metrics with configuration, checkpoint ID, split version, seeds and samples. |
| **DATA-01**             | Huzaifa          | Audit report     | Report and writer map.                                   |
| **DATA-02, DATA-03**    | Huzaifa          | T01              | Manifests with hashes.                                   |
| **DATA-04**             | All              | T09              | Volunteer log (IDs only).                                |
| **EV-02, EV-03**        | Huzaifa          | Section 10.4     | Transcription sheets and scores.                         |
| **EV-04, EV-06**        | Amaanullah       | T10, studies     | Form export, analysis script and results table.          |
| **EV-05**               | Zaid             | T06              | Variation grids and scores.                              |
| **NFR-01, NFR-02, NFR-07** | Amaanullah, Zaid and component owners | T06, run logs | CPU/GPU latency, run IDs and GPU batch-size/memory evidence. |
| **NFR-03 to NFR-06** | All | T02, T04, T05, S1–S7 | Clear errors, local reference handling, pinned dependencies, smoke tests and resume evidence. |
| **RU-01 to RU-07** | All | Review checklist | README notice, consent evidence and restricted handling records. |

# 12. Project management

## 12.1 Phases and gates

Use about one week per phase as a planning unit. A phase advances when its evidence gate has been met or the team has approved a documented change under Section 12.4.

| **Phase** | **Main work**                 | **Exit criteria**                                                                                                                                                 |
|-----------|-------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **P0**    | Setup and dataset gate        | Repository, environments and shared config ready. DATA-01 complete. Writer mapping solved, or F1 formally agreed. This SRS approved.                              |
| **P1**    | Contracts and smoke tests     | Loader, networks and trainer skeleton run. Smoke tests S1 to S7 pass. 20 real 8 to 10 letter words checked for legibility at 32 × 128. Effort table recalibrated. |
| **P2**    | Component validation          | Reader and Writer Check meet EV-09. Inspector sanity passes. Word Cutter meets EV-08 on collected photos. Volunteer collection finished.                          |
| **P3**    | Joint training and gate G3    | First joint runs completed. Gate G3 decision below.                                                                                                               |
| **P4** | Full training and integration | End-to-end infer.py, checkpoint selected on validation, and signed final protocol. Record the status of SHOULD-level page realism. |
| **P5**    | Evaluation and report         | Locked test run, realism and style studies, transcription done. Report, demo and viva preparation complete.                                                       |

> **Gate G3 (end of Phase 3): continue or switch to the fallback**
>
> Continue with the full GAN plan only if all three hold on the **IAM validation partition**. Report whether it is writer-disjoint or form-grouped under approved F1. These criteria are provisional.
>
> • Readable: the frozen Reader Check measures corpus CER ≤50% on generated words. Report exact-match rate separately.
>
> • Variation: use the EV-05 seeded comparison to document visibly different outputs. Check Inspector logit and accuracy curves for persistent separation that starves the generator of a usable learning signal.
>
> • Style is used: swapping the style vector between two writers visibly changes the output (test M3-T4).
>
> If a criterion fails after Section 8.7 troubleshooting, record the G3 decision and select the applicable fallback under Section 13.2. F2, F3, and any associated change to evaluation, model family, input scope or thresholds require the appropriate Section 12.4 decision before proceeding.

## 12.2 Weekly routine and repository rules

- **Weekly integration meeting** (30 to 45 minutes): demo each module, run the contract tests together, review the issue log, update the effort log.

- **Effort log:** each member records hours per task. The weekly meeting compares totals to the plan and rebalances if needed.

- **Review:** the Section 9.0 reviewer checks the task evidence and contract tests before integration. Huzaifa handles the Module 1 repository workflow.

- **Repository layout:** root config.yaml, train.py, infer.py, README.md and requirements.txt, with module code under data/, models/, vision/, baseline/, evaluation/, studies/ and tests/. Keep actual IAM manifests, checkpoints, raw data and participant material in restricted storage under RU-03.

- **Single source of truth:** this SRS defines contracts and the root config.yaml stores their settings. Resolve implementation mismatches against the SRS. Use Section 12.4 when changing a requirement.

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
| **R4**  | Free GPU sessions end or quotas run out     | **HIGH**   | **MED**    | Use small models, checkpoint to Drive every epoch, and resume in Colab.            | Zaid             |
| **R5**  | Word Cutter fails on phone photos           | **MED**    | **HIGH**   | Photo guidelines, ruled-line removal, tests on 20 photos, fallback F4.           | Jalal            |
| **R6**  | Generator ignores the style vector          | **MED**    | **HIGH**   | Writer loss weight, style swap test M3-T4, gradient checks.                      | Amaanullah, Zaid |
| **R7**  | Modules do not fit together                 | **MED**    | **HIGH**   | Contracts, contract tests, weekly integration, one reviewer each.                | All              |
| **R8**  | Too few volunteers or raters                | **MED**    | **MED**    | Each member recruits; start collection in P0.                                    | Amaanullah       |
| **R9**  | A member is overloaded or falls behind      | **MED**    | **MED**    | Weekly effort log and rebalancing rule.                                          | All              |
| **R10** | 10-letter words illegible at 32 × 128       | **MED**    | **MED**    | Legibility check in P1; reduce max letters or enlarge canvas via change control. | Huzaifa          |
| **R11** | Licence or privacy problem | **LOW** | **MED** | Audit licence, record consent, keep participant and IAM artifacts in restricted storage and review public source for sensitive content. | All |
| **R12** | Test data used for tuning                   | **LOW**    | **HIGH**   | Locked manifest hash, frozen protocol, one-time test run.                        | Huzaifa          |

## 13.2 Fallback plans

| **ID** | **Trigger** | **Plan** |
|---|---|---|
| **F1** | Paths A to C fail to verify writer identity. | With all four members’ approval, split and sample by form and train the Writer Check on pseudo-writer classes. Limit IAM numbers to form-grouped evidence. Use the independent volunteers alone for unseen-writer claims. Record the changed claim and protocol. |
| **F2** | Gate G3 not met. | Step 1: restrict to lowercase words up to 6 letters and a small word list.<br>Step 2: switch to a simpler conditional model: the same networks trained directly to reproduce words, without the Inspector.<br>Compare it with the baseline and partial GAN results and report honestly. Claims shrink to what is shown. |
| **F3** | Reader cannot reach a usable level. | Review the training evidence and apply the documented Section 4.5 exception if justified. Propose any lower text-loss weight or Reader target. If still unusable, propose removing text loss and using human transcription for correctness. Record how the team will judge G3 before using an alternate rule. |
| **F4** | Word Cutter below target on phone photos. | Provide a manual crop-picking script for demos and evaluation, and report the Word Cutter failure rate separately. |

# 14. Deliverables and approval

## 14.1 Final deliverables

- Dataset audit, writer map, preprocessing scripts and split manifests with hashes.

- Source code for all four modules with tests, requirements.txt and a runnable smoke test.

- Trained checkpoints in restricted storage and documented resume and inference commands.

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

2.  Copy the paragraph below once, preserving lowercase and spacing the words normally. Write in your natural hand.

3.  Then write 3 or 4 extra lines about anything you like.

4.  The photographer places the page flat, in daylight, no flash, whole page in view, and takes one photo.

> **Paragraph to copy**
>
> the quick brown fox jumps over the lazy dog while seven quiet farmers carry fresh bread across the old bridge my neighbour keeps a small garden where tomatoes peppers and herbs grow every summer after lunch we walked to the market bought some fruit and watched the boats leave the harbour just before sunset

### Consent text

I agree that the StyleScript student team may use a photo of my handwriting for testing and may show selected real word crops, pages assembled from those crops and computer-generated pages to a small group of participating raters. The team will identify the photo by a number, store it privately and keep it out of public releases and model training. I can ask the team to delete it.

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
