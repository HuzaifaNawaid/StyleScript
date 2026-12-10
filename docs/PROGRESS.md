# StyleScript Module 1 progress

## 2026-12-10 · K0 Colab bootstrap

**Status:** Implemented and locally verified. Real Colab run pending.

- [Bootstrap notebook](../notebooks/00_colab_bootstrap.ipynb) checks GPU availability and mounts Drive. It saves or reuses the IAM ZIP under `DRIVE_DIR/datasets`, extracts the archive to `/content/iam`, sets `IAM_ROOT` and prints a bounded relative tree. The default `DRIVE_DIR` is `MyDrive/StyleScript`, with separate checkpoint and output folders.
- [Synthetic tests](../tests/test_colab_bootstrap.py) cover empty notebook outputs, Python compilation, archive and extraction reuse, interrupted downloads, unexpected ZIP paths, existing local data and bounded tree output.
- Local `.\.venv\Scripts\pytest.exe -q`: **6 passed, 3 skipped**. The initial sandboxed run could not access Windows temporary directories. The same command passed when rerun with normal Windows file permissions.
- **Huzaifa:** upload the notebook to Colab, select GPU, add and enable `KAGGLE_API_TOKEN` under Secrets, run all cells and approve the Drive mount. Share the final summary and tree. If the checkout is available, point `PROJECT_DIR` at it. A fresh runtime should report that the Drive archive was reused.
- **Next:** verify K0 with the Colab evidence, then start M1-T1 with Huzaifa’s approval.
