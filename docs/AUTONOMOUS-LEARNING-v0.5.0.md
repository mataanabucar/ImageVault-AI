# ImageVault AI v0.5.0 (experimental): autonomous calibration and teacher-student learning

Status: **experimental checkpoint, in progress.** Branch `v0.5.0-dev`, worktree `ImageVault-AI-v050`. The
validated v0.4.0 candidate (`v0.4.0-dev`) and production are unchanged.

## Isolation

- Data: `data-dev/v050-preview` is a consistent SQLite backup copy of the General Photo Organization
  acceptance library (2,256 images). Diamond Dyes was not copied and is untouched.
- Preview: http://127.0.0.1:8786 (v0.4.0 preview stays on 8784, production on 8765).
- Models: the shared model folder is read-only for this worktree; the teacher weights are kept in the
  isolated `data-dev/teacher` folder.
- Protected data: the 30 held-out images, their duplicate-group members and near-duplicates (cosine ≥ 0.95):
  142 images. They are excluded from teacher labelling, clustering, group approval, training and tuning.

## Components (backend/imagevault/learning)

| Module | Purpose |
|---|---|
| `teacher.py` | Teacher prompt and closed vocabulary, JSON validation, deterministic destination mapping, backends (transformers Qwen3-VL with optional pure-PyTorch int8, llama.cpp server on loopback), forced-choice verification in both option orders, person verification |
| `acceptance.py` | Provenance rules: `multi_model`, `teacher_verified`, `unresolved` (queued), `ai_teacher` (rejected). Confident person detections are never overridden. |
| `classifiers.py` | numpy logistic regression (with fixed zero-shot prior offsets), prototypes, kNN; class balancing |
| `evaluation.py` | Grouped leave-one-out against human-verified learning labels only |
| `agent.py` | `autolearn` job: deterministic, resumable state machine with budgets, plateau stop and human-only ablation |
| `store.py` | Schema v12 tables `learning_runs`, `teacher_labels`, `learning_labels`, `learning_models` |
| `groups.py` | Group-based calibration suggestions and approval (`human_group` provenance) |
| `activation.py` | Explicit, guarded, reversible activation of a candidate; archive previews go stale |

API: `/api/learning/*`. UI: **Learning Center** (`/learning`, marked Experimental).

## Results so far (development benchmark: 100 non-protected images, 38 with human labels)

Accuracy counts only human-verified learning labels. It is a development diagnostic, not a population estimate.

| Teacher | Broad correct (of 38) | s/image | Peak VRAM | JSON valid |
|---|---|---|---|---|
| Trusted classifier | 20 (abstains on 9) | – | – | – |
| Qwen3-VL-2B FP16 | 19 | 2.3 (5.8 with verification) | 5.8 GB alloc | 99/100 |
| Florence-2 base (captions + keyword rules) | 14 | 0.6 | 0.6 GB | captions only |
| Qwen3-VL-4B int8 (W8A8) | pending | ~6 | 6.3 GB alloc | pending |

- Qwen3-VL-2B reported "high" confidence on all 38 human-labelled images, right or wrong. Self-reported
  confidence therefore does not decide acceptance on its own.
- Accepted provisional labels on human-labelled images: 14/19 correct (2B). Not sufficient.
- Learning: a human-only regularized prior-offset logistic regression reaches 21/38; adding the accepted 2B
  labels also gives 21/38. No measurable benefit from AI labels yet.

## Outstanding

- llama.cpp Q4_K_M benchmark (user-authorized; pending provenance verification).
- Teacher methodology comparison (staged, evidence-first, focused questions, higher resolution, detector/OCR
  reconciliation, alternative-answer verification).
- Browser validation of the Learning Center; pause/resume/cancel, budgets, group approval and activation on
  disposable data.
- The 500-image, three-round experiment runs only if the acceptance criteria are met.

## Tests

- Backend: 496 passed, 2 skipped (full suite), including 25 new `test_v050_autolearn.py` tests.
- Frontend: `npm run build` passes. Browser validation is pending.
