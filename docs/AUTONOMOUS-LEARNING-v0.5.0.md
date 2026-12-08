# ImageVault AI v0.5.0 (experimental): autonomous calibration and teacher-student learning

Status: **experimental checkpoint, complete for this phase.** Branch `v0.5.0-dev`, worktree
`ImageVault-AI-v050`. The validated v0.4.0 candidate (`v0.4.0-dev`) and production are unchanged.

**Decision: pseudo-label training is NOT activated.** The teacher adds information, but on the protected
development benchmark the AI-assisted student is not measurably better than a student trained on human labels
alone. The 500-image / three-round experiment was therefore not run. The infrastructure is kept.

## Isolation and safety

- Data: `data-dev/v050-preview` is a consistent SQLite backup copy of the General Photo Organization
  acceptance library (2,256 images). Diamond Dyes was not copied and is untouched.
- Disposable copy for write tests (activation, rollback, group approval, real runs):
  `data-dev/v050-disposable`, served on port 8787. Group approvals made by the browser test there are
  synthetic test decisions on disposable data only.
- Previews: 8786 (v0.5.0 preview, read-only use), 8787 (disposable), 8784 (v0.4.0), production 8765 (untouched).
- Protected data: the 30 held-out images, their duplicate-group members and near-duplicates (cosine ≥ 0.95):
  142 images. Excluded from teacher labelling, clustering, group approval, training, tuning and the
  benchmark (asserted by the study tools). Re-verified after all experiments: 142 protected, 38 human
  anchors, `hierarchy_learning_frozen` present, no learning rows written to the preview library.
- Originals were read only for the optional high-resolution pass, through `safety.open_source_readonly`;
  cloud-only files are refused, never hydrated. No archive operations were executed.

## Teacher runtime (llama.cpp)

- Official `ggml-org/llama.cpp` release b13053 (Windows x64 CUDA 12.4) plus cudart, extracted to
  `data-dev/runtime/llama.cpp-b13053`. SHA-256 of both zips match the GitHub release digests (release built
  by github-actions from commit b11253a1…). The executable is not Authenticode-signed (upstream does not sign).
- Model: `Qwen3VL-4B-Instruct-Q4_K_M.gguf` + `mmproj-Qwen3VL-4B-Instruct-F16.gguf`, SHA-256 match the
  Hugging Face LFS object ids; checked again on every launch.
- `tools/start_teacher_server.ps1`: `--host 127.0.0.1` only, all layers on the RTX 4060 Ti (`-ngl 99`),
  4 parallel slots, a per-install API key (`data-dev/runtime/teacher-api-key.txt`, unauthenticated requests
  get 401) and `--cache-ram 0`. ImageVault never launches the server itself; the client refuses non-loopback
  URLs.
- Operational finding: llama-server's host prompt cache defaults to 8 GiB. During the methodology study the
  process grew to 15.5 GB private memory on a 16 GB machine and the system ran out of memory (the
  high-resolution pass was stopped at 44 images). `--cache-ram 0` disables it.

## Results (development benchmark: 100 non-protected images, 38 with human labels)

Accuracy counts only human-verified learning labels (broad domain). This is a small development diagnostic,
not a population estimate. Methods were compared on the same 38 labels, so the best of them is
optimistically selected.

### Teachers

| Teacher | Broad (of 38) | Node | Person presence | JSON valid | Throughput | Peak memory |
|---|---|---|---|---|---|---|
| Trusted classifier (existing) | 20 (abstains on 9) | – | – | – | – | – |
| Florence-2 base (captions + keyword rules) | 14 | – | – | captions | 0.6 s/img | 0.6 GB VRAM |
| Qwen3-VL-2B FP16 (transformers, batched) | 19 | 10 | 31/34 | 99/100 | 2.3 s/img (5.8 with verification) | 5.8 GB VRAM alloc |
| Qwen3-VL-4B int8 W8A8 (custom, transformers) | 22 | 13 | 33/34 | 100/100 | 8.3 s/img with verification | 7.8 GB VRAM alloc (spills; slowed to ~16 s/img under pressure), 4.1 GB RAM |
| **Qwen3-VL-4B Q4_K_M (llama.cpp), single pass** | **25** | 15 | 31/34 | 100/100 (grammar) | **1.7 s/img** (4 slots; 5.9 s latency) | 6.7 GB GPU total in use; RAM see above |

- Q4_K_M vs custom INT8: same broad domain on 82/100 images; Q4_K_M is 5× faster, more accurate here, needs
  no custom quantization code and had no transport errors. One of 544 method records failed (staged stage 1
  repeated itself until its 300-token limit). **Recommended runtime.**
- Every model reported `"confidence": "high"` on every human-labelled image, right or wrong. Self-reported
  confidence is not used for acceptance.

### Methodology (all Qwen3-VL-4B Q4_K_M, same images)

| Method | Broad (of 38) | Node | Accepted-label precision (human images) | Runtime / 100 |
|---|---|---|---|---|
| single structured pass | 25 | 15 | 20/27 | 166 s |
| staged (evidence + image kind + domain, then attributes with domain fixed) | **27** | 15 | **22/27** | 234 s |
| evidence-first (free description, then structured) | 23 | 11 | 18/24 | 215 s |
| focused multiple-choice decision tree | **27** | 16 | 22/29 | 195 s |
| detector/OCR reconciliation (raw evidence only, never the trusted prediction) | 25 | 16 | 20/27 | 287 s |
| higher resolution (1024 px original, difficult images only) | 7/16 vs 6/16 from thumbnails | – | – | interrupted |
| alternative-answer verification (both option orders) | consistent on 37/45 disagreements | – | – | ~1 s each |

Exact McNemar test against the trusted classifier on the 38 labels: staged 8 vs 1 discordant (p = 0.039),
focused 9 vs 2 (p = 0.065), single 6 vs 1 (p = 0.125), custom INT8 5 vs 3 (p = 0.73). After allowing for
choosing the best of five methods, none of these is conclusive; the direction is consistent.

### Learning benefit (grouped leave-one-out on the 38 anchors, identical spec: prior-offset logistic regression, l2 = 10)

| Classifier | Correct (of 38) |
|---|---|
| Existing trusted classifier | 20 |
| Human-only lightweight classifier (37 human labels) | 21 |
| Teacher only (staged) | 27 |
| AI-assisted candidate, best acceptance rule (human + 43 accepted provisional labels) | 22 |
| AI-assisted, high-precision rule (method agreement + trusted agreement: 17/19 precision, 20 labels) | 21, one technology loss |

Live agent runs reach the same conclusion: replaying the INT8 teacher (35 accepted labels) and a live
llama.cpp run on the disposable copy both produced 21/38 candidates, which the agent rejected with
`failed: beats_human_only_ablation`.

### Acceptance criteria

| Criterion | Result |
|---|---|
| Teacher adds information beyond the existing classifier | **Yes, directionally** (27 vs 20; p = 0.039 uncorrected) |
| Accepted-label precision substantially better than 14/19 (74 %) | **No** at useful coverage (22/27 = 81 %); 18/20 only at low coverage with no learning gain |
| AI-assisted candidate beats the human-only classifier | **No** (+1 of 38 at best; not measurable) |
| No critical regressions / hard-exclusion violations | Yes: person conflicts and confident person detections were never overridden |

The teacher is more accurate than the student it is supposed to train. The bottleneck is not label
quantity but (a) the student (a linear head on frozen SigLIP2-base embeddings, which cannot absorb what the
teacher sees) and (b) a 38-image development set that cannot resolve differences of 1–2 images.

## Recommendation

1. **Integrate the teacher as a review assistant, not as a training source.** Run the llama.cpp Q4_K_M
   teacher with the staged method on Needs Review and group-calibration items and show its suggestion,
   evidence and alternative next to the trusted prediction. Only human confirmations become labels, so the
   teacher's higher accuracy speeds up calibration without any risk to provenance.
2. **Grow the human-verified development set to 150–200 labels** (group calibration makes this fast), then
   re-test pseudo-label training once with a pre-registered rule (staged teacher; accept when it agrees with
   the trusted classifier or wins pair verification in both orders; person rules unchanged) on labels not
   used to choose the method.
3. **One next teacher candidate, only if step 2 shows insufficient precision:** Qwen3-VL-8B-Instruct Q4_K_M
   on the same llama.cpp runtime (about 5 GB weights; 1–2 slots to stay inside 8 GB VRAM). No open-ended
   model search.
4. Keep `--cache-ram 0`, the API key and loopback binding in any integration.

## Components (backend/imagevault/learning)

| Module | Purpose |
|---|---|
| `teacher.py` | Prompt and closed vocabulary, JSON validation, destination mapping, backends (transformers Qwen3-VL with optional int8 W8A8; llama.cpp on loopback with API key), forced-choice verification in both orders, person verification |
| `methods.py` | Methodology variants: single, staged, evidence-first, focused, reconcile |
| `acceptance.py` | Provenance rules: `multi_model`, `teacher_verified`, `unresolved` (queued), `ai_teacher` (rejected); confident person detections are never overridden |
| `classifiers.py` | numpy logistic regression (fixed zero-shot prior offsets), prototypes, kNN; class balancing |
| `evaluation.py` | Grouped leave-one-out against human-verified labels only |
| `agent.py` | `autolearn` job: deterministic, resumable state machine; budgets; plateau stop; human-only ablation; a candidate is retained only if it passes all regression checks **and beats the human-only ablation**; never activates |
| `store.py` | Schema v12 tables `learning_runs`, `teacher_labels`, `learning_labels`, `learning_models` |
| `groups.py` | Group calibration suggestions and approval (`human_group` provenance) |
| `activation.py` | Explicit, guarded, reversible activation; archive previews go stale; rejected models refused |

Tools: `tools/bench_teacher.py`, `tools/teacher_methods.py`, `tools/analyze_teacher.py`,
`tools/acceptance_study.py`, `tools/run_experiment.py`, `tools/start_teacher_server.ps1`.
Bench outputs: `data-dev/v050-bench` (gitignored).

## Validation

- Backend: full suite 503 passed; `test_v050_autolearn.py` 28 tests, including API
  key / loopback, run detail with a live job (regression for a 500 found by the browser test), failed or
  interrupted runs never replacing the trusted classifier, and runtime budget.
- Activation/rollback, checked row by row on a copy: activation changed 123 hierarchy rows; after rollback
  0 rows and all `content_categories` differ from a clean re-evaluation.
- Browser (`frontend/e2e/ui-v050-learning.mjs`, Playwright, disposable preview 8787): page and status;
  recommended teacher preselected; rejected candidates refused by API and disabled in the UI with the
  failed check shown; activation dialog (stale archive previews), activation and rollback restoring the
  counts; group approval; a real llama.cpp run started from the UI with an 8-image budget (provenance only
  from the AI vocabulary, model and prompt version recorded, nothing activated); pause (takes effect at the
  next batch boundary; no labels while paused), resume, cancel; no page errors or 5xx: 34/34 passed. Result in
  `data-dev/v050-disposable/e2e-result.txt`.
- Teacher labels are reused across runs by content hash, model and prompt version (28 of the
  pause-test images came from cache).
