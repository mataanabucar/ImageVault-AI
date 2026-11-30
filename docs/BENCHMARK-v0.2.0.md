# ImageVault AI v0.2.0: performance and accuracy report

**Result: scanning is 3.8x faster, duplicate detection 2.2x and AI analysis 2.0x on a 10,000-image library.** Duplicate-detection accuracy is unchanged (identical results), and category accuracy rose from 0.692 to 0.861 macro F1.

- Machine: RTX 4060 Ti 8 GB, 28-thread CPU, 16 GB RAM, NVMe SSD, Windows 11, PyTorch 2.8 CUDA FP16.
- Baseline: tag `v0.1.1-checkpoint`.
- Raw results: `docs/benchmarks/`. Tools: `tools/make_perf_library.py`, `tools/benchmark.py`, `tools/eval_ai.py`, `tools/eval_captions.py`.

## Test data
- **Speed and duplicates:** synthetic libraries of 1,000 files (1.0 GB) and 10,000 files (9.6 GB), from `tools/make_perf_library.py` with ground truth.
  - Mix: 12 / 6 / 2 / 1.2 MP JPEGs with EXIF, PNG screenshots and WebP.
  - Derived files: 8 % exact copies, 6 % recompressed, 4 % resized, 3 % format-converted, 3 % meaningful edits, 2 % app/system images.
- **Scalability:** the 10k index replicated to 90,220 images / 98,120 files.
- **AI accuracy:** 705 public COCO val2017 images with instance, keypoint and caption labels, plus 180 synthetic documents, screenshots and logos.
  - Thresholds were tuned on one half and are reported on the other half.
  - No personal images were used, and nothing was uploaded.

## Speed (default Balanced profile)
| Stage | 1k before | 1k after | 10k before | 10k after | 10k speed-up |
|---|---|---|---|---|---|
| Full scan: hash, EXIF, decode, thumbnail, signatures, quality | 80.4 s | 28.2 s | 1,056 s (9.3 img/s) | 276 s (35.6 img/s) | **3.8x** |
| Duplicate detection and verification | 91.5 s | 42.8 s | 1,147 s | 515 s | **2.2x** |
| Incremental rescan (unchanged) | 0.5 s | 0.5 s | 4.7 s | 4.2 s | 1.1x |
| AI: SigLIP 2 + categories + people (+ faces) | 42.9 s | 24.4 s | 355 s ¹ | 180 s ¹ | **2.0x** |
| Fast file names (all images) | 1.0 s | 0.3 s | n/a ² | 1.3 s | |
| Detailed captions, 1,000 images (Florence-2, beam 3) | 64.6 s | 63.3 s | 65.4 s | 65.6 s | unchanged |
| Export with checksum verification | 9.7 s | 6.5 s | 66.8 s (9.6 GB) | 68.1 s | disk-bound, unchanged |

¹ Clean AI-only runs: the same scanned 10k library, the old code from the checkpoint worktree versus the new code. Both runs processed all 9,022 images with no errors. In the combined 10k baseline run the AI phase loaded half-edited code and is excluded.
² Not comparable: the baseline AI phase stored no embeddings. Before the collision fix in this release, the new code took 66 s here (see below).

**Maximum performance profile (16 parallel images), 1k:** scan 19.2 s (4.2x), duplicates 37.7 s (2.4x), peak app RAM 1.7 GB.

### Bottlenecks found and fixed, in order of measured impact
1. **Scan was capped at 2 decodes at a time** (a global semaphore): workers spent 99 s waiting for a slot.
   - Reads are now separated from CPU work. Hard disks are still read one file at a time, in folder order.
   - A bounded sliding window replaces lock-step batches.
   - CPU work runs in worker processes, because `pdqhash` holds the GIL: threads plateaued at about 38 img/s.
   - Stored rows and thumbnail bytes are identical to a serial scan.
2. **Duplicate verification was single-threaded**: 307 ms per full-image pair, plus about 1,000 SQL lookups per image.
   - Verification now uses a bounded thread pool. The profile showed OpenCV native threads and memory traffic as the limit, not the GIL, and a process pool was slower.
   - Lookups are batched, and decoded pixels are reused. RAM is capped, and cancellation is checked between passes.
   - Results are bit-identical.
3. **Person detection upscaled 384 px thumbnails to 800 px**: 33 ms per image in the app. It now runs at 512 px: 15 ms per image, with better counts (below).
4. **Duplicate file names were resolved in quadratic time**: thousands of identical fast names took 66 s at 10k. Now linear: 1.3 s, same names.
5. **Gallery query at about 100k images**: a covering index plus a narrower representative-file query, with identical rows and order.

## Latency
| Query | 10k before | 10k after | 90k before | 90k after |
|---|---|---|---|---|
| Gallery page (200) | 41 ms | 40 ms | 485 ms | 407 ms |
| Filtered gallery page | 48 ms | 44 ms | 577 ms | 531 ms |
| Category gallery page | | | 268 ms | 109 ms |
| Dashboard statistics | 29 ms | 31 ms | 441 ms | 460 ms |
| Duplicate groups page | 7 ms | 8 ms | 7 ms | 9 ms |
| Text search, warm (first query loads the model, about 6 s) | | 33 ms | 7 ms | 8 ms |
| Similar-image search | | 26 ms | 2 ms | 2 ms |

Search latency under load varies between 7 and 33 ms because the benchmark runs other jobs at the same time. The 90k numbers come from an otherwise idle machine.

## Resources (10k, peak)
| Stage | App RAM before | App RAM after | GPU memory, whole device |
|---|---|---|---|
| Scan | 0.3 GB | 1.1 GB (worker processes) | 1.4 GB |
| Duplicates | 0.6 GB | 0.8 GB | 1.8 GB |
| AI | 2.4 GB | 3.1 GB | 6.9 GB (includes other apps) |

Scan memory is bounded by the RAM budget: CPU slots plus a byte budget for buffered files.

## Accuracy
**Duplicate detection: identical before and after**, at 1k and at 10k.
- 100 % of exact, recompressed, resized and converted copies were grouped with their originals.
- 0 of 289 meaningful edits were marked redundant.
- 0 groups mixed unrelated originals.
- 100 % of app/system images were excluded.

**Categories** (held-out half; F1):
| | People | Portraits | Groups | Animals | Vehicles | Home | Logos | Documents | Screenshots | Macro |
|---|---|---|---|---|---|---|---|---|---|---|
| v0.1 | 0.87 | 0.47 | 0.07 | 0.92 | 0.78 | 0.57 | 0.94 | 0.71 | 0.90 | **0.692** |
| v0.2.0 | 0.94 | 0.81 | 0.88 | 0.90 | 0.78 | 0.58 | 0.91 | 1.00 | 0.95 | **0.861** |

The gain comes from the person detector deciding people, portrait and group tags, plus tuned thresholds floored at 0.10.

**People counting** (705 COCO images):
- Count error (MAE) 0.742 → 0.489.
- Exact count 75.2 % → 74.5 %.
- Presence F1 0.958 → 0.958.

**Faces** (507 visible faces):
- Recall 0.515 → 0.688.
- Small faces 0.335 → 0.565.
- This uses source input up to 640 px, the COCO maximum. The app default is 1024 px.

## Evaluated, not adopted
| Option | Measured | Decision |
|---|---|---|
| SigLIP 2 Base 384 | macro F1 0.852 vs 0.861; 31 % slower; 1.5 GB | not adopted |
| Hidden "background" classes | +0.003 macro F1 once thresholds are tuned | not adopted |
| Learning from 10 confirmed/rejected examples | +0.003 macro F1 | on automatically from 3 confirmed images (adapts to your library) |
| Qwen3-VL-2B checking ambiguous decisions | macro F1 0.861 → 0.857; helps animals, vehicles, logos and screenshots, hurts home and documents; about 20 checks/s | not adopted |
| Florence-2 Large captions | same object recall as Base (0.431), 0.5 img/s (fills 8 GB VRAM) | not adopted |
| Qwen3-VL-2B captions | object recall 0.481 but more invented objects (0.14 vs 0.085 per caption), long captions, 5.5 img/s | not adopted |
| Florence-2 Base greedy decoding | 38 % faster, 0.10 vs 0.085 invented objects per caption | "Fast" caption option (Low resource and Maximum performance profiles) |
| ONNX Runtime CUDA FP16 (SigLIP vision) | 311 vs 627 img/s, equal outputs, half the VRAM | not adopted |
| TensorRT FP16 (via ONNX Runtime) | 790 vs 627 img/s (+26 %), 48 s engine build, about 2.5 GB of libraries; about 1-2 % end to end | not adopted |

## Recommended settings
- **This PC** (28 threads, 16 GB, RTX 4060 Ti 8 GB): **Balanced** for everyday use. The quick benchmark recommends 12 parallel images and AI batch 32.
- **Large first scans** you leave running: **Maximum performance**.
- **8 GB RAM or 4 threads or fewer:** **Low resource**.
- Keep hard-disk read workers at 1, so disks read sequentially.

## Limitations
- All speed figures are from an NVMe SSD. Hard-disk behaviour (one sequential reader) is covered by tests, not by a hard-disk benchmark.
- At about 100k images a gallery page takes about 0.4 s and the dashboard statistics about 0.45 s. A materialized gallery order would be the next step.
- Category and face accuracy come from COCO and synthetic proxies, not from personal libraries. Thresholds remain adjustable per category.
- The scan's byte budget covers buffered file bytes. Decoded pixels are bounded only indirectly, by the CPU-slot count.
- Export speed is limited by the disk and by the deliberate per-file fsync and re-hash.
