# Decisions

- D-1 SQLite WAL + raw sqlite3 (no ORM) for throughput and control.
- D-2 One `contents` row per BLAKE3; all analysis keyed on content to skip byte-identical repeats.
- D-3 Pillow EXIF (no ExifTool installed); ExifTool optional later.
- D-4 Object/person detection via torchvision (BSD) instead of Ultralytics YOLO (AGPL-3.0).
- D-5 (revised) Export destinations may not overlap any source in either direction (stricter S-7, enforced in export). The scanner additionally prunes the data dir and all past export roots.
- D-6 SSIM verification uses stored thumbnails (SSD) rather than re-reading HDD sources.
- D-7 Backend binds 127.0.0.1 only.
- D-8 Review-first export: byte-identical copies are exported once automatically; non-identical (visual) duplicates are omitted only from groups the user reviewed (R-C5, S-11). Automatic "confirmed" status is advisory.
- D-9 Zero-shot categories use the relative share (softmax over each category's best-prompt SigLIP logit across all categories; default threshold 0.15). Absolute SigLIP sigmoids for generic prompts are tiny and scale-fragile. Scores are labelled uncalibrated.
- D-10 Person counting uses torchvision fasterrcnn_mobilenet_v3_large_fpn (COCO weights; no explicit weight license, local use only). Faces use OpenCV Zoo YuNet (MIT) + SFace (Apache-2.0). Florence-2 is deferred.
- D-11 Mutating API calls require a loopback client and an allowed Origin (configured port, Vite dev, or same loopback Host). Export execution also requires the export-session cookie.
