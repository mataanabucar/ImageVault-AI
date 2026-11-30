# Decisions

- D-1 SQLite WAL + raw sqlite3 (no ORM) for throughput and control.
- D-2 One `contents` row per BLAKE3; all analysis keyed on content to skip byte-identical repeats.
- D-3 Pillow EXIF (no ExifTool installed); ExifTool optional later.
- D-4 Object/person detection via torchvision (BSD) instead of Ultralytics YOLO (AGPL-3.0).
- D-5 (revised) Export destinations may not overlap any source in either direction (stricter S-7, enforced in export). The scanner additionally prunes the data dir and all past export roots.
- D-6 SSIM verification uses stored thumbnails (SSD) rather than re-reading HDD sources.
- D-7 Backend binds 127.0.0.1 only.
