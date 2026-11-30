"""Copy-only consolidation. OWNER: WS-B. Registered as job kind 'export'.

Contract:
- ``plan_export(conn, req: ExportRequest, settings) -> int``  (export id; writes exports/export_items, no file I/O on dest except free-space probe)
- ``execute_export(conn, export_id: int, ctx, settings) -> dict``  (exclusive-create copy, BLAKE3 verify, JSONL manifest)
- ``plan_quarantine(conn, settings) -> QuarantinePlan``  (dry-run manifest only, S-12)
"""
