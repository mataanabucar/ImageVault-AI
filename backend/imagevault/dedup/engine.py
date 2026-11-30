"""Visual dedup engine. OWNER: WS-B. Registered as job kind 'dedup'.

Contract: ``run_dedup(conn, ctx, settings) -> dict`` rebuilds dup_pairs/dup_groups/dup_members
for contents with decode_status='ok' (incremental where possible). Exact (byte-identical)
groups are derived from files sharing content_id and also materialized as kind='exact'.
"""
from __future__ import annotations


def run_dedup(conn, ctx, settings) -> dict:
    raise NotImplementedError
