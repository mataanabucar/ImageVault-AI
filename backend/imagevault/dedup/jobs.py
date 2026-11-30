"""Dedup job registration."""
from contextlib import closing

from ..config import get_settings
from ..db.database import connect
from ..jobs.registry import register
from .engine import run_dedup


@register("dedup")
def run(ctx):
    with closing(connect(ctx.db_path)) as conn:
        result = run_dedup(conn, ctx, get_settings())
    ctx.log("info", "Deduplication completed", **result)
