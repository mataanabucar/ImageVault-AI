"""Copy job registration."""
from contextlib import closing

from ..config import get_settings
from ..db.database import connect
from ..jobs.registry import register
from .service import execute_export


@register("export")
def run(ctx):
    with closing(connect(ctx.db_path)) as conn:
        result = execute_export(conn, int(ctx.params["export_id"]), ctx, get_settings())
    ctx.log("info", "Export finished", export_id=result["id"], verified=result["files_verified"],
            errors=result["errors"])
    if result["state"] != "completed":
        raise RuntimeError(f"Export incomplete: {result['errors']} items failed")
