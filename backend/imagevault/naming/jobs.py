"""'naming' job: describe the selected export images and apply filenames to the plan."""
from contextlib import closing

from ..db.database import connect
from ..jobs.registry import register
from .service import generate


@register("naming")
def run(ctx):
    with closing(connect(ctx.db_path)) as conn:
        stats = generate(conn, ctx, int(ctx.params["export_id"]), force=bool(ctx.params.get("force")),
                         item_ids=ctx.params.get("item_ids") or None)
    ctx.log("info", "Filename generation finished", export_id=ctx.params["export_id"],
            generated=stats["generated"], cached=stats["cached"], failed=stats["failed"])
