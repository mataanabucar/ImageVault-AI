"""v0.2.0 scalability regressions: the optimized gallery query returns exactly the rows, order and totals
of the original query; the stage profiler is cheap and thread-safe."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from imagevault import perf
from imagevault.api.routes import images
from imagevault.api.schemas import ImageQuery
from test_dedup_pipeline import library  # noqa: F401


def _legacy_rows(conn, query):
    """The v0.1 query (reference implementation)."""
    conditions, args = images._filters(query)
    base = f"FROM files f LEFT JOIN contents c ON c.id=f.content_id WHERE {conditions}"
    total = conn.execute(f"SELECT count(DISTINCT coalesce(c.id,-f.id)) {base}", args).fetchone()[0]
    rows = conn.execute(
        f"""WITH ranked AS (
            SELECT coalesce(c.id,-f.id) AS content_id,f.id AS file_id,
                f.path,f.name,c.format,c.width,c.height,coalesce(c.size,f.size) AS size,
                c.capture_time,f.mtime_ns,coalesce(c.capture_time,{images._MTIME}) AS image_date,
                f.first_seen_at,c.quality_score,f.origin,f.origin_score,f.excluded,c.people_count,
                NULL AS semantic_score,NULL AS hit_order,
                row_number() OVER (PARTITION BY coalesce(c.id,-f.id)
                                  ORDER BY f.excluded,f.origin_score DESC,f.id) AS rank
                {base}
            )
            SELECT * FROM ranked WHERE rank=1 ORDER BY {images._SORTS[query.sort]},content_id
            LIMIT ? OFFSET ?""", (*args, query.limit, query.offset)).fetchall()
    return total, [(r["content_id"], r["file_id"], r["path"], r["image_date"]) for r in rows]


QUERIES = [
    *(ImageQuery(sort=s, limit=7) for s in images._SORTS if s != "relevance"),
    ImageQuery(sort="capture_desc", limit=5, offset=4),
    ImageQuery(sort="name_asc", limit=50, include_excluded=True),
    ImageQuery(sort="size_desc", limit=50, excluded_only=True),
    ImageQuery(sort="quality_desc", limit=50, min_quality=30, dup_status="unique"),
    ImageQuery(sort="capture_asc", limit=50, formats=["jpeg"], text="pictures"),
    ImageQuery(sort="added_desc", limit=3, offset=500),                           # past the end
]


@pytest.mark.parametrize("query", QUERIES, ids=lambda q: f"{q.sort}-{q.offset}-{q.excluded_only}-{q.text}")
def test_optimized_gallery_query_matches_original(library, query):
    conn, settings, source, expected, ids = library
    conn.execute("UPDATE files SET excluded=1, exclusion_rule='test' WHERE name LIKE 'small%'")
    total, rows = _legacy_rows(conn, query)
    page = images.query_page(conn, query)
    assert page.total == total
    assert [(i.content_id, i.file_id, i.path) for i in page.items] == [r[:3] for r in rows]


def test_stage_profiler_is_thread_safe_and_resets():
    perf.reset()

    def work(_):
        with perf.stage("test.stage", items=2, nbytes=10):
            pass
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, range(400)))
    snap = perf.snapshot()["stages"]["test.stage"]
    assert snap["calls"] == 400 and snap["items"] == 800 and snap["bytes"] == 4000
    assert list(perf.timed_iter("test.iter", iter([1, 2, 3]))) == [1, 2, 3]
    assert perf.snapshot()["stages"]["test.iter"]["items"] == 3
    perf.reset()
    assert perf.snapshot()["stages"] == {}
