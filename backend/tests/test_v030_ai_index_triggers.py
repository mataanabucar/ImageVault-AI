"""Regression: index-tracking triggers must not fail under the outer statement's conflict policy
(second scan with indexing enabled raised UNIQUE constraint failed: ai_index_dirty.content_id)."""
from imagevault.db.database import connect, init_db, transaction, utcnow
from imagevault.ai.text import ensure_index_tracking


def test_repeated_writes_mark_dirty_once(tmp_path):
    db = tmp_path / "t.db"
    init_db(db)
    conn = connect(db)
    ensure_index_tracking(conn)
    conn.execute("INSERT INTO categories(id, name, created_at) VALUES (1, 'Docs', ?)", (utcnow(),))
    cols = {r["name"]: r for r in conn.execute("PRAGMA table_info(contents)")}
    required = [n for n, r in cols.items() if r["notnull"] and r["dflt_value"] is None and not r["pk"]]
    values = {n: ("x" if "TEXT" in (cols[n]["type"] or "").upper() else 1) for n in required}
    values["id"] = 1
    conn.execute(f"INSERT INTO contents({','.join(values)}) VALUES ({','.join('?' * len(values))})", list(values.values()))
    for _ in range(3):
        with transaction(conn):
            conn.execute("INSERT OR REPLACE INTO content_categories(content_id, category_id, score, source, updated_at) "
                         "VALUES (1, 1, 0.9, 'ai', ?)", (utcnow(),))
            conn.execute("INSERT OR REPLACE INTO content_text(content_id, kind, model, text, created_at) "
                         "VALUES (1, 'ocr', 'm', 'hello', ?)", (utcnow(),))
            conn.execute("UPDATE categories SET name='Documents' WHERE id=1")
    assert conn.execute("SELECT count(*) FROM ai_index_dirty").fetchone()[0] == 1
    # Old-style triggers are replaced on upgrade.
    names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'")]
    assert names and all(n.startswith("ai_index_v2_") for n in names)
