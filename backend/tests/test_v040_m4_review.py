"""v0.4.0 M4: unified review center (summary counts per kind, items, scoping, sort/pagination, dismiss/snooze)."""
import json
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from imagevault.api.app import create_app
from imagevault.config import Settings, get_settings, set_settings
from imagevault.db.database import connect, transaction
from imagevault.dedup.relations import LOCAL_VERIFICATION_VERSION

NOW = "2026-12-01T10:00:00+00:00"
EXPECTED = {"uncertain_duplicates": 2, "bulk_duplicates": 1, "category_conflicts": 1, "ambiguous_categories": 1,
            "uncertain_origin": 1, "unnamed_people": 1, "failed_files": 2, "archive_changes": 2,
            "archive_conflicts": 1, "hard_rejections": 0, "hierarchy_ambiguous": 0, "hierarchy_broad": 0}
EXPECTED_S1 = {"uncertain_duplicates": 1, "bulk_duplicates": 1, "category_conflicts": 1, "ambiguous_categories": 1,
               "uncertain_origin": 0, "unnamed_people": 1, "failed_files": 1, "archive_changes": 1,
               "archive_conflicts": 0, "hard_rejections": 0, "hierarchy_ambiguous": 0, "hierarchy_broad": 0}


@pytest.fixture
def configured(tmp_path):
    previous = get_settings()
    settings = Settings(data_dir=tmp_path / "application", models_root=tmp_path / "shared-models", port=8775)
    settings.models_dir.mkdir(parents=True)
    set_settings(settings)
    try:
        yield settings
    finally:
        set_settings(previous)


def client():
    return TestClient(create_app(), client=("127.0.0.1", 52121))


def call(c, method, route, status=200, **kwargs):
    response = c.request(method, f"/api{route}", **kwargs)
    assert response.status_code == status, response.text
    return response.json()


def db():
    return closing(connect(get_settings().db_path))


def add_file(conn, fid, source_id, content_id, name, *, status="analyzed", error=None, size=100):
    root = conn.execute("SELECT path FROM sources WHERE id=?", (source_id,)).fetchone()[0]
    path = f"{root}\\{name}"
    conn.execute("""INSERT INTO files(id,source_id,path,path_lc,rel_path,dir_path,name,ext,size,mtime_ns,content_id,
                    status,error,origin,first_seen_at,last_seen_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                 (fid, source_id, path, path.lower(), name, root, name, "jpg", size, 0, content_id, status, error,
                  "user", NOW, NOW))


def group(conn, gid, kind, status, members, rec, algo=LOCAL_VERIFICATION_VERSION, confidence=0.9):
    conn.execute("""INSERT INTO dup_groups(id,kind,status,confidence,anchor_content_id,recommended_content_id,
                    recommendation_json,algo_version,created_at) VALUES (?,?,?,?,?,?,?,?,?)""",
                 (gid, kind, status, confidence, members[0], members[0], json.dumps(rec), algo, NOW))
    for i, cid in enumerate(members):
        conn.execute("INSERT INTO dup_members(group_id,content_id,relation,role) VALUES (?,?,?,?)",
                     (gid, cid, "anchor" if i == 0 else "near", "keep" if i == 0 else "duplicate"))


def seed(tmp_path, archive_root=None):
    """Two sources; one or more items of every review kind (see EXPECTED / EXPECTED_S1)."""
    (tmp_path / "s1").mkdir(exist_ok=True)
    (tmp_path / "s2").mkdir(exist_ok=True)
    with db() as conn, transaction(conn):
        for sid in (1, 2):
            conn.execute("INSERT INTO sources(id,path,label,created_at) VALUES (?,?,?,?)",
                         (sid, str(tmp_path / f"s{sid}"), f"S{sid}", NOW))
        for cid in range(1, 10):
            conn.execute("""INSERT INTO contents(id,blake3,size,format,decode_status,created_at)
                            VALUES (?,?,?,?,?,?)""",
                         (cid, f"h{cid}", cid * 1000, "jpeg", "corrupt" if cid == 6 else "ok", NOW))
        # s1: contents 1,2,3,6 ; s2: 4,5,7,8 ; content 9 nowhere (failed file in s2)
        for fid, sid, cid in ((1, 1, 1), (2, 1, 2), (3, 1, 3), (4, 2, 4), (5, 2, 5), (6, 1, 6), (7, 2, 7), (8, 2, 8)):
            add_file(conn, fid, sid, cid, f"img{fid}.jpg")
        add_file(conn, 9, 2, None, "broken.jpg", status="error", error="Read failed")
        add_file(conn, 10, 2, 9, "gone.jpg", status="missing")
        group(conn, 1, "visual", "uncertain", [1, 2], {"explanation": "Weak identity evidence"}, confidence=0.6)
        group(conn, 2, "visual", "confirmed", [3, 4], {"decision_version": 2, "confident": True,
                                                       "explanation": "Verified higher fidelity"})
        group(conn, 3, "visual", "confirmed", [4, 5], {"decision_version": 2, "confident": False,
                                                       "tradeoffs": {"5": ["resolution"]}})
        group(conn, 4, "visual", "reviewed", [1, 3], {"confident": False})              # decided: nowhere
        group(conn, 5, "visual", "confirmed", [7, 8], {"confident": True}, algo="legacy")  # legacy -> uncertain
        group(conn, 6, "exact", "confirmed", [5], {"confident": True})                    # exact: automatic
        conn.execute("""INSERT INTO categories(id,name,kind,created_at,rules_digest,enabled)
                        VALUES (1,'Shirts','custom',?, 'd1', 1)""", (NOW,))
        for cid, decision, hard, digest in ((1, "review", "[]", "d1"), (2, "review", "[]", "d1"),
                                            (3, "strong", '[{"rule":"people.max","detail":"has people"}]', "d1"),
                                            (4, "review", "[]", "old")):
            conn.execute("""INSERT INTO category_evidence(content_id,category_id,model,rules_digest,decision,score,
                            hard_reasons_json,updated_at) VALUES (?,?,?,?,?,?,?,?)""",
                         (cid, 1, "m", digest, decision, 0.4 + cid / 100, hard, NOW))
        conn.execute("INSERT INTO content_categories VALUES (2,1,0.5,'user','confirmed',?)", (NOW,))
        conn.execute("INSERT INTO content_categories VALUES (3,1,0.5,'user','confirmed',?)", (NOW,))
        for cl, name, count in ((1, None, 2), (2, "Alice", 1), (3, "", 0)):
            conn.execute("INSERT INTO face_clusters(id,name,face_count,created_at) VALUES (?,?,?,?)",
                         (cl, name, count, NOW))
        conn.execute("INSERT INTO faces(id,content_id,bbox_json,score,cluster_id) VALUES (1,1,'[0,0,1,1]',0.9,1)")
        conn.execute("INSERT INTO faces(id,content_id,bbox_json,score,cluster_id) VALUES (2,2,'[0,0,1,1]',0.9,1)")
        conn.execute("UPDATE face_clusters SET cover_face_id=1 WHERE id=1")
        root = str(archive_root or tmp_path / "archive-db-only")
        conn.execute("""INSERT INTO managed_archives(id,name,root,root_identity_json,created_at)
                        VALUES (1,'Main',?,'[0,0]',?)""", (root, NOW))
        conn.execute("""INSERT INTO archive_sync_plans(id,archive_id,state,token,state_digest,created_at)
                        VALUES (1,1,'superseded','t','x',?)""", (NOW,))
        conn.execute("""INSERT INTO archive_sync_plans(id,archive_id,state,token,state_digest,created_at)
                        VALUES (2,1,'previewed','t','x',?)""", (NOW,))
        for oid, plan, seq, op, cid, to_rel, status in (
                (1, 1, 1, "copy", 2, "old/a.jpg", "pending"),          # superseded plan: ignored
                (2, 2, 1, "copy", 1, "b/one.jpg", "pending"),
                (3, 2, 2, "move", 4, "a/four.jpg", "pending"),
                (4, 2, 3, "conflict", 5, "c/five.jpg", "pending"),
                (5, 2, 4, "copy", 3, "d/three.jpg", "done")):
            conn.execute("""INSERT INTO archive_sync_ops(id,plan_id,seq,op,content_id,to_rel,reason,size,status)
                            VALUES (?,?,?,?,?,?,?,?,?)""", (oid, plan, seq, op, cid, to_rel, "new eligible", 10, status))


def counts(c, **params):
    data = call(c, "GET", "/review/summary", params=params)
    for k in data["kinds"]:
        assert k["link"] == f"/review?kind={k['kind']}" and k["label"]
    return {k["kind"]: k["count"] for k in data["kinds"]}


SNAPSHOT_TABLES = ("dup_groups", "dup_members", "content_categories", "category_evidence", "face_clusters", "files",
                   "managed_archives", "archive_sync_plans", "archive_sync_ops", "archive_entries", "folder_overrides")


def snapshot():
    with db() as conn:
        return {t: [tuple(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY rowid")] for t in SNAPSHOT_TABLES}


def test_summary_counts_per_kind_and_source_scoping(configured, tmp_path):
    with client() as c:
        seed(tmp_path)
        before = snapshot()
        assert counts(c) == EXPECTED
        assert call(c, "GET", "/review/summary")["total"] == sum(EXPECTED.values())
        assert counts(c, source_ids="1") == EXPECTED_S1
        assert counts(c, source_ids=["1", "2"]) == EXPECTED
        assert counts(c, source_ids="1,2") == EXPECTED
        assert sum(counts(c, source_ids="99").values()) == 0
        call(c, "GET", "/review/summary", 422, params={"source_ids": "x"})
        for kind, expected in EXPECTED.items():
            page = call(c, "GET", "/review/items", params={"kind": kind})
            assert page["total"] == expected == len(page["items"])
            scoped = call(c, "GET", "/review/items", params={"kind": kind, "source_ids": "1"})
            assert scoped["total"] == EXPECTED_S1[kind] == len(scoped["items"])
        assert snapshot() == before          # read-only


def test_item_shapes(configured, tmp_path):
    with client() as c:
        seed(tmp_path)

        def items(kind, **params):
            return call(c, "GET", "/review/items", params={"kind": kind, **params})["items"]

        unc = items("uncertain_duplicates", sort="confidence", order="asc")
        assert [i["group_id"] for i in unc] == [1, 5] and [i["key"] for i in unc] == ["1", "5"]
        assert unc[0]["content_ids"] == [1, 2] and unc[0]["detail"] == "Weak identity evidence"
        assert unc[0]["title"].startswith("Duplicate group #1") and unc[0]["score"] == 0.6
        assert unc[0]["thumb_url"] == "/api/thumbs/1"
        bulk = items("bulk_duplicates")
        assert [(i["group_id"], i["content_ids"]) for i in bulk] == [(2, [3, 4])]
        origin = items("uncertain_origin")
        assert origin[0]["group_id"] == 3 and "contender" in origin[0]["detail"]
        amb = items("ambiguous_categories")
        assert [(i["key"], i["content_id"], i["category_id"]) for i in amb] == [("1:1", 1, 1)]
        assert amb[0]["title"] == "Shirts: image #1"
        conflict = items("category_conflicts")
        assert conflict[0]["key"] == "3:1" and "has people" in conflict[0]["detail"]
        people = items("unnamed_people")
        assert people[0]["cluster_id"] == 1 and people[0]["content_id"] == 1 and people[0]["content_ids"] == [1, 2]
        failed = items("failed_files", sort="name")
        assert [(i["key"], i["file_id"]) for i in failed] == [("9", 9), ("6", 6)]
        assert "Read failed" in failed[0]["detail"] and failed[1]["content_id"] == 6
        changes = items("archive_changes", sort="name")
        assert [(i["op"], i["op_id"], i["archive_id"], i["content_id"]) for i in changes] == [
            ("move", 3, 1, 4), ("copy", 2, 1, 1)]
        assert "Main" in changes[0]["detail"]
        conflicts = items("archive_conflicts")
        assert [(i["op"], i["key"]) for i in conflicts] == [("conflict", "4")]
        for bad in ({"kind": "nope"}, {"kind": "failed_files", "sort": "colour"}):
            call(c, "GET", "/review/items", 422, params=bad)
        call(c, "GET", "/review/items", 422, params={"kind": "failed_files", "order": "up"})


def test_items_pagination_and_sort_are_stable(configured, tmp_path):
    with client() as c:
        with db() as conn, transaction(conn):
            for cl in range(1, 26):   # many ties on size / date / name order
                conn.execute("INSERT INTO face_clusters(id,name,face_count,created_at) VALUES (?,NULL,?,?)",
                             (cl, 3 if cl % 2 else 5, NOW))
        for sort, order in (("size", None), ("size", "asc"), ("date", None), ("name", None), ("confidence", None)):
            seen = []
            for offset in range(0, 30, 7):
                page = call(c, "GET", "/review/items", params={"kind": "unnamed_people", "sort": sort,
                                                                "limit": 7, "offset": offset, **(
                                                                    {"order": order} if order else {})})
                assert page["total"] == 25
                seen += [i["cluster_id"] for i in page["items"]]
            assert len(seen) == 25 and len(set(seen)) == 25, (sort, seen)
            full = call(c, "GET", "/review/items", params={"kind": "unnamed_people", "sort": sort, "limit": 100,
                                                            **({"order": order} if order else {})})
            assert [i["cluster_id"] for i in full["items"]] == seen
        by_size = call(c, "GET", "/review/items", params={"kind": "unnamed_people", "sort": "size",
                                                           "limit": 100})["items"]
        odd, even = list(range(1, 26, 2)), list(range(2, 26, 2))
        assert [i["cluster_id"] for i in by_size] == even + odd      # size desc, then id
        asc = call(c, "GET", "/review/items", params={"kind": "unnamed_people", "sort": "size", "order": "asc",
                                                       "limit": 100})["items"]
        assert [i["cluster_id"] for i in asc] == odd + even


def test_dismiss_snooze_and_undo(configured, tmp_path):
    with client() as c:
        seed(tmp_path)
        before = snapshot()
        call(c, "POST", "/review/dismiss", json={"kind": "uncertain_duplicates", "key": "1"})
        assert counts(c)["uncertain_duplicates"] == 1
        assert counts(c, source_ids="1")["uncertain_duplicates"] == 0
        assert [i["key"] for i in call(c, "GET", "/review/items",
                                       params={"kind": "uncertain_duplicates"})["items"]] == ["5"]
        # snooze: default one week, explicit future time; past time refused
        snoozed = call(c, "POST", "/review/dismiss", json={"kind": "failed_files", "key": "9", "state": "snoozed"})
        assert snoozed["until"] > datetime.now(timezone.utc).isoformat()
        future = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
        call(c, "POST", "/review/dismiss", json={"kind": "ambiguous_categories", "key": "1:1", "state": "snoozed",
                                                 "until": future})
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        call(c, "POST", "/review/dismiss", 422, json={"kind": "failed_files", "key": "6", "state": "snoozed",
                                                      "until": past})
        call(c, "POST", "/review/dismiss", 422, json={"kind": "bogus", "key": "1"})
        call(c, "POST", "/review/dismiss", 422, json={"kind": "failed_files", "key": " "})
        now = counts(c)
        assert now["failed_files"] == 1 and now["ambiguous_categories"] == 0
        listed = call(c, "GET", "/review/dismissals")
        assert listed["total"] == 3
        assert {(d["kind"], d["key"], d["state"]) for d in listed["items"]} == {
            ("uncertain_duplicates", "1", "dismissed"), ("failed_files", "9", "snoozed"),
            ("ambiguous_categories", "1:1", "snoozed")}
        # an expired snooze brings the item back by itself
        with db() as conn, transaction(conn):
            conn.execute("UPDATE review_dismissals SET until=? WHERE kind='failed_files'", (past,))
        assert counts(c)["failed_files"] == 2
        assert call(c, "GET", "/review/dismissals", params={"kind": "failed_files"})["total"] == 0
        # undo (keys may contain ':')
        assert call(c, "DELETE", "/review/dismiss/ambiguous_categories/1:1")["restored"] is True
        assert call(c, "DELETE", "/review/dismiss/uncertain_duplicates/1")["restored"] is True
        call(c, "DELETE", "/review/dismiss/uncertain_duplicates/1", 404)
        assert counts(c) == EXPECTED
        # re-dismissing replaces the snooze with a dismissal
        call(c, "POST", "/review/dismiss", json={"kind": "failed_files", "key": "9", "state": "dismissed"})
        assert call(c, "GET", "/review/dismissals", params={"kind": "failed_files"})["items"][0]["until"] is None
        assert snapshot() == before            # dismissals never touch the reviewed data


def test_review_mutations_require_allowed_origin(configured, tmp_path):
    with client() as c:
        evil = {"Origin": "http://evil.example"}
        call(c, "POST", "/review/dismiss", 403, json={"kind": "failed_files", "key": "1"}, headers=evil)
        call(c, "DELETE", "/review/dismiss/failed_files/1", 403, headers=evil)
        ok = {"Origin": "http://127.0.0.1:8775"}
        call(c, "POST", "/review/dismiss", json={"kind": "failed_files", "key": "1"}, headers=ok)
    with TestClient(create_app(), client=("10.0.0.5", 5000)) as remote:
        assert remote.get("/api/review/summary").status_code == 403
