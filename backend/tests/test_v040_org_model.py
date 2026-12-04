"""v0.4.0 M3: organization model (primary category, subcategory, tags, priorities, destination mappings) and
the Smart Category Builder additions (references, preview on a selection, destination impact).
Synthetic library rows + stub embeddings from the v0.3.1 rules tests (no GPU, no downloads)."""
from __future__ import annotations

import json

import pytest

from imagevault import organization as org
from imagevault.api.routes import organization as org_route
from imagevault.ai import service
from imagevault.db.database import utcnow
from test_v031_rules_service import GARMENT_RULES, IMAGES, lib, make_category  # noqa: F401


@pytest.fixture
def olib(lib):
    settings, conn, client = lib
    client.app.include_router(org_route.router, prefix="/api")
    return settings, conn, client


def cat(conn, name, *, priority=0, organizational=1, parent=None, kind="custom", enabled=1):
    row = conn.execute("SELECT id FROM categories WHERE name=?", (name,)).fetchone()
    if row:                            # a seeded built-in with the same name
        conn.execute("UPDATE categories SET priority=?,organizational=?,parent_id=?,enabled=? WHERE id=?",
                     (priority, organizational, parent, enabled, row[0]))
        return row[0]
    return conn.execute("""INSERT INTO categories(name,kind,prompts_json,created_at,priority,organizational,parent_id,
                           enabled) VALUES (?,?,'[]',?,?,?,?,?)""",
                        (name, kind, utcnow(), priority, organizational, parent, enabled)).lastrowid


def assign(conn, content_id, category_id, *, score=0.5, source="ai", state="auto", decision="possible"):
    conn.execute("""INSERT OR REPLACE INTO content_categories(content_id,category_id,score,source,state,updated_at)
                    VALUES (?,?,?,?,?,?)""", (content_id, category_id, score, source, state, utcnow()))
    if decision:
        conn.execute("""INSERT OR REPLACE INTO category_evidence(content_id,category_id,model,rules_digest,decision,
                        score,updated_at) VALUES (?,?,'m','d',?,?,?)""", (content_id, category_id, decision, score,
                                                                         utcnow()))


def archive_row(conn, tmp_path, name, organization):
    return conn.execute("""INSERT INTO managed_archives(name,root,root_identity_json,organization_json,created_at)
                           VALUES (?,?,'[0,0]',?,?)""", (name, str(tmp_path / name), json.dumps(organization),
                                                         utcnow())).lastrowid


def archive(conn, archive_id):
    return conn.execute("SELECT * FROM managed_archives WHERE id=?", (archive_id,)).fetchone()


def ok(response, status=200):
    assert response.status_code == status, response.text
    return response.json()


# ============================================================================ resolution
def test_brief_example_primary_sub_and_tags(olib):
    _, conn, client = olib
    dd = cat(conn, "Diamond Dyes Products", priority=10)
    shirts = cat(conn, "Shirts", parent=dd)
    ice = cat(conn, "Ice dyed", organizational=0)
    product = cat(conn, "Product photography", organizational=0)
    for c, score in ((dd, 0.6), (shirts, 0.5), (ice, 0.99), (product, 0.97)):
        assign(conn, 1, c, score=score, decision="strong")
    ok(client.post("/api/tags/1", json={"tags": ["blue", "Purple"]}))
    info = org.resolve(conn, [1])[1]
    assert (info["primary_id"], info["primary_name"]) == (dd, "Diamond Dyes Products")
    assert (info["sub_id"], info["sub_name"]) == (shirts, "Shirts")
    assert info["rel_dir"] == "Diamond Dyes Products/Shirts"
    assert {t["tag"].casefold() for t in info["tags"]} == {"ice dyed", "blue", "purple", "product photography"}
    assert {t["source"] for t in info["tags"]} == {"user", "category"}
    body = ok(client.get("/api/organization/1"))
    assert body["rel_dir"] == "Diamond Dyes Products/Shirts" and body["archives"] == []
    # Without the subcategory the empty {sub} part collapses.
    conn.execute("UPDATE content_categories SET state='rejected' WHERE content_id=1 AND category_id=?", (shirts,))
    assert org.resolve(conn, [1])[1]["rel_dir"] == "Diamond Dyes Products"


def test_priority_beats_score_and_manual_before_ai(olib):
    _, conn, _ = olib
    low = cat(conn, "Landscapes", priority=1)
    high = cat(conn, "Products", priority=5)
    assign(conn, 2, low, score=0.99, decision="strong")
    assign(conn, 2, high, score=0.31, decision="possible")
    assert org.resolve(conn, [2])[2]["primary_id"] == high            # never "highest AI score" alone
    same = cat(conn, "Catalog", priority=5)
    assign(conn, 2, same, score=0.2, source="user", state="confirmed", decision=None)
    info = org.resolve(conn, [2])[2]
    assert info["primary_id"] == same and "user-confirmed" in info["reason"]   # manual before AI at equal priority
    other = cat(conn, "Strong one", priority=5)
    assign(conn, 3, high, score=0.9, decision="possible")
    assign(conn, 3, other, score=0.4, decision="strong")
    assert org.resolve(conn, [3])[3]["primary_id"] == other           # strong before possible
    a, b = cat(conn, "Tie A", priority=7), cat(conn, "Tie B", priority=7)
    assign(conn, 4, a, score=0.5, decision="strong")
    assign(conn, 4, b, score=0.5, decision="strong")
    info = org.resolve(conn, [4])[4]
    assert info["primary_id"] == min(a, b) and info["conflict"]       # score, then id; flagged as ambiguous


def test_manual_override_beats_everything_and_validation(olib):
    _, conn, client = olib
    high = cat(conn, "High", priority=100)
    chosen = cat(conn, "Chosen", priority=0)
    child = cat(conn, "Chosen child", parent=chosen)
    stranger = cat(conn, "Stranger child", parent=high)
    descriptive = cat(conn, "Descriptive", organizational=0)
    assign(conn, 5, high, score=0.99, source="user", state="confirmed")
    body = ok(client.put("/api/organization/5", json={"primary_category_id": chosen, "subcategory_id": child}))
    assert body["primary_id"] == chosen and body["sub_id"] == child and body["reason"] == "manual override"
    assert body["rel_dir"] == "Chosen/Chosen child"
    ok(client.put("/api/organization/5", json={"primary_category_id": chosen, "subcategory_id": stranger}), 422)
    ok(client.put("/api/organization/5", json={"primary_category_id": descriptive}), 422)
    ok(client.put("/api/organization/5", json={"primary_category_id": 999999}), 422)
    ok(client.put("/api/organization/5", json={"subcategory_id": child}), 422)
    system = conn.execute("SELECT id FROM categories WHERE kind='system' LIMIT 1").fetchone()[0]
    ok(client.put("/api/organization/5", json={"primary_category_id": system}), 422)
    ok(client.put("/api/organization/999999", json={"primary_category_id": chosen}), 404)
    assert ok(client.post("/api/organization/bulk", json={"content_ids": [6, 7], "primary_category_id": chosen}))[
        "updated"] == 2
    assert {i["primary_id"] for i in org.resolve(conn, [6, 7]).values()} == {chosen}
    cleared = ok(client.put("/api/organization/5", json={"primary_category_id": None}))
    assert cleared["primary_id"] == high and cleared["override"] is None


def test_non_organizational_rejected_system_never_folders_and_fallback(olib, tmp_path):
    _, conn, _ = olib
    descriptive = cat(conn, "Blue things", priority=99, organizational=0)
    folder = cat(conn, "Folder", priority=1)
    disabled = cat(conn, "Disabled", priority=50, enabled=0)
    system = conn.execute("SELECT id FROM categories WHERE kind='system' LIMIT 1").fetchone()[0]
    assign(conn, 1, descriptive, score=0.99, decision="strong")
    assign(conn, 1, disabled, score=0.99, decision="strong")
    assign(conn, 1, system, score=1.0)
    assert org.resolve(conn, [1])[1]["rel_dir"] == "Unsorted"         # default fallback
    assert org.resolve(conn, [1])[1]["primary_id"] is None
    assign(conn, 1, folder, score=0.2, source="ai", state="rejected")
    assert org.resolve(conn, [1])[1]["primary_id"] is None            # rejected assignments are ignored
    assign(conn, 1, folder, score=0.2)
    assert org.resolve(conn, [1])[1]["rel_dir"] == "Folder"
    aid = archive_row(conn, tmp_path, "A", {"layout": "organized", "fallback": "To sort/{year}"})
    info = org.resolve(conn, [2], archive(conn, aid))[2]
    assert info["primary_id"] is None and info["rel_dir"].startswith("To sort/") and len(info["rel_dir"]) == 12
    with pytest.raises(ValueError):
        org.check({"layout": "organized", "fallback": "../escape"})
    assert org.check({"layout": "organized"}) == {"layout": "organized", "template": None}
    assert org.check({"layout": "date"})["layout"] == "date"            # M2 default unchanged


def test_mapping_per_archive_beats_library_default(olib, tmp_path):
    _, conn, client = olib
    dd = cat(conn, "Diamond Dyes Products", priority=3)
    sub = cat(conn, "Shirts", parent=dd)
    assign(conn, 1, dd)
    assign(conn, 1, sub)
    a1 = archive_row(conn, tmp_path, "A1", {"layout": "organized"})
    a2 = archive_row(conn, tmp_path, "A2", {"layout": "organized"})
    ok(client.put("/api/organization/mappings", json=[{"category_id": dd, "template": "Shop/{primary}/{sub}"}]))
    ok(client.put(f"/api/organization/mappings?archive_id={a2}",
                  json=[{"category_id": dd, "template": "Clients/DD/{year}"}]))
    assert org.resolve(conn, [1])[1]["rel_dir"] == "Shop/Diamond Dyes Products/Shirts"
    assert org.resolve(conn, [1], archive(conn, a1))[1]["rel_dir"] == "Shop/Diamond Dyes Products/Shirts"
    assert org.resolve(conn, [1], archive(conn, a2))[1]["rel_dir"].startswith("Clients/DD/")
    listed = ok(client.get(f"/api/organization/mappings?archive_id={a1}"))
    assert listed == [{"category_id": dd, "category_name": "Diamond Dyes Products", "template": "Shop/{primary}/{sub}",
                       "inherited": True}]
    assert ok(client.get(f"/api/organization/mappings?archive_id={a2}"))[0]["inherited"] is False
    ok(client.get("/api/organization/mappings?archive_id=999"), 404)
    descriptive = cat(conn, "Descriptive", organizational=0)
    ok(client.put("/api/organization/mappings", json=[{"category_id": descriptive, "template": "x"}]), 422)
    for bad in ("../x", "C:/x", "/abs", "{primary:>5}", "{unknown}", "{primary!r}", "a/./b"):
        ok(client.put("/api/organization/mappings", json=[{"category_id": dd, "template": bad}]), 422)
    ok(client.put("/api/organization/mappings", json=[]))                 # removes the library default
    assert org.resolve(conn, [1])[1]["rel_dir"] == "Diamond Dyes Products/Shirts"


def test_template_components_are_windows_safe_and_not_reserved(olib):
    _, conn, client = olib
    con = cat(conn, "CON", priority=1)
    sub = cat(conn, "Shirts: a/b?", parent=con)
    assign(conn, 1, con)
    assign(conn, 1, sub)
    assert org.resolve(conn, [1])[1]["rel_dir"] == "_CON/Shirts_ a_b_"
    quarantine = cat(conn, ".imagevault-quarantine", priority=2)
    assign(conn, 2, quarantine)
    rel = org.resolve(conn, [2])[2]["rel_dir"]
    assert org.reserved_component(rel) is None and rel != ".imagevault-quarantine"
    trailing = cat(conn, "Dots... ", priority=3)
    assign(conn, 3, trailing)
    ok(client.put("/api/organization/mappings", json=[{"category_id": trailing, "template": "{primary}/LPT1/{sub}"}]))
    assert org.resolve(conn, [3])[3]["rel_dir"] == "Dots/_LPT1"
    for part in org.resolve(conn, [3])[3]["rel_dir"].split("/"):
        assert org.reserved_component(part) is None


# ============================================================================ categories (PATCH, cycles)
def test_category_patch_organizational_priority_parent_and_cycles(olib):
    _, conn, client = olib
    a = make_category(client, name="A", rules=None)
    b = make_category(client, name="B", rules=None, parent_id=a["id"], organizational=False)
    assert b["parent_id"] == a["id"] and b["organizational"] is False and a["organizational"] is True
    c = ok(client.patch(f"/api/categories/{b['id']}", json={"priority": 7, "organizational": True}))
    assert c["priority"] == 7 and c["organizational"] is True
    ok(client.patch(f"/api/categories/{a['id']}", json={"parent_id": b["id"]}), 422)     # a -> b -> a
    ok(client.patch(f"/api/categories/{a['id']}", json={"parent_id": a["id"]}), 422)
    leaf = make_category(client, name="Leaf", rules=None, parent_id=b["id"])
    ok(client.patch(f"/api/categories/{a['id']}", json={"parent_id": leaf["id"]}), 422)  # longer cycle
    assert ok(client.patch(f"/api/categories/{b['id']}", json={"parent_id": None}))["parent_id"] is None
    assert ok(client.patch(f"/api/categories/{b['id']}", json={"priority": 1}))["parent_id"] is None
    system = conn.execute("SELECT id FROM categories WHERE kind='system' LIMIT 1").fetchone()[0]
    ok(client.patch(f"/api/categories/{system}", json={"organizational": True}), 422)


# ============================================================================ tags
def test_tags_crud_bulk_and_case_insensitive_keys(olib):
    _, conn, client = olib
    assert ok(client.get("/api/tags/1")) == []
    tags = ok(client.post("/api/tags/1", json={"tags": ["Ice  dyed", "ICE DYED", "blue"]}))
    assert sorted(t["tag"] for t in tags) == ["Ice dyed", "blue"]
    conn.execute("INSERT INTO content_tags VALUES (1,'Purple','purple','auto',?)", (utcnow(),))
    ok(client.post("/api/tags/1", json={"tags": ["PURPLE"]}))          # a user tag replaces the automatic one
    row = conn.execute("SELECT tag,source FROM content_tags WHERE content_id=1 AND tag_key='purple'").fetchone()
    assert tuple(row) == ("PURPLE", "user")
    assert org.add_tags(conn, [1], ["Blue"], source="auto") == 1         # never replaces the user tag
    assert conn.execute("SELECT source FROM content_tags WHERE content_id=1 AND tag_key='blue'").fetchone()[0] == "user"
    left = ok(client.delete("/api/tags/1?tag=ice%20DYED"))
    assert sorted(t["tag"] for t in left) == ["PURPLE", "blue"]
    ok(client.request("DELETE", "/api/tags/1", json={"tags": ["Blue"]}))
    assert [t["tag"] for t in ok(client.get("/api/tags/1"))] == ["PURPLE"]
    ok(client.post("/api/tags/1", json={"tags": [" "]}), 422)
    ok(client.post("/api/tags/1", json={"tags": ["x" * 101]}), 422)
    ok(client.get("/api/tags/424242"), 404)
    res = ok(client.post("/api/tags/bulk", json={"content_ids": [2, 3, 3], "add": ["Batch", "batch", "two"],
                                                 "remove": ["two"]}))
    assert res == {"content_ids": 2, "added": 4, "removed": 2}
    assert [t["tag"] for t in ok(client.get("/api/tags/3"))] == ["Batch"]
    ok(client.post("/api/tags/bulk", json={"content_ids": [2, 99999], "add": ["x"]}), 404)
    ok(client.post("/api/tags/bulk", json={"content_ids": [2]}), 422)
    descriptive = cat(conn, "Holiday", organizational=0)
    assign(conn, 3, descriptive)
    ok(client.post("/api/tags/3", json={"tags": ["holiday"]}))
    assert sorted((t["tag"], t["source"]) for t in ok(client.get("/api/tags/3"))) == [
        ("Batch", "user"), ("holiday", "user")]                         # one entry per key


# ============================================================================ preview
def test_organization_preview_counts(olib, tmp_path):
    _, conn, client = olib
    dd = cat(conn, "DD", priority=2)
    for cid in (1, 2, 3):
        assign(conn, cid, dd)
    conn.execute("UPDATE files SET status='hashed'")
    body = ok(client.get("/api/organization/preview?limit=5"))
    assert body["total"] == len(IMAGES) and body["unsorted"] == len(IMAGES) - 3 and body["conflicts"] == 0
    assert body["destinations"] == [{"rel_dir": "Unsorted", "count": 4}, {"rel_dir": "DD", "count": 3}]
    assert ok(client.get("/api/organization/preview?limit=1"))["destinations"] == [{"rel_dir": "Unsorted", "count": 4}]
    aid = archive_row(conn, tmp_path, "Scoped", {"layout": "organized", "fallback": "Inbox"})
    conn.execute("UPDATE managed_archives SET scope_json=? WHERE id=?", (json.dumps({"content_ids": [1, 5]}), aid))
    body = ok(client.get(f"/api/organization/preview?archive_id={aid}"))
    assert body["destinations"] == [{"rel_dir": "DD", "count": 1}, {"rel_dir": "Inbox", "count": 1}]
    assert body["total"] == 2 and body["unsorted"] == 1


# ============================================================================ smart builder
def test_references_change_digest_and_mark_evidence_stale(olib):
    _, conn, client = olib
    garment = make_category(client, name="Garments", rules=GARMENT_RULES)
    service.apply_categories(conn, [garment["id"]])
    cid = garment["id"]
    added = ok(client.post(f"/api/categories/{cid}/references", json={"content_id": 5, "polarity": "negative"}))
    assert added["references"] == {"positive": [], "negative": [5]}
    counts = next(c for c in ok(client.get("/api/categories")) if c["id"] == cid)
    assert counts["rules_digest"] != garment["rules_digest"] and counts["counts"]["stale"] == len(IMAGES)
    assert counts["rules"]["references"]["negative"] == [5]
    moved = ok(client.post(f"/api/categories/{cid}/references", json={"content_id": 5, "polarity": "positive"}))
    assert moved["references"] == {"positive": [5], "negative": []}
    assert ok(client.delete(f"/api/categories/{cid}/references?content_id=5"))["references"] == {
        "positive": [], "negative": []}
    assert ok(client.get(f"/api/categories/{cid}/references"))["references"] == {"positive": [], "negative": []}
    ok(client.post(f"/api/categories/{cid}/references", json={"content_id": 4242, "polarity": "positive"}), 404)
    ok(client.post(f"/api/categories/{cid}/references", json={"content_id": 1, "polarity": "maybe"}), 422)
    legacy = make_category(client, name="Legacy custom", rules=None)          # rules synthesized from prompts
    assert ok(client.post(f"/api/categories/{legacy['id']}/references",
                          json={"content_id": 1}))["references"]["positive"] == [1]
    builtin = conn.execute("SELECT id FROM categories WHERE kind='builtin' AND rules_json IS NULL LIMIT 1").fetchone()
    if builtin:
        ok(client.post(f"/api/categories/{builtin[0]}/references", json={"content_id": 1}), 422)


def test_preview_on_content_ids_subset(olib):
    _, conn, client = olib
    garment = make_category(client, name="Garments", rules=GARMENT_RULES)
    full = ok(client.post("/api/categories/preview", json={"category_id": garment["id"], "draft": {}}))
    assert sum(full["counts"].values()) == len(IMAGES)
    subset = ok(client.post("/api/categories/preview", json={"category_id": garment["id"], "draft": {},
                                                              "content_ids": [1, 2, 5]}))
    assert sum(subset["counts"].values()) == 3 and subset["content_ids"] == 3
    assert subset["counts"]["strong"] == 1 and subset["counts"]["rejected"] == 2     # 2 = person, 5 = beach
    assert {s["content_id"] for tier in subset["samples"].values() for s in tier} <= {1, 2, 5}
    assert conn.execute("SELECT count(*) FROM content_categories WHERE category_id=?",
                        (garment["id"],)).fetchone()[0] == 0                       # nothing written


def test_preview_destination_impact_for_organizational_category(olib):
    _, conn, client = olib
    garment = make_category(client, name="Ice dyes", rules=GARMENT_RULES, priority=5)
    other = cat(conn, "Other folder", priority=1)
    assign(conn, 1, other)
    body = ok(client.post("/api/categories/preview", json={"category_id": garment["id"], "draft": {}}))
    impact = {d["rel_dir"]: (d["before"], d["after"]) for d in body["destination_impact"]}
    strong = body["counts"]["strong"] + body["counts"]["possible"]
    assert impact["Ice dyes"] == (0, strong)
    assert impact["Other folder"] == (1, 0)                         # content 1 moves to the higher priority folder
    unsorted = impact.get("Unsorted", (0, 0))
    assert unsorted[0] - unsorted[1] == strong - 1      # only images whose assignment changes count
    ok(client.patch(f"/api/categories/{garment['id']}", json={"organizational": False}))
    assert "destination_impact" not in ok(client.post("/api/categories/preview",
                                                      json={"category_id": garment["id"], "draft": {}}))
    subset = ok(client.patch(f"/api/categories/{garment['id']}", json={"organizational": True}))
    assert subset["organizational"]
    sub = ok(client.post("/api/categories/preview", json={"category_id": garment["id"], "draft": {},
                                                           "content_ids": [1]}))
    assert sub["destination_impact"] == [{"rel_dir": "Ice dyes", "before": 0, "after": 1},
                                         {"rel_dir": "Other folder", "before": 1, "after": 0}]
