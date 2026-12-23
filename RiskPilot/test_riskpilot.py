import csv
import io
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import app
from domain import (Application, RULES, aggregate, changed, cross_tab, decompose,
                    label_fpd7, load_batch, mine, replay)


class Tools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = app.SOURCE.read_bytes()
        cls.groups = load_batch(cls.raw)
        cls.dev = cls.groups["2026-02"]

    def test_counts(self):
        rows = sum(self.groups.values(), [])
        a = aggregate(rows)
        self.assertEqual((a["total"], a["passed"], a["mature"]), (4000, 2800, 2800))
        self.assertTrue(all(x.y is None for x in rows if not x.passed))

    def test_validation(self):
        table = list(csv.reader(io.StringIO(self.raw.decode())))
        row = next(x for x in table if x[8] == "REJECT")
        for col, value in [(6, ""), (11, "2026-01-01"), (8, "PASS")]:
            r = row.copy()
            r[col] = value
            with self.assertRaisesRegex(ValueError, "第 2 行"):
                load_batch((','.join(table[0])+'\n'+','.join(r)).encode())
        with self.assertRaisesRegex(ValueError, "重复"):
            load_batch(self.raw + self.raw.splitlines()[1])

    def test_boundary(self):
        r = dict(decision="PASS", due_on="2026-01-01", paid_on="2026-01-08")
        self.assertEqual(label_fpd7(r, date(2026, 1, 8)), 0)
        self.assertIsNone(label_fpd7(r, date(2026, 1, 7)))
        for paid in ("2026-01-09", ""):
            self.assertEqual(label_fpd7(dict(r, paid_on=paid), date(2026, 1, 8)), 1)

    def test_attribution(self):
        v = decompose(self.groups["2026-01"], self.dev)
        self.assertTrue(v["alert"])
        self.assertEqual(v["before"]["bad"], 21)
        self.assertEqual(v["after"]["bad"], 35)
        self.assertAlmostEqual(sum(c["mix"] for c in v["parts"]), .005)
        self.assertAlmostEqual(sum(c["within"] for c in v["parts"]), .015)
        t = cross_tab(self.dev, "B")
        self.assertEqual([(x["mature"], x["bad"]) for x in (t[3], t[5])], [(20, 6), (20, 5)])

    def test_search(self):
        result = mine(self.dev, 6500, 380)
        self.assertEqual(len(result), 17)
        self.assertEqual([x["name"] for x in result if x["eligible"]], ["S2"])
        self.assertFalse(any(x["eligible"] for x in mine(self.dev, 6900, 380)))
        for name, want in [("S1", (620, 27)), ("S2", (660, 24)), ("S3", (630, 21))]:
            p = replay(self.dev, name, 6500, 380)
            self.assertEqual((p["passed"], p["bad"]), want)
        self.assertEqual(len(changed(self.dev, ["S2", "S3"])), 70)

    def test_boundaries_and_whitelist(self):
        for score, hit in [(599, False), (600, True), (639, True), (640, False)]:
            self.assertEqual(RULES["S2"].matches(Application("x", "B", score, 4, None)), hit)
        with self.assertRaises(ValueError):
            changed(self.dev, ["paid_on"])


class API(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db = patch.object(app, "DB", Path(temp.name)/"test.sqlite3")
        db.start()
        self.addCleanup(db.stop)
        self.client = TestClient(app.app)
        self.addCleanup(self.client.close)
        self.passwords = {u: "test-only-"+u for u in app.storage.ROLES}
        setup = self.client.post("/api/auth/setup", json=self.passwords)
        self.assertEqual(setup.status_code, 200, setup.text)
        self.tokens = {}
        self.login("analyst")
        self.batch = self.client.get("/api/batches").json()["items"][0]["id"]
        self.run_data = self.client.post("/api/analyze", json={"batch_id": self.batch}).json()
        self.path = "/api/runs/" + self.run_data["id"]

    def login(self, user):
        if user not in self.tokens:
            result = self.client.post("/api/auth/login", json=dict(name=user, password=self.passwords[user]))
            self.tokens[user] = result.json()["token"]
        self.client.headers["Authorization"] = "Bearer " + self.tokens[user]

    def act(self, event, version, actor="reviewer", reason=""):
        self.login(actor)
        return self.client.post(self.path, json=dict(version=version, action=event, reason=reason))

    def test_visible_scope(self):
        self.assertEqual(self.run_data["choice"], "S2")
        self.assertEqual(len(self.run_data["trace"]), 8)
        self.assertNotIn("oot", self.run_data)
        self.assertNotIn("shadow", self.run_data)
        self.assertEqual(len(self.client.get(self.path+"/changes/S2").json()), 40)
        self.assertEqual(self.client.get(self.path+"/changes/paid_on").status_code, 422)
        self.assertEqual(self.client.post("/api/analyze", json={"batch_id":self.batch,"score":580}).status_code, 422)

    def test_lifecycle(self):
        self.assertEqual(self.act("observe", 1).status_code, 409)
        result = self.act("validate", 1, "analyst").json()
        self.assertEqual((result["oot"]["passed"], result["oot"]["bad"]), (655, 24))
        self.assertEqual(self.act("approve", 2, "analyst", "ok").status_code, 403)
        self.assertEqual(self.act("approve", 2).status_code, 422)
        self.assertEqual(self.act("approve", 2, reason="同意").json()["stage"], "SHADOW")
        self.assertEqual(self.act("approve", 2, reason="同意").status_code, 409)
        result = self.act("observe", 3).json()
        self.assertEqual(result["stage"], "RECHECK")
        self.assertEqual((result["shadow"]["passed"], result["shadow"]["bad"]), (660, 26))
        self.assertEqual(self.act("observe", 3).status_code, 409)
        self.assertEqual(self.client.get(self.path).json()["ticket"], result["ticket"])
        self.assertEqual(self.act("pause", 4).json()["stage"], "PAUSED")

    def test_no_reuse(self):
        self.assertEqual(self.act("validate", 1, "analyst").status_code, 200)
        other = self.client.post("/api/analyze", json={"batch_id":self.batch,"cap_bp":381}).json()
        self.path = "/api/runs/"+other["id"]
        self.assertEqual(self.act("validate", 1, "analyst").status_code, 409)

    def test_identity_and_logout(self):
        with TestClient(app.app) as anonymous:
            self.assertEqual(anonymous.get("/api/batches").status_code, 401)
            self.assertEqual(anonymous.post("/api/auth/login",
                                           json={"name":"admin","password":"wrong"}).status_code, 401)
            invalid = anonymous.post("/api/auth/setup", json={"analyst": 123456789})
            self.assertNotIn("123456789", invalid.text)
        self.assertEqual(self.client.post("/api/auth/setup", json=self.passwords).status_code, 409)
        self.assertEqual(self.client.post(self.path, json=dict(version=1, action="approve",
                                                              actor="reviewer")).status_code, 422)
        self.assertEqual(self.client.get("/api/audit").status_code, 403)
        self.assertEqual(self.client.post("/api/auth/logout").status_code, 200)
        self.assertEqual(self.client.get(self.path).status_code, 401)
        self.login("auditor")
        self.assertEqual(self.client.get("/api/audit").status_code, 200)
        self.assertEqual(self.client.post("/api/analyze", json=dict(batch_id=self.batch)).status_code, 403)
        self.assertEqual(self.act("validate", 1, "auditor").status_code, 403)

    def upload(self, data, day="2026-10-01"):
        return self.client.post("/api/batches", params=dict(filename="cases.csv", covered_until=day),
                                content=data, headers={"content-type":"text/csv"})

    def test_import_checks_and_freeze(self):
        import sqlite3
        raw = app.SOURCE.read_bytes()
        self.assertEqual(self.upload(raw).status_code, 403)
        self.login("admin")
        self.assertTrue(self.upload(raw).json()["duplicate"])
        self.assertEqual(self.upload(raw, "2026-09-01").status_code, 422)
        self.assertEqual(self.upload(raw + raw.splitlines()[1]).status_code, 422)
        batches = self.client.get("/api/batches").json()["items"]
        self.assertEqual(len(batches), 1)
        self.assertAlmostEqual(batches[0]["alert_delta"], .02)
        self.assertEqual([x["month"] for x in batches[0]["snapshots"]], ["2026-01","2026-02"])
        with self.assertRaises(sqlite3.IntegrityError), app.connection() as db:
            db.execute("DELETE FROM snapshots")
        self.assertEqual(self.client.get(self.path).status_code, 403)
        self.login("analyst")
        with patch.object(app, "SOURCE", Path("missing.csv")):
            self.assertEqual(len(self.client.get(self.path+"/changes/S2").json()), 40)
            self.assertEqual(self.act("validate", 1, "analyst").status_code, 200)

    def test_reordered_oot_blocked(self):
        self.assertEqual(self.act("validate", 1, "analyst").status_code, 200)
        self.login("admin")
        header, *rows = app.SOURCE.read_bytes().splitlines()
        batch = self.upload(b"\n".join([header, *reversed(rows)])).json()["id"]
        self.login("analyst")
        run = self.client.post("/api/analyze", json=dict(batch_id=batch)).json()
        self.path = "/api/runs/"+run["id"]
        self.assertEqual(self.act("validate", 1, "analyst").status_code, 409)

    def test_upgrade_from_previous_schema(self):
        import json
        import sqlite3
        with tempfile.TemporaryDirectory() as tmp, patch.object(app, "DB", Path(tmp)/"legacy.db"):
            old = sqlite3.connect(app.DB)
            try:
                old.execute("CREATE TABLE runs(id TEXT PRIMARY KEY, payload TEXT)")
                old.execute("CREATE TABLE validation(dataset TEXT PRIMARY KEY, owner TEXT)")
                saved = dict(self.run_data, version=2, stage="REVIEW")
                old.execute("INSERT INTO runs VALUES (?,?)", (saved["id"], json.dumps(saved)))
                old.execute("INSERT INTO validation VALUES (?,?)", (self.batch, saved["id"]))
                old.commit()
            finally:
                old.close()
            self.tokens.clear()
            self.assertEqual(self.client.post("/api/auth/setup", json=self.passwords).status_code, 200)
            self.login("analyst")
            reopened = self.client.post("/api/analyze", json={"batch_id":self.batch}).json()
            self.assertEqual(reopened, saved)
            other = self.client.post("/api/analyze", json={"batch_id":self.batch,"cap_bp":381}).json()
            self.path = "/api/runs/"+other["id"]
            self.assertEqual(self.act("validate", 1, "analyst").status_code, 409)

    def test_session_expiry(self):
        with patch.object(app.time, "time", return_value=4_100_000_000):
            self.assertEqual(self.client.get(self.path).status_code, 401)


if __name__ == "__main__":
    unittest.main()
