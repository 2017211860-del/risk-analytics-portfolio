"""Local accounts, sessions and append-only cohort snapshots for the offline demo."""
import hashlib
import json
import secrets
import time
from dataclasses import asdict

from domain import Application, CUTS, aggregate, check, decompose, load_batch

ROLES = ("admin", "analyst", "reviewer", "auditor")
LIFETIME = 8 * 3600
MAX_BYTES = 5 * 1024 * 1024
DDL = """
CREATE TABLE IF NOT EXISTS users(
    name TEXT PRIMARY KEY, salt BLOB NOT NULL, verifier BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(
    digest TEXT PRIMARY KEY, name TEXT NOT NULL REFERENCES users(name), expires INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS batches(
    id TEXT PRIMARY KEY, filename TEXT NOT NULL, creator TEXT NOT NULL,
    covered_until TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP, quality TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS snapshots(
    batch TEXT NOT NULL REFERENCES batches(id), cohort TEXT NOT NULL,
    cutoff TEXT NOT NULL, fingerprint TEXT NOT NULL, rows TEXT NOT NULL,
    PRIMARY KEY(batch,cohort));
CREATE TABLE IF NOT EXISTS alerts(
    batch TEXT PRIMARY KEY REFERENCES batches(id), delta REAL NOT NULL,
    created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS audit(
    id INTEGER PRIMARY KEY, actor TEXT NOT NULL, event TEXT NOT NULL,
    subject TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, payload TEXT);
CREATE TABLE IF NOT EXISTS validation(dataset TEXT PRIMARY KEY, owner TEXT);
"""


def init(db):
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(DDL)
    for table in ("batches", "snapshots", "audit"):
        for event in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS protect_{table}_{event}
                BEFORE {event} ON {table} BEGIN
                SELECT RAISE(ABORT, 'immutable record'); END""")


def log(db, actor, event, subject):
    db.execute("INSERT INTO audit(actor,event,subject) VALUES (?,?,?)", (actor, event, subject))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def derive(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1,
                          maxmem=64*1024*1024, dklen=32)


def create_users(db, passwords):
    check(set(passwords) == set(ROLES), "请为四个本地账号分别设置密码")
    check(all(10 <= len(p.strip()) <= 128 and len(p) <= 128 for p in passwords.values()),
          "密码长度应为 10 至 128 个字符")
    check(len(set(passwords.values())) == len(ROLES), "不同账号请使用不同的密码")
    for name, password in passwords.items():
        salt = secrets.token_bytes(16)
        db.execute("INSERT INTO users VALUES (?,?,?)", (name, salt, derive(password, salt)))


def sign_in(db, name, password):
    record = db.execute("SELECT salt,verifier FROM users WHERE name=?", (name,)).fetchone()
    if not record or not secrets.compare_digest(derive(password, record[0]), record[1]):
        return None
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    db.execute("DELETE FROM sessions WHERE expires<=?", (now,))
    db.execute("INSERT INTO sessions VALUES (?,?,?)", (sha(token.encode()), name, now+LIFETIME))
    log(db, name, "LOGIN", name)
    return token


def save_batch(db, raw, filename, covered_until, creator):
    """Called under a write transaction. Validate all rows before inserting a batch."""
    check(0 < len(raw) <= MAX_BYTES, "仅支持 5 MB 以内的非空 UTF-8 CSV")
    check(covered_until >= max(CUTS.values()), "还款记录须确认覆盖至 2026-10-01")
    key = sha(raw)
    if db.execute("SELECT 1 FROM batches WHERE id=?", (key,)).fetchone():
        return {"id": key, "duplicate": True}
    groups = load_batch(raw)
    metrics = {month: aggregate(rows) for month, rows in groups.items()}
    check(all(x["mature"] > 0 for x in metrics.values()), "每月须有成熟放款样本")
    check(all(x["mature"] == x["passed"] for x in metrics.values()), "存在未成熟放款样本")
    db.execute("""INSERT INTO batches(id,filename,creator,covered_until,quality)
                  VALUES (?,?,?,?,?)""", (key, filename, creator, covered_until, json.dumps(metrics)))
    for month, rows in groups.items():
        items = [asdict(r) for r in sorted(rows, key=lambda x: x.key)]
        payload = json.dumps(items, sort_keys=True, separators=(",", ":"))
        digest = sha((month + CUTS[month] + "FPD7_V1" + payload).encode())
        db.execute("INSERT INTO snapshots VALUES (?,?,?,?,?)",
                   (key, month, CUTS[month], digest, payload))
    v = decompose(groups["2026-01"], groups["2026-02"])
    if v["alert"]:
        db.execute("INSERT INTO alerts(batch,delta) VALUES (?,?)", (key, v["change"]))
    log(db, creator, "FREEZE_BATCH", key)
    return {"id": key, "duplicate": False}


def cohort(db, key, month):
    record = db.execute("SELECT fingerprint,rows FROM snapshots WHERE batch=? AND cohort=?",
                        (key, month)).fetchone()
    if not record:
        raise LookupError("找不到该批次的冻结快照")
    digest, payload = record
    if sha((month + CUTS[month] + "FPD7_V1" + payload).encode()) != digest:
        raise LookupError("快照指纹校验失败")
    return [Application(**row) for row in json.loads(payload)]


def batches(db):
    items = []
    for key, name, creator, covered, created, quality, delta in db.execute("""
        SELECT b.*, a.delta FROM batches b LEFT JOIN alerts a ON b.id=a.batch
        ORDER BY b.rowid DESC"""):
        counts = json.loads(quality)
        snapshots = db.execute("""SELECT cohort,cutoff,fingerprint FROM snapshots
                                WHERE batch=? AND cohort <= '2026-02' ORDER BY cohort""", (key,))
        items.append(dict(id=key, filename=name, creator=creator, created=created,
                          covered_until=covered, alert_delta=delta,
                          snapshots=[dict(month=m, as_of=t, hash=h, **counts[m])
                                     for m, t, h in snapshots]))
    return items
