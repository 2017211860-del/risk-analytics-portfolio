"""Local synthetic-data demo. Never bind this demo to a public network."""
import csv
import hashlib
import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

import storage
from domain import RULES, changed, replay
from storage import cohort
from workflow import analyze

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data" / "demo.sqlite3"
SOURCE = ROOT / "applications.csv"
DEMO_SHA256 = "01131aa5dde64001f4b39838d763e268d633c27470fdec9e82378da3e8290226"
app = FastAPI(title="RiskPilot · 本地模拟")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    # Avoid sending the supplied credentials or request body back to the browser.
    return JSONResponse({"detail": "输入格式有误，请检查必填字段与取值范围。"}, status_code=422)


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Target(Payload):
    batch_id: str = Field(pattern="^[0-9a-f]{64}$")
    floor_bp: int = Field(default=6500, ge=0, le=10000)
    cap_bp: int = Field(default=380, ge=0, le=10000)


class Action(Payload):
    version: int
    action: Literal["validate", "approve", "return", "observe", "pause"]
    reason: str = Field(default="", max_length=300)


@contextmanager
def connection():
    DB.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(DB, timeout=10)
    try:
        with db:
            storage.init(db)
            yield db
    except LookupError as exc:
        raise HTTPException(409, str(exc)) from exc
    finally:
        db.close()


class Login(Payload):
    name: str
    password: str = Field(max_length=128)


bearer = HTTPBearer(auto_error=False)


def identity(token: HTTPAuthorizationCredentials = Depends(bearer)):
    ensure(token, "请先登录", 401)
    with connection() as db:
        row = db.execute("SELECT name FROM sessions WHERE digest=? AND expires>?",
                         (storage.sha(token.credentials.encode()), int(time.time()))).fetchone()
    ensure(row, "登录已失效，请重新登录", 401)
    return row[0]


def read_access(user=Depends(identity)):
    ensure(user != "admin", "数据管理员不能操作策略实验", 403)
    return user


def snapshot(db, raw, filename, covered_until):
    try:
        return storage.save_batch(db, raw, filename, covered_until, "admin")
    except (ValueError, csv.Error) as exc:
        raise HTTPException(422, str(exc)) from exc


def get(db, key):
    row = db.execute("SELECT payload FROM runs WHERE id=?", (key,)).fetchone()
    if not row:
        raise HTTPException(404, "未找到实验")
    return json.loads(row[0])


def ensure(valid, msg, code=409):
    if not valid:
        raise HTTPException(code, msg)


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/console.js")
def console_script():
    return FileResponse(ROOT / "console.js", media_type="text/javascript",
                        headers={"Cache-Control": "no-store"})


@app.get("/api/auth/status")
def status():
    with connection() as db:
        return {"configured": bool(db.execute("SELECT 1 FROM users").fetchone())}


@app.post("/api/auth/setup")
def setup(passwords: dict[str, str]):
    with connection() as db:
        db.execute("BEGIN IMMEDIATE")
        ensure(not db.execute("SELECT 1 FROM users").fetchone(), "账号已初始化")
        try:
            storage.create_users(db, passwords)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if SOURCE.is_file() and SOURCE.stat().st_size <= storage.MAX_BYTES:
            raw = SOURCE.read_bytes()
            # Only the known synthetic fixture has a predeclared observation window.
            if storage.sha(raw) == DEMO_SHA256:
                snapshot(db, raw, SOURCE.name, "2026-10-01")
    return {"configured": True}


@app.post("/api/auth/login")
def login(body: Login):
    with connection() as db:
        token = storage.sign_in(db, body.name, body.password)
        ensure(token, "账号或密码错误", 401)
        return {"token": token, "name": body.name}


@app.post("/api/auth/logout")
def logout(token=Depends(bearer), user=Depends(identity)):
    with connection() as db:
        db.execute("DELETE FROM sessions WHERE digest=?", (storage.sha(token.credentials.encode()),))
        storage.log(db, user, "LOGOUT", user)
    return {"ok": True}


@app.get("/api/batches")
def list_batches(user=Depends(identity)):
    with connection() as db:
        return {"name": user, "items": storage.batches(db)}


@app.post("/api/batches")
async def upload(request: Request, filename: str, covered_until: date, user=Depends(identity)):
    ensure(user == "admin", "仅数据管理员可以导入", 403)
    ensure(filename.lower().endswith(".csv") and len(filename) <= 150, "请选择 CSV 文件", 422)
    raw = bytearray()
    async for chunk in request.stream():
        ensure(len(raw)+len(chunk) <= storage.MAX_BYTES, "文件超过 5 MB", 413)
        raw.extend(chunk)
    with connection() as db:
        db.execute("BEGIN IMMEDIATE")
        return snapshot(db, bytes(raw), filename, covered_until.isoformat())


@app.get("/api/audit")
def audit(user=Depends(identity)):
    ensure(user == "auditor", "仅审计员可读取操作日志", 403)
    with connection() as db:
        return [dict(actor=a, event=e, subject=s, created=t) for a, e, s, t in
                db.execute("SELECT actor,event,subject,created FROM audit ORDER BY id DESC LIMIT 100")]


@app.get("/api/runs")
def list_runs(batch_id: str, user=Depends(read_access)):
    with connection() as db:
        return [dict(id=k, **{f: v[f] for f in ("floor_bp","cap_bp","stage","version")})
                for k, payload in db.execute("SELECT id,payload FROM runs ORDER BY rowid DESC")
                if (v := json.loads(payload))["dataset"] == batch_id]


@app.get("/api/runs/{key}")
def read_run(key: str, user=Depends(read_access)):
    with connection() as db:
        return get(db, key)


@app.post("/api/analyze")
def start(target: Target, user=Depends(identity)):
    ensure(user == "analyst", "仅分析师可发起实验", 403)
    digest = target.batch_id
    params = target.model_dump(exclude={"batch_id"})
    # Version the demo calculation alongside inputs to isolate stale cached results.
    plan = json.dumps([digest, params, "offline-v1"], sort_keys=True)
    key = hashlib.sha256(plan.encode()).hexdigest()
    with connection() as db:
        if not db.execute("SELECT 1 FROM runs WHERE id=?", (key,)).fetchone():
            data = analyze(cohort(db, digest, "2026-01"), cohort(db, digest, "2026-02"), **params)
            data.update(id=key, dataset=digest, stage="DEV", version=1, history=[])
            if db.execute("INSERT OR IGNORE INTO runs VALUES (?,?)", (key, json.dumps(data))).rowcount:
                storage.log(db, user, "ANALYZE", key)
        return get(db, key)


@app.get("/api/runs/{key}/changes/{name}")
def changes(key: str, name: str, user=Depends(read_access)):
    with connection() as db:
        obj = get(db, key)
        rows = cohort(db, obj["dataset"], "2026-02")
    ensure(name in RULES, "策略不在白名单内", 422)
    return [dict(id=r.key, channel=r.channel, score=r.score, orgs=r.orgs, y=r.y)
            for r in changed(rows, [name])]


@app.post("/api/runs/{key}")
def advance(key: str, action: Action, user=Depends(read_access)):
    with connection() as db:
        db.execute("BEGIN IMMEDIATE")
        obj = get(db, key)
        digest = obj["dataset"]
        ensure(obj["version"] == action.version, "版本已过期，请重新运行分析")
        stage, event = obj["stage"], action.action
        role = "analyst" if event == "validate" else "reviewer"
        ensure(user == role, "当前账号无权执行该操作", 403)
        ensure(obj["choice"] is not None, "无达标策略")
        args = (obj["choice"], obj["floor_bp"], obj["cap_bp"])
        if event == "validate":
            ensure(stage == "DEV", "当前不可冻结")
            may = cohort(db, digest, "2026-05")
            fingerprint = db.execute("SELECT fingerprint FROM snapshots WHERE batch=? AND cohort='2026-05'",
                                     (digest,)).fetchone()[0]
            used = db.execute("""SELECT owner FROM validation
                                 WHERE dataset=? OR dataset IN
                                 (SELECT batch FROM snapshots WHERE fingerprint=?)""",
                              (fingerprint, fingerprint)).fetchone()
            ensure(not used, "本批 5 月数据已用于另一版验证，请使用未查看过的新批次")
            db.execute("INSERT INTO validation VALUES (?,?)", (fingerprint, key))
            obj["oot"] = replay(may, *args)
            obj["submitter"] = user
            obj["stage"] = "REVIEW" if obj["oot"]["meets"] else "FAILED"
        elif event in ("approve", "return"):
            ensure(stage == "REVIEW", "当前不可评审")
            ensure(obj.get("submitter", "analyst") != user, "禁止自审", 403)
            ensure(action.reason.strip(), "请填写评审意见", 422)
            obj["stage"] = "SHADOW" if event == "approve" else "RETURNED"
        elif event == "observe":
            ensure(stage == "SHADOW", "未启动影子对照")
            obj["shadow"] = replay(cohort(db, digest, "2026-08"), *args)
            obj["stage"] = "OBSERVED" if obj["shadow"]["meets"] else "RECHECK"
            if obj["stage"] == "RECHECK":
                obj["ticket"] = "RP-08-" + key[:8]
        elif event == "pause":
            ensure(stage in ("OBSERVED", "RECHECK"), "未完成观察")
            obj["stage"] = "PAUSED"
        obj["version"] += 1
        obj["history"].append(dict(actor=user, **action.model_dump()))
        storage.log(db, user, event.upper(), key)
        db.execute("UPDATE runs SET payload=? WHERE id=?", (json.dumps(obj), key))
        return obj


if __name__ == "__main__":
    import sys
    import threading
    import webbrowser

    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8765))

    def open_when_ready():
        for _ in range(150):
            if server.started:
                webbrowser.open("http://127.0.0.1:8765/")
                return
            time.sleep(.1)

    if "--open" in sys.argv:
        threading.Thread(target=open_when_ready, daemon=True).start()
    server.run()
