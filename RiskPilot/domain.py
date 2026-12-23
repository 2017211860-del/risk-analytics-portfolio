"""Pure risk tools. The reference program is deliberately not a dependency."""
import csv
import hashlib
import io
import json
from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction
from itertools import product

COLUMNS = ("app_id customer_id product applied_on channel score orgs_30d policy "
           "decision funded_on due_on paid_on").split()
CUTS = {"2026-01": "2026-04-01", "2026-02": "2026-04-01",
        "2026-05": "2026-07-01", "2026-08": "2026-10-01"}


@dataclass(frozen=True)
class Application:
    key: str
    channel: str
    score: int
    orgs: int
    y: int | None

    @property
    def passed(self):
        return self.score >= 600


def label_fpd7(row, as_of):
    if row["decision"] == "REJECT":
        return None
    end = date.fromisoformat(row["due_on"]) + timedelta(days=7)
    if end > as_of:
        return None
    return int(not row["paid_on"] or date.fromisoformat(row["paid_on"]) > end)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load_batch(raw):
    """Validate before exposing cohorts. No raw payment date enters the rule engine."""
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    check(reader.fieldnames == COLUMNS, "表头不符合演示数据合同")
    groups = {m: [] for m in CUTS}
    ids, users = set(), set()
    for i, r in enumerate(reader, 2):
        try:
            check(None not in r and None not in r.values(), "列数不符")
            key, user = r["app_id"], r["customer_id"]
            check(key.strip() and key not in ids, "app_id 为空或重复")
            check(user.strip() and user not in users, "customer_id 为空或重复")
            ids.add(key)
            users.add(user)
            check(r["product"] == "CASH_NEW" and r["policy"] == "V0", "产品或基线错误")
            check(r["channel"] in ("A", "B"), "channel 非法")
            t = date.fromisoformat(r["applied_on"])
            month = t.isoformat()[:7]
            check(month in CUTS, "申请月不在演示窗口")
            for field in ("score", "orgs_30d"):
                check(r[field].isascii() and r[field].isdecimal() and len(r[field]) <= 3,
                      f"{field} 需填写非负整数")
            score, orgs = int(r["score"]), int(r["orgs_30d"])
            check(300 <= score <= 900, "score 超界")
            check(orgs <= 99, "orgs_30d 超界")
            check(r["decision"] == ("PASS" if score >= 600 else "REJECT"), "V0 不一致")
            if score >= 600:
                check(r["funded_on"] == t.isoformat(), "放款日错误")
                check(date.fromisoformat(r["due_on"]) == t + timedelta(days=30), "应还日错误")
                check(not r["paid_on"] or date.fromisoformat(r["paid_on"]) >= t, "还款早于放款")
            else:
                check(not any(r[k] for k in COLUMNS[-3:]), "拒绝件含还款或放款日期")
            y = label_fpd7(r, date.fromisoformat(CUTS[month]))
            groups[month].append(Application(key, r["channel"], score, orgs, y))
        except ValueError as err:
            raise ValueError(f"第 {i} 行 · {err}") from err
    check(all(groups.values()), "缺少演示月份")
    return groups


def aggregate(rows):
    n = len(rows)
    passed = sum(x.passed for x in rows)
    mature = sum(x.y is not None for x in rows)
    bad = sum(x.y == 1 for x in rows)
    return dict(total=n, passed=passed, mature=mature, bad=bad,
                pass_rate=passed / n if n else None, risk=bad / mature if mature else None)


def decompose(base, current):
    before, after = aggregate(base), aggregate(current)
    n, m = before["mature"], after["mature"]
    check(n and m, "无成熟样本")
    parts = []
    total = Fraction()
    for channel in ("A", "B"):
        a, b = [aggregate([r for r in period if r.channel == channel])
                for period in (base, current)]
        x, y = a["mature"], b["mature"]
        delta = Fraction(b["bad"], m) - Fraction(a["bad"], n)
        mix = within = other = Fraction()
        if x and y:
            mix = (Fraction(y, m) - Fraction(x, n)) * Fraction(a["bad"], x)
            within = delta - mix
        else:
            other = delta
        total += mix + within + other
        parts.append(dict(channel=channel, before=a, after=b, mix=float(mix),
                          within=float(within), other=float(other), small=min(x, y) < 20))
    check(total == Fraction(after["bad"], m) - Fraction(before["bad"], n), "归因不守恒")
    return dict(before=before, after=after, parts=parts, change=float(total),
                alert=min(n, m) >= 200 and total >= Fraction(1, 100))


@dataclass(frozen=True)
class Rule:
    channel: str | None
    score_lt: int | None
    orgs_gte: int | None

    def matches(self, r):
        return (r.passed and (not self.channel or self.channel == r.channel)
                and (not self.score_lt or r.score < self.score_lt)
                and (not self.orgs_gte or r.orgs >= self.orgs_gte))

    @property
    def title(self):
        parts = []
        if self.channel:
            parts.append(f"渠道 {self.channel}")
        if self.score_lt:
            parts.append(f"评分 < {self.score_lt}")
        if self.orgs_gte:
            parts.append(f"机构数 ≥ {self.orgs_gte}")
        return " 且 ".join(parts)


ALIASES = {Rule(None, 620, None): "S1", Rule("B", 640, 4): "S2", Rule("B", None, 4): "S3"}
RULES = {}
for values in product((None, "A", "B"), (None, 620, 640), (None, 4)):
    if any(values):
        rule = Rule(*values)
        RULES[ALIASES.get(rule, f"R{len(RULES)+1:02}")] = rule


def changed(rows, names):
    check(bool(names) and all(name in RULES for name in names), "不支持的策略")
    return [r for r in rows if any(RULES[name].matches(r) for name in names)]


def replay(rows, name, floor_bp, cap_bp):
    """Thresholds are integer basis points, never compared to rounded display values."""
    base = aggregate(rows)
    check(base["mature"] == base["passed"] > 0, "V0 样本未全部成熟")
    hits = changed(rows, [name])
    cnt, bad = len(hits), sum(x.y for x in hits)
    passed = base["passed"] - cnt
    kept_bad = base["bad"] - bad
    lift = bad * base["mature"] / (cnt * base["bad"]) if cnt and base["bad"] else None
    reasons = []
    if passed * 10000 < len(rows) * floor_bp:
        reasons.append("通过率不足")
    if not passed or kept_bad * 10000 > passed * cap_bp:
        reasons.append("风险超限" if passed else "无保留样本")
    meets = not reasons
    if cnt < 20:
        reasons.append("命中不足 20 笔")
    if lift is None or lift < 1.5:
        reasons.append("Lift 不足")
    digest = hashlib.sha256(json.dumps(sorted(x.key for x in hits)).encode()).hexdigest()
    return dict(name=name, title=RULES[name].title, passed=passed, bad=kept_bad,
                pass_rate=passed/len(rows), risk=kept_bad/passed if passed else None,
                removed=cnt, removed_bad=bad, lift=lift, reasons=reasons,
                meets=meets, eligible=not reasons, hit_hash=digest)


def mine(rows, floor_bp, cap_bp):
    choices = [replay(rows, name, floor_bp, cap_bp) for name in RULES]
    return sorted(choices, key=lambda v: (not v["eligible"], -v["passed"], v["bad"],
                                         v["title"].count("且"), v["name"]))


def cross_tab(rows, channel):
    return [dict(band=f"{lo}–{hi}", orgs="≥ 4" if high else "0–3",
                 **aggregate([r for r in rows if r.channel == channel and
                              lo <= r.score <= hi and (r.orgs >= 4) == high]))
            for lo, hi in ((300, 599), (600, 619), (620, 639), (640, 900))
            for high in (False, True)]
