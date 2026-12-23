"""RiskPilot synthetic fixture generator and independent acceptance baseline (stdlib only)."""
import argparse
import csv
import hashlib
import json
import random
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "applications.csv"
FIELDS = ("app_id", "customer_id", "product", "applied_on", "channel", "score",
          "orgs_30d", "policy", "decision", "funded_on", "due_on", "paid_on")
# Per channel, (volume, FPD7 count) for each cell in the order below.
CELLS = [(600, 619, 4, 7), (600, 619, 0, 3), (620, 639, 4, 7),
         (620, 639, 0, 3), (640, 779, 4, 7), (640, 779, 0, 3)]
A = [(15, 1), (25, 0), (30, 1), (80, 1), (50, 1), (200, 4)]
PLAN = {
    1: ([(20, 1), (30, 1), (40, 1), (100, 2), (60, 1), (250, 4)],
        [(12, 2), (18, 1), (18, 2), (42, 1), (20, 1), (90, 4)]),
    2: (A, [(20, 6), (20, 1), (20, 5), (60, 3), (30, 3), (150, 9)]),
    5: (A, [(22, 5), (18, 1), (23, 5), (57, 3), (30, 3), (150, 9)]),
    8: (A, [(20, 6), (20, 1), (20, 4), (60, 3), (30, 3), (150, 11)])
}
CUTS = {"2026-01": "2026-04-01", "2026-02": "2026-04-01",
        "2026-05": "2026-07-01", "2026-08": "2026-10-01"}


def generate():
    rng = random.Random(1218)
    sequence = 0
    with CSV.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        for month, channels in PLAN.items():
            cases = []
            for ch, counts in zip("AB", channels):
                for (lo, hi, qlo, qhi), (n, bad) in zip(CELLS, counts):
                    for j in range(n):
                        cases.append((ch, rng.randint(lo, hi), rng.randint(qlo, qhi), j < bad))
                for _ in range(150):
                    cases.append((ch, rng.randint(500, 599), rng.randint(0, 7), None))
            rng.shuffle(cases)
            for ch, score, orgs, bad in cases:
                sequence += 1
                t = date(2026, month, rng.randint(1, 20))
                due = t + timedelta(days=30)
                paid = due + timedelta(days=rng.randint(8, 11) if bad else rng.randint(-3, 6))
                loan = ["PASS", t, due, paid] if bad is not None else ["REJECT", "", "", ""]
                writer.writerow([f"A{sequence:05}", f"U{sequence:05}", "CASH_NEW", t,
                                 ch, score, orgs, "V0", *loan])


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load():
    out = {m: [] for m in CUTS}
    ids, users = set(), set()
    with CSV.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(tuple(reader.fieldnames or []) == FIELDS, "unexpected schema")
        for r in reader:
            key = r["app_id"]
            require(key and key not in ids and r["customer_id"] and r["customer_id"] not in users, key)
            ids.add(key)
            users.add(r["customer_id"])
            t = date.fromisoformat(r["applied_on"])
            month = t.isoformat()[:7]
            require(r["channel"] in ("A", "B") and r["policy"] == "V0"
                    and r["product"] == "CASH_NEW", key)
            score, orgs = int(r["score"]), int(r["orgs_30d"])
            require(300 <= score <= 900 and 0 <= orgs <= 99, key)
            passed = score >= 600
            require(r["decision"] == ("PASS" if passed else "REJECT"), key)
            y = None
            if passed:
                due = date.fromisoformat(r["due_on"])
                end = due + timedelta(days=7)
                require(t == date.fromisoformat(r["funded_on"]) < due and
                        end <= date.fromisoformat(CUTS[month]), key)
                y = int(not r["paid_on"] or date.fromisoformat(r["paid_on"]) > end)
            else:
                require(not any(r[x] for x in ("funded_on", "due_on", "paid_on")), key)
            out[month].append((r["channel"], score, orgs, y))
    return out


def evaluate(rows):
    accepted = [r for r in rows if r[3] is not None]
    total_bad = sum(r[3] for r in accepted)
    rules = {
        "V0": lambda c, s, q: False,
        "S1": lambda c, s, q: s < 620,
        "S2": lambda c, s, q: c == "B" and s < 640 and q >= 4,
        "S3": lambda c, s, q: c == "B" and q >= 4,
    }
    results = {}
    for name, block in rules.items():
        kept = [r for r in accepted if not block(*r[:3])]
        n, bad = len(kept), sum(r[3] for r in kept)
        results[name] = dict(passed=n, bad=bad, pass_pct=round(100*n/len(rows), 4),
                             fpd7_pct=round(100*bad/n, 4), removed=len(accepted)-n,
                             removed_bad=total_bad-bad,
                             meets_target=(n*100 >= len(rows)*65 and bad*1000 <= n*38))
    groups = {}
    for c in ("A", "B"):
        part = [r for r in accepted if r[0] == c]
        groups[c] = {"n": len(part), "bad": sum(r[3] for r in part)}
    return {"channel": groups, "policies": results}


def run():
    rows = load()
    report = {k: evaluate(v) for k, v in rows.items()}
    expected = {"2026-01": (21, 670, 17), "2026-02": (35, 660, 24),
                "2026-05": (34, 655, 24), "2026-08": (36, 660, 26)}
    for m, (base_bad, n, bad) in expected.items():
        p = report[m]["policies"]
        require(len(rows[m]) == 1000 and p["V0"]["passed"] == 700 and
                p["V0"]["bad"] == base_bad and p["S2"]["passed"] == n
                and p["S2"]["bad"] == bad, m)
    jan, feb = report["2026-01"]["channel"], report["2026-02"]["channel"]
    mix = within = 0
    for c in jan:
        x, y = jan[c], feb[c]
        r0, r1 = x["bad"]/x["n"], y["bad"]/y["n"]
        mix += (y["n"]-x["n"])/700*r0
        within += y["n"]/700*(r1-r0)
    require(abs(mix-.005) < 1e-10 and abs(within-.015) < 1e-10, "attribution")
    for month in ("2026-02", "2026-05", "2026-08"):
        feasible = [k for k, v in report[month]["policies"].items() if v["meets_target"]]
        require(feasible == ([] if month == "2026-08" else ["S2"]), month)
    return {"sha256": hashlib.sha256(CSV.read_bytes()).hexdigest(),
            "attribution_pp": {"mix": round(mix*100, 4), "within": round(within*100, 4)},
            "cohorts": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="create missing demo CSV only")
    args = parser.parse_args()
    if args.generate:
        generate()
    print(json.dumps(run(), indent=2, ensure_ascii=False))
