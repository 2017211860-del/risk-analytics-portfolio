from __future__ import annotations

import argparse
from collections import Counter, deque
import hashlib
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
CARD = ["card1", "card2", "card3", "card4", "card5", "card6"]
DEVICE = ["device_type", "id_17", "id_19", "id_20"]
NUMERIC = ["amount", "card1", "card2", "card3", "card5", "addr1", "addr2"]
CATEGORIES = ["product", "card4", "card6", "email", "device_type"]
RENAME = {
    "transaction_id": "id", "transaction_dt": "time", "transaction_amt": "amount",
    "is_fraud": "fraud", "product_cd": "product", "purchaser_email_domain": "email",
}


OFFICIAL = dict(TransactionID="id", TransactionDT="time", TransactionAmt="amount",
                isFraud="fraud", ProductCD="product", P_emaildomain="email", DeviceType="device_type")


def load(path, identity):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        columns = pq.ParquetFile(path).schema_arrow.names
        aliases = OFFICIAL | RENAME
        use = set(["id", "time", "fraud"] + NUMERIC + CATEGORIES + DEVICE)
        raw = pd.read_parquet(path, columns=[c for c in columns if aliases.get(c, c) in use]).rename(columns=aliases)
        if "id" not in raw:
            raw["id"] = np.arange(len(raw))
    else:
        names = OFFICIAL
        use = set(["id", "time", "fraud"] + NUMERIC + CATEGORIES)
        raw = pd.read_csv(path, usecols=lambda c: names.get(c, c) in use, low_memory=False).rename(columns=names)
        ids = pd.read_csv(identity, usecols=lambda c: names.get(c, c) in ["id", *DEVICE]).rename(columns=names)
        raw = raw.merge(ids, on="id", how="left", validate="one_to_one")
    needed = set(["id", "time", "fraud"] + NUMERIC + CATEGORIES + DEVICE)
    if missing := needed.difference(raw.columns):
        raise ValueError(f"Required columns missing: {sorted(missing)}")
    raw["fraud"] = pd.to_numeric(raw.fraud)
    if (raw.id.isna().any() or raw.id.duplicated().any() or not raw.fraud.isin([0, 1]).all()
            or not np.isfinite(raw[["time", "amount"]]).all().all()
            or (raw.amount < 0).any() or (raw.time < 0).any()):
        raise ValueError("Invalid ID, label, time or amount")
    raw = raw.sort_values(["time", "id"]).reset_index(drop=True)
    raw["day"] = raw.time.astype("int64") // 86400
    return raw


def proxy(raw, fields, available):
    # Missing components remain explicit. Entirely unavailable entities get no history.
    index = pd.MultiIndex.from_frame(raw[fields])
    codes = pd.factorize(index, sort=False)[0]
    codes[~np.asarray(available)] = -1
    return codes


def row_groups(entity):
    return pd.Series(np.arange(len(entity)))[entity >= 0].groupby(entity[entity >= 0], sort=False)


def history(raw):
    times = raw.time.to_numpy(dtype="int64")
    amount = raw.amount.to_numpy()
    cards = proxy(raw, CARD, raw.card1.notna())
    devices = proxy(raw, DEVICE, raw.device_type.notna() & raw[DEVICE[1:]].notna().any(axis=1))
    names = ["card_count_1h", "card_count_24h", "card_count_7d", "card_seconds_since_previous",
             "card_mean_amount_7d", "card_amount_ratio_7d", "device_count_24h", "device_distinct_cards_24h"]
    values = {name: np.full(len(raw), np.nan) for name in names}
    for name in names[:3] + names[6:]:
        values[name].fill(0)
    for _, indices in row_groups(cards):
        idx = indices.to_numpy()
        t = times[idx]
        end = np.searchsorted(t, t, side="left")
        for name, window in zip(names[:3], [3600, 86400, 604800]):
            start = np.searchsorted(t, t - window, side="left")
            values[name][idx] = end - start
        known = end > 0
        values[names[3]][idx[known]] = t[known] - t[end[known] - 1]
        sums = np.r_[0., np.cumsum(amount[idx])]
        count = end - start
        mean = np.divide(sums[end] - sums[start], count, out=np.full(len(idx), np.nan), where=count > 0)
        values[names[4]][idx] = mean
        values[names[5]][idx] = np.divide(amount[idx], mean, out=np.full(len(idx), np.nan), where=mean > 0)
    for _, indices in row_groups(devices):
        idx = indices.to_numpy()
        t = times[idx]
        card = cards[idx]
        active, counts = deque(), Counter()
        boundaries = np.r_[0, np.flatnonzero(np.diff(t)) + 1, len(t)]
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            while active and active[0][0] < t[left] - 86400:
                _, expired = active.popleft()
                if expired >= 0:
                    counts[expired] -= 1
                    if not counts[expired]:
                        del counts[expired]
            values[names[6]][idx[left:right]] = len(active)
            values[names[7]][idx[left:right]] = len(counts)
            for item in card[left:right]:
                active.append((t[left], item))
                if item >= 0:
                    counts[item] += 1
    return pd.DataFrame(values, dtype="float32")


def fit_matrices(raw, train):
    base = raw[NUMERIC].astype("float32")
    base["device_present"] = raw.device_type.notna().astype("float32")
    mappings = {}
    for name in CATEGORIES:
        counts = raw.loc[train, name].value_counts() / (train.sum())
        mappings[name] = counts.to_dict()
        base[f"{name}_frequency"] = raw[name].map(counts).fillna(0).astype("float32")
    temporal = history(raw)
    return base, temporal, mappings


def rules(temporal, train):
    definitions = {
        "card_count_1h": .99, "card_count_24h": .99,
        "card_amount_ratio_7d": .98, "device_distinct_cards_24h": .99,
    }
    thresholds = {}
    for name, quantile in definitions.items():
        observed = temporal.loc[train, name].dropna()
        thresholds[name] = float(observed.quantile(quantile)) if len(observed) else float("inf")
    votes = [temporal[name].gt(threshold).to_numpy() for name, threshold in thresholds.items()]
    return np.sum(votes, axis=0), thresholds


def review_mask(part, scores, capacity, tiebreak=None):
    frame = part[["id", "day"]].copy()
    frame["priority"] = scores
    frame["tie"] = 0 if tiebreak is None else tiebreak
    ranked = frame.sort_values(["day", "priority", "tie", "id"], ascending=[True, False, False, True])
    groups = ranked.groupby("day", sort=False)
    limit = np.floor(groups.id.transform("size") * capacity).astype(int)
    picked = ranked.index[groups.cumcount() < limit]
    return part.index.isin(picked)


def review_metrics(part, selected):
    y = part.fraud.to_numpy(dtype=bool)
    a = part.amount.to_numpy()
    caught = y & selected
    total_fraud_amount = a[y].sum()
    return dict(reviewed=int(selected.sum()), fraud_reviewed=int(caught.sum()),
                review_rate=selected.mean(), precision=caught.sum() / max(1, selected.sum()),
                recall=caught.sum() / max(1, y.sum()), amount_coverage=a[caught].sum() / max(1e-12, total_fraud_amount),
                amount_reviewed=float(a[caught].sum()), amount_total=float(total_fraud_amount))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transactions", type=Path, default=ROOT / "data/ieee.parquet")
    parser.add_argument("--identity", type=Path, default=ROOT / "data/train_identity.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    raw = load(args.transactions, args.identity)
    days = raw.day.unique()
    if len(days) < 10:
        raise ValueError("At least ten observed days are required")
    cut1, cut2 = days[int(len(days) * .6)], days[int(len(days) * .8)]
    train = raw.day < cut1
    valid = (raw.day >= cut1) & (raw.day < cut2)
    oot = raw.day >= cut2
    split = {"train": train, "validation": valid, "oot": oot}
    summary = pd.DataFrame([
        dict(split=name, rows=int(mask.sum()), frauds=int(raw.loc[mask, "fraud"].sum()),
             fraud_rate=raw.loc[mask, "fraud"].mean(), first_day=raw.loc[mask, "day"].min(),
             last_day=raw.loc[mask, "day"].max()) for name, mask in split.items()
    ])
    summary.to_csv(out / "splits.csv", index=False)
    if any(raw.loc[mask, "fraud"].nunique() != 2 for mask in split.values()):
        raise ValueError("Every time split must contain both labels")
    base, temporal, mappings = fit_matrices(raw, train)
    full = pd.concat([base, temporal], axis=1)
    y = raw.fraud
    scores, trained = {}, {}
    for name, matrix in {"snapshot": base, "behavior": full}.items():
        model = XGBClassifier(n_estimators=600, max_depth=5, learning_rate=.06, subsample=.9,
                              colsample_bytree=.9, random_state=42, n_jobs=4, tree_method="hist",
                              eval_metric="aucpr", early_stopping_rounds=35)
        model.fit(matrix.loc[train], y[train], eval_set=[(matrix.loc[valid], y[valid])], verbose=False)
        print(f"{name}: fitted {model.best_iteration + 1} boosting rounds", flush=True)
        trained[name] = model
        scores[name] = model.predict_proba(matrix)[:, 1]
        pd.Series(model.feature_importances_, index=matrix.columns, name="gain_importance").sort_values(
            ascending=False).to_csv(out / f"{name}_importance.csv")
        model.save_model(out / f"{name}.ubj")
    votes, thresholds = rules(temporal, train)
    joblib.dump({"category_frequencies": mappings, "rule_thresholds": thresholds,
                 "feature_names": {"snapshot": list(base), "behavior": list(full)}}, out / "preprocessing.joblib")
    ap, reviews = [], []
    plt.figure(figsize=(7.2, 4.3))
    for name, mask in {"validation": valid, "oot": oot}.items():
        part = raw.loc[mask]
        amount = part.amount.to_numpy()
        for key, score in scores.items():
            ap.append(dict(split=name, model=key, average_precision=average_precision_score(part.fraud, score[mask]),
                           roc_auc=roc_auc_score(part.fraud, score[mask]), rounds=trained[key].best_iteration + 1))
            if name == "oot":
                precision, recall, _ = precision_recall_curve(part.fraud, score[mask])
                plt.plot(recall, precision, label=key)
        if name == "oot":
            plt.axhline(part.fraud.mean(), color="gray", linestyle=":", label="fraud prevalence")
        rankings = {"rules": (votes[mask], amount), "snapshot": (scores["snapshot"][mask], None),
                    "behavior": (scores["behavior"][mask], None),
                    "rules_plus_model": (votes[mask], scores["behavior"][mask])}
        for capacity in (.005, .01, .02):
            for key, (priority, tie) in rankings.items():
                picked = review_mask(part, priority, capacity, tie)
                reviews.append(dict(split=name, capacity=capacity, strategy=key, **review_metrics(part, picked)))
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Out-of-time precision-recall")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "oot_pr.png", dpi=160)
    plt.close()
    pd.DataFrame(ap).to_csv(out / "model_metrics.csv", index=False)
    pd.DataFrame(reviews).to_csv(out / "review_metrics.csv", index=False)
    export = raw.loc[oot, ["id", "time", "day", "amount", "fraud"]].assign(
        snapshot_score=scores["snapshot"][oot], behavior_score=scores["behavior"][oot], rule_votes=votes[oot])
    export.to_csv(out / "oot_predictions.csv.gz", index=False)
    pd.Series(thresholds, name="threshold").to_csv(out / "rule_thresholds.csv")
    pd.DataFrame([{"column": name, "missing_rate": raw[name].isna().mean()} for name in
                  list(dict.fromkeys(NUMERIC + CATEGORIES + DEVICE))]).to_csv(out / "missingness.csv", index=False)
    source_files = [args.transactions] + ([args.identity] if args.transactions.suffix != ".parquet" else [])
    lines = []
    for path in source_files:
        with path.open("rb") as file:
            lines.append(f"{hashlib.file_digest(file, 'sha256').hexdigest()}  {path.name}")
    (out / "input_sha256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

