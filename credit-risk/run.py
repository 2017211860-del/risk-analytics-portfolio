import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"


def risk_metrics(y, score):
    fpr, tpr, _ = roc_curve(y, score)
    return {"auc": roc_auc_score(y, score), "ks": max(tpr - fpr)}


def woe_features(train, valid, test, y, supervised=False):
    matrices = [pd.DataFrame(index=x.index) for x in (train, valid, test)]
    diagnostics, bins = [], []
    for name, values in train.items():
        if values.nunique() < 2:
            continue
        if pd.api.types.is_numeric_dtype(values):
            observed = values.notna()
            if supervised:
                tree = DecisionTreeClassifier(max_leaf_nodes=6, min_samples_leaf=.05, random_state=42)
                tree.fit(values[observed].to_frame(), y[observed])
                edges = sorted(tree.tree_.threshold[tree.tree_.feature >= 0])
            else:
                edges = sorted(set(values.quantile(np.arange(.1, 1, .1)))) 
            def bucket(x):
                return pd.cut(x, [-np.inf, *edges, np.inf], precision=8).astype(str).where(x.notna(), "(missing)")
        else:
            common = values.value_counts()
            common = common[common >= max(20, len(values) * .01)].index
            def bucket(x):
                return x.fillna("(missing)").where(x.isin(common) | x.isna(), "(other)")
        groups = [bucket(x[name]) for x in (train, valid, test)]
        table = pd.crosstab(groups[0], y).reindex(columns=[0, 1], fill_value=0)
        good = (table[0] + .5) / (table[0] + .5).sum()
        bad = (table[1] + .5) / (table[1] + .5).sum()
        woe = np.log(bad / good)
        iv = ((bad - good) * woe).sum()
        counts = pd.concat([g.value_counts() for g in groups[:2]], axis=1).fillna(0) + .5
        p, q = (counts / counts.sum()).to_numpy().T
        psi = ((q - p) * np.log(q / p)).sum()
        diagnostics.append({"feature": name, "iv": iv, "psi": psi})
        for maps, group in zip(matrices, groups):
            maps[name] = group.map(woe).fillna(0)
        bins.extend({"feature": name, "bin": key, "woe": value} for key, value in woe.items())
    audit = pd.DataFrame(diagnostics).sort_values("iv", ascending=False)
    selected = []
    corr = matrices[0].corr(method="spearman").abs()
    for row in audit.itertuples():
        if row.iv >= .005 and row.psi < .25 and not (corr.loc[row.feature, selected] > .90).any():
            selected.append(row.feature)
    if not selected:
        raise ValueError("No features passed IV, PSI and correlation screening")
    audit["selected"] = audit.feature.isin(selected)
    return [x[selected] for x in matrices], audit, pd.DataFrame(bins)


def behavior():
    from sklearn.neighbors import NearestNeighbors
    from sklearn.model_selection import train_test_split
    from sklearn.svm import LinearSVC
    from xgboost import XGBClassifier

    with ZipFile(DATA / "uci.zip") as archive:
        with archive.open(next(n for n in archive.namelist() if n.endswith(".xls"))) as file:
            raw = pd.read_excel(file, header=1)
    y = raw.pop("default payment next month").astype(int)
    raw = raw.drop(columns=["ID", "SEX", "AGE", "MARRIAGE", "EDUCATION"])
    amounts = raw.filter(regex=r"^PAY_AMT")
    bills = raw.filter(regex=r"^BILL_AMT")
    status = raw.filter(regex=r"^PAY_\d")
    features = raw.assign(
        late_months=status.gt(0).sum(axis=1),
        worst_delay=status.max(axis=1),
        payment_change=amounts.iloc[:, 0] - amounts.iloc[:, -1],
        bill_utilization=bills.mean(axis=1) / raw.LIMIT_BAL.replace(0, np.nan),
        repayment_ratio=amounts.sum(axis=1) / bills.clip(lower=0).sum(axis=1).replace(0, np.nan),
    )
    development, test = train_test_split(raw.index, test_size=.2, stratify=y, random_state=42)
    train, valid = train_test_split(development, test_size=.25, stratify=y.loc[development], random_state=42)
    ytr, yv, yt = (y.loc[i] for i in (train, valid, test))
    base = make_pipeline(StandardScaler(), LogisticRegression()).fit(raw.loc[train], ytr)
    (a, b, c), audit, _ = woe_features(*(features.loc[i] for i in (train, valid, test)), ytr)
    audit.to_csv(OUT / "behavior_features.csv", index=False)
    weight = (ytr == 0).sum() / ytr.sum()
    config = dict(n_estimators=220, learning_rate=.04, n_jobs=4, eval_metric="auc")
    candidates = [XGBClassifier(**config, max_depth=d, scale_pos_weight=weight, random_state=42).fit(a, ytr)
                  for d in (2, 3, 5)]
    single = max(candidates, key=lambda m: roc_auc_score(yv, m.predict_proba(b)[:, 1]))
    rng = np.random.default_rng(42)
    bag = []
    for seed in range(5):
        idx = rng.integers(0, len(a), len(a))
        model = XGBClassifier(**config, max_depth=3, scale_pos_weight=weight, random_state=seed)
        bag.append(model.fit(a.iloc[idx], ytr.iloc[idx]))
    scaler = StandardScaler().fit(a)
    scaled = scaler.transform(a)
    labels = ytr.to_numpy()
    minority = scaled[labels == 1]
    near = NearestNeighbors(n_neighbors=11).fit(scaled).kneighbors(minority, return_distance=False)
    minority_rows = np.flatnonzero(labels == 1)
    majority_count = np.array([(labels[row[row != own][:10]] == 0).sum() for row, own in zip(near, minority_rows)])
    danger = np.flatnonzero((majority_count >= 5) & (majority_count < 10))
    xr, yr = scaled, labels
    count = int(.65 * (labels == 0).sum()) - len(minority)
    if count > 0 and len(danger):
        peers = NearestNeighbors(n_neighbors=5).fit(minority).kneighbors(return_distance=False)
        anchors = rng.choice(danger, count)
        neighbors = peers[anchors, rng.integers(0, 5, count)]
        synthetic = minority[anchors] + rng.random((count, 1)) * (minority[neighbors] - minority[anchors])
        xr = np.vstack([scaled, synthetic])
        yr = np.r_[labels, np.ones(count, dtype=int)]
    svm = LinearSVC(random_state=42).fit(xr, yr)
    importance = pd.Series(single.feature_importances_, index=a.columns, name="gain")
    importance.sort_values(ascending=False).to_csv(OUT / "behavior_importance.csv")

    def scores(x):
        return np.column_stack([
            single.predict_proba(x)[:, 1],
            np.mean([m.predict_proba(x)[:, 1] for m in bag], axis=0),
            svm.decision_function(scaler.transform(x)),
        ])

    vb, tc = scores(b), scores(c)
    blender = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")).fit(vb, yv)
    blend = blender.predict_proba(tc)[:, 1]
    ranks = rankdata(np.column_stack([tc, blend]), axis=0).mean(axis=1) / len(c)
    predictions = dict(zip(["xgboost_tuned", "xgboost_bagging", "borderline_smote_svm"], tc.T))
    predictions.update(baseline=base.predict_proba(raw.loc[test])[:, 1], weighted_lr_blend=blend, rank_average=ranks)
    pd.DataFrame([{"model": key, **risk_metrics(yt, score)} for key, score in predictions.items()]).to_csv(
        OUT / "behavior_metrics.csv", index=False)
    pd.DataFrame({"actual": yt, **predictions}).to_csv(OUT / "behavior_predictions.csv", index_label="row")


def policy_metrics(y, hit):
    rate = y.mean()
    precision = y[hit].mean() if hit.any() else 0.
    return dict(hit_rate=hit.mean(), precision=precision, recall=y[hit].sum() / y.sum(),
                lift=precision / rate, approval_rate=(~hit).mean(),
                approved_bad_rate=y[~hit].mean() if (~hit).any() else np.nan)


def lending():
    path = DATA / "lending.csv"
    with path.open(encoding="utf-8-sig") as file:
        skip = int("loan_status" not in file.readline())
    columns = "loan_amnt term annual_inc dti delinq_2yrs inq_last_6mths open_acc pub_rec revol_bal revol_util total_acc home_ownership purpose verification_status fico_range_low emp_length employment_years issue_d loan_status".split()
    raw = pd.read_csv(path, skiprows=skip, usecols=lambda name: name in columns, low_memory=False)
    raw["month"] = pd.to_datetime(raw.pop("issue_d"), format="%b-%Y", errors="coerce")
    status = raw.pop("loan_status")
    mask = status.isin(["Fully Paid", "Charged Off"]) & raw.month.notna()
    raw = raw.loc[mask].sort_values("month")
    y = status.loc[raw.index].eq("Charged Off").astype(int)
    months = raw.pop("month")
    unique = months.drop_duplicates().to_list()
    cut1, cut2 = unique[int(len(unique) * .6)], unique[int(len(unique) * .8)]
    train, valid, oot = (months.index[mask] for mask in (months < cut1, (months >= cut1) & (months < cut2), months >= cut2))
    for name in ["term", "revol_util", "emp_length"]:
        if name in raw:
            raw[name] = pd.to_numeric(raw[name].astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0])
    raw["loan_income_ratio"] = raw.loan_amnt / raw.annual_inc.where(raw.annual_inc > 0)
    raw["open_credit_ratio"] = raw.open_acc / raw.total_acc.where(raw.total_acc > 0)
    ytr, yv, yt = (y.loc[i] for i in (train, valid, oot))
    (a, b, c), audit, bins = woe_features(*(raw.loc[i] for i in (train, valid, oot)), ytr, supervised=True)
    lr = LogisticRegression().fit(a, ytr)
    factor = 20 / np.log(2)
    intercept = 600 - factor * (lr.intercept_[0] + np.log(50))
    coefficients = pd.Series(lr.coef_[0], index=a.columns, name="coefficient")
    bins = bins.join(coefficients, on="feature", how="inner")
    bins["points"] = -factor * bins.woe * bins.coefficient
    bins.to_csv(OUT / "scorecard_points.csv", index=False)
    audit.to_csv(OUT / "lending_features.csv", index=False)
    indices = [train, valid, oot]
    splits = ["train", "validation", "oot"]
    scores = [lr.decision_function(x) for x in (a, b, c)]
    pd.DataFrame([{"split": split, "rows": len(idx), "start": months.loc[idx].min(),
                   "end": months.loc[idx].max(), "bad_rate": y.loc[idx].mean(),
                   "base_points": intercept, **risk_metrics(y.loc[idx], score)}
                  for split, idx, score in zip(splits, indices, scores)]).to_csv(OUT / "scorecard_metrics.csv", index=False)

    # Derive rule candidates on training data, including two-variable intersections and tree leaves.
    univariate = [(str((name, float(threshold))), [(name, ">", threshold)])
                  for name in a for threshold in sorted(a[name].unique())[:-1]]
    pairs = [(f"{left[0]} AND {right[0]}", left[1] + right[1])
             for pos, left in enumerate(univariate) for right in univariate[pos + 1:]
             if left[1][0][0] != right[1][0][0]]
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=.03, random_state=42).fit(a, ytr).tree_
    tree_rules = []

    def visit(node, conditions):
        if tree.feature[node] < 0:
            tree_rules.append((f"tree_leaf_{node}", conditions))
            return
        name, cutoff = a.columns[tree.feature[node]], tree.threshold[node]
        visit(tree.children_left[node], conditions + [(name, "<=", cutoff)])
        visit(tree.children_right[node], conditions + [(name, ">", cutoff)])

    visit(0, [])

    def apply_rule(x, conditions):
        hit = np.ones(len(x), dtype=bool)
        for key, op, cut in conditions:
            hit &= (x[key] > cut if op == ">" else x[key] <= cut).to_numpy()
        return hit

    candidates = []
    for source, rules in [("single", univariate), ("pair", pairs), ("tree", tree_rules)]:
        for label, conditions in rules:
            first = policy_metrics(ytr, apply_rule(a, conditions))
            if not .015 <= first["hit_rate"] <= .35 or first["lift"] < 1.25:
                continue
            second = policy_metrics(yv, apply_rule(b, conditions))
            drift = max(abs(second[k] / first[k] - 1) for k in ("hit_rate", "precision", "recall"))
            if second["hit_rate"] > 0 and drift <= .10:
                candidates.append((second["lift"], source, label, conditions, first, second))
    candidates.sort(key=lambda item: item[0], reverse=True)
    selected, coverage = [], np.zeros(len(b), dtype=bool)
    for _, source, label, conditions, first, second in candidates:
        match = apply_rule(b, conditions)
        if (match & ~coverage).mean() < .002:
            continue
        coverage |= match
        selected.append({"type": source, "rule": label, "conditions": json.dumps(conditions),
                         **{f"train_{k}": v for k, v in first.items()},
                         **{f"validation_{k}": v for k, v in second.items()}})
        if len(selected) == 15:
            break
    pd.DataFrame(selected, columns=list(selected[0]) if selected else ["type", "rule", "conditions"]).to_csv(
        OUT / "rules.csv", index=False)

    def combined(x):
        hit = np.zeros(len(x), dtype=bool)
        for rule in selected:
            hit |= apply_rule(x, json.loads(rule["conditions"]))
        return hit

    # Use validation scores to choose a buyback cutoff that retains >=90% of rule recall.
    valid_hit = combined(b)
    vt = scores[1]
    baseline_recall = policy_metrics(yv, valid_hit)["recall"]
    cutoffs = np.unique(np.quantile(vt[valid_hit], np.linspace(0, .8, 41))) if valid_hit.any() else []
    threshold = max([float("-inf"), *[cut for cut in cutoffs if
                    policy_metrics(yv, valid_hit & (vt >= cut))["recall"] >= .9 * baseline_recall]])
    results = []
    for split, x, actual, risk in zip(splits[1:], (b, c), (yv, yt), scores[1:]):
        hit = combined(x)
        for strategy, reject in [("rules", hit), ("rules_with_buyback", hit & (risk >= threshold))]:
            results.append({"split": split, "strategy": strategy, "buyback_logit_cutoff": threshold,
                            **policy_metrics(actual, reject)})
    pd.DataFrame(results).to_csv(OUT / "policy_metrics.csv", index=False)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("project", nargs="?", choices=["behavior", "lending", "all"], default="all")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    for name, run in [("behavior", behavior), ("lending", lending)]:
        if args.project in ("all", name):
            run()
            print(f"{name}: results written to {OUT}")


