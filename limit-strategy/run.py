"""Offline line-management replay for a monthly credit-card panel."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
HOME_FIELDS = dict(SK_ID_PREV="account", SK_ID_CURR="customer", MONTHS_BALANCE="month",
                   AMT_CREDIT_LIMIT_ACTUAL="line", AMT_BALANCE="balance", SK_DPD="dpd",
                   AMT_PAYMENT_TOTAL_CURRENT="payment", NAME_CONTRACT_STATUS="status")
FEATURES = ["line", "balance", "utilization", "util_mean3", "util_max3", "util_change2",
            "balance_change_ratio", "payment_ratio3", "max_dpd3", "late_months3",
            "line_change2", "active_months3"]


def load(path, source):
    if source == "home":
        records = pd.read_csv(path, usecols=list(HOME_FIELDS)).rename(columns=HOME_FIELDS)
        records["active"] = records.status.eq("Active")
        return records
    with ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".xls"))
        with archive.open(name) as file:
            raw = pd.read_excel(file, header=1)
    blocks = []
    for lag, status in enumerate(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]):
        blocks.append(pd.DataFrame(dict(
            account=raw.ID, customer=raw.ID, month=-lag, line=raw.LIMIT_BAL,
            balance=raw[f"BILL_AMT{lag + 1}"], payment=raw[f"PAY_AMT{lag + 1}"],
            dpd=raw[status].clip(lower=0)*30, active=True,
        )))
    return pd.concat(blocks, ignore_index=True)


def panel(raw, horizon):
    if raw[["account", "month"]].duplicated().any():
        raise ValueError("Expected one line per card and month")
    raw = raw.sort_values(["account", "month"]).reset_index(drop=True)
    raw["balance"] = raw.balance.clip(lower=0)
    raw["payment"] = raw.payment.clip(lower=0)
    raw["utilization"] = raw.balance / raw.line.where(raw.line.gt(0))
    grouped = raw.groupby("account", sort=False)
    past = grouped.shift(2)
    observed = raw.month.sub(past.month).eq(2) & raw.line.gt(0) & raw.active
    data = raw[["account", "customer", "month", "line", "balance", "utilization", "dpd"]].copy()
    for name, col, agg in [
        ("util_mean3","utilization","mean"), ("util_max3","utilization","max"),
        ("payments3","payment","sum"), ("balances3","balance","sum"),
        ("max_dpd3","dpd","max"), ("active_months3","active","sum"),
    ]:
        data[name] = getattr(grouped[col].rolling(3, min_periods=3), agg)().droplevel(0)
    data["payment_ratio3"] = data.pop("payments3") / data.pop("balances3").replace(0, np.nan)
    data["util_change2"] = raw.utilization - past.utilization
    data["balance_change_ratio"] = (raw.balance - past.balance) / raw.line.where(raw.line.gt(0))
    data["line_change2"] = (raw.line - past.line) / past.line.where(past.line.gt(0))
    previous = grouped.line.shift(1)
    data["recent_line_change"] = (raw.line.ne(previous) | previous.ne(past.line)).astype(int)
    data["late_months3"] = raw.dpd.gt(0).astype(int).groupby(raw.account, sort=False).rolling(
        3, min_periods=3).sum().droplevel(0)
    forward_dpd, forward_balance = [], []
    for offset in range(1, horizon+1):
        ahead = grouped.shift(-offset)
        observed &= ahead.month.sub(raw.month).eq(offset) & ahead.dpd.notna()
        forward_dpd.append(ahead.dpd)
        forward_balance.append(ahead.balance)
    data["bad"] = pd.concat(forward_dpd, axis=1).max(axis=1).ge(30).astype(int)
    data["future_peak_balance"] = pd.concat(forward_balance, axis=1).max(axis=1)
    data["observed_line_action"] = np.sign(grouped.line.shift(-1) - raw.line)
    return data.loc[observed].replace([np.inf, -np.inf], np.nan).copy()


def split(panel_data, source):
    groups = pd.util.hash_pandas_object(panel_data.customer, index=False) % 100
    month = panel_data.month
    if source == "home":
        train_months, valid_months, test_months = month.between(-24,-14), month.between(-10,-8), month.between(-5,-4)
    else:
        train_months, valid_months, test_months = month.eq(-3), month.eq(-2), month.eq(-1)
    return {
        "train": panel_data.loc[train_months & groups.lt(60)],
        "validation": panel_data.loc[valid_months & groups.between(60,79)],
        "holdout": panel_data.loc[test_months & groups.ge(80)],
    }


def score_models(frames):
    train, valid = frames["train"], frames["validation"]
    estimators = {
        "logistic": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler(), LogisticRegression(max_iter=500)),
        "tree": HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
                                                l2_regularization=2., random_state=42),
    }
    metrics, predictions, artifacts = [], {}, {}
    eps = 1e-6
    for name, model in estimators.items():
        model.fit(train[FEATURES], train.bad)
        def logit(frame):
            p = model.predict_proba(frame[FEATURES])[:, 1].clip(eps, 1-eps)
            return np.log(p/(1-p)).reshape(-1,1)
        calibration = LogisticRegression(C=100).fit(logit(valid), valid.bad)
        artifacts[name] = (model, calibration)
        predictions[name] = {}
        for stage, frame in frames.items():
            calibrated = calibration.predict_proba(logit(frame))[:,1]
            predictions[name][stage] = calibrated
            metrics.append(dict(model=name, split=stage, auc=roc_auc_score(frame.bad,calibrated),
                                ap=average_precision_score(frame.bad,calibrated),
                                brier=brier_score_loss(frame.bad,calibrated)))
    chosen = min(estimators, key=lambda name: next(row["brier"] for row in metrics
                                                   if row["model"] == name and row["split"] == "validation"))
    return artifacts, pd.DataFrame(metrics), predictions[chosen], chosen


def allocate(frame, ordered, caps, budget):
    amount = caps.loc[ordered]
    previous = amount.cumsum() - amount
    increment = np.minimum(amount, (budget - previous).clip(lower=0))
    proposal = increment.reindex(frame.index, fill_value=0.)
    if not np.isclose(proposal.sum(), budget, atol=.01):
        raise ValueError("The strategy did not spend the shared budget")
    return proposal


def policy_masks(frame):
    review = frame.dpd.ge(30) | frame.max_dpd3.ge(60)
    eligible = ~review & frame.max_dpd3.eq(0) & frame.active_months3.eq(3) & (
        frame.util_mean3.ge(.50) & frame.recent_line_change.eq(0))
    return review, eligible


def policy(frame):
    result, actions, losses = [], [], []
    for month, cohort in frame.groupby("month"):
        review, eligible = policy_masks(cohort)
        pool = cohort.loc[eligible].copy()
        pool["stable_order"] = pd.util.hash_pandas_object(pool.account, index=False).to_numpy()
        budget = float(pool.line.sum() * .03)
        for strategy in ("uniform_10", "demand_tiers", "risk_demand"):
            if strategy == "uniform_10":
                ordered = pool.sort_values(["stable_order","account"]).index
                caps = pool.line * .10
            else:
                caps = pool.line * np.where(pool.util_mean3 >= .8, .20, .10)
                if strategy == "demand_tiers":
                    ordered = pool.sort_values(["util_mean3","account"], ascending=[False,True]).index
                else:
                    pool["priority"] = pool.risk.rank(pct=True, ascending=False) * .75 + pool.util_mean3.rank(pct=True) * .25
                    ordered = pool.sort_values(["priority","account"], ascending=[False,True]).index
            up = allocate(cohort, ordered, caps, budget)
            selected = up.gt(0)
            approved = cohort.loc[selected]
            stress = np.maximum(cohort.line*.8, cohort.balance)
            hypothetical_cut = (cohort.line - stress).clip(lower=0).where(review,0)
            action = np.select([review,selected], ["manual_review","increase"], default="hold")
            actions.append(cohort[["account","month","line","balance","risk","bad","observed_line_action"]].assign(
                strategy=strategy,action=action,eligible=eligible,increment=up,safe_cut_capacity=hypothetical_cut))
            result.append(dict(month=int(month), strategy=strategy, accounts=len(cohort), eligible=len(pool),
                               increases=int(selected.sum()), manual_review=int(review.sum()), holds=int((action=="hold").sum()),
                               increment=up.sum(), budget=budget, bad_accounts=int(approved.bad.sum()),
                               bad_rate=approved.bad.mean(), avg_risk=approved.risk.mean(),
                               amount_weighted_pd=(up * cohort.risk).sum() / up.sum() if up.sum() else np.nan,
                               selected_utilization=approved.util_mean3.mean(),
                               positive_balance_growth=int(approved.future_peak_balance.gt(approved.balance).sum()),
                               cut_capacity=hypothetical_cut.sum(),
                               review_above_90_after_cut=int((review & hypothetical_cut.gt(0) &
                                   cohort.balance.div(cohort.line-hypothetical_cut).gt(.9)).sum())))
            for draw in (.2,.5,.8):
                expected_loss = (up * cohort.risk).sum() * draw * .6
                losses.append(dict(month=int(month),strategy=strategy,draw=draw,lgd=.6,
                                   incremental_exposure=up.sum()*draw, estimated_loss=expected_loss))
    return pd.DataFrame(result), pd.concat(actions), pd.DataFrame(losses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["home","uci"], default="home")
    ap.add_argument("--input", type=Path)
    ap.add_argument("--output", type=Path, default=ROOT/"results")
    args = ap.parse_args()
    path = args.input or (ROOT/"data/credit_card_balance.csv" if args.source=="home" else ROOT.parent/"credit-risk/data/uci.zip")
    horizon = 3 if args.source=="home" else 1
    raw = load(path,args.source)
    input_summary = dict(raw_rows=len(raw), raw_accounts=raw.account.nunique())
    modeling_rows = raw.loc[raw.month.between(-26, 0)] if args.source == "home" else raw
    data = panel(modeling_rows,horizon)
    frames = split(data,args.source)
    for name, frame in frames.items():
        if frame.bad.nunique()!=2:
            raise ValueError(f"Both classes required in {name}")
    models, metrics, scores, chosen = score_models(frames)
    holdout = frames["holdout"].assign(risk=scores["holdout"])
    review, actions, losses = policy(holdout)
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([dict(split=name, rows=len(frame), customers=frame.customer.nunique(), bads=int(frame.bad.sum()),
                       bad_rate=frame.bad.mean(), start=int(frame.month.min()), end=int(frame.month.max()))
                  for name,frame in frames.items()]).to_csv(out/"splits.csv",index=False)
    metrics.to_csv(out/"model_metrics.csv",index=False)
    holdout.groupby(["month", "observed_line_action"], dropna=False).bad.agg(["size", "mean"]).to_csv(
        out/"observed_actions.csv")
    _, eligible = policy_masks(holdout)
    segment_rows = []
    for name, mask in {"all": holdout.bad.notna(), "current": holdout.dpd.eq(0), "increase_eligible": eligible}.items():
        subset = holdout.loc[mask]
        has_both = subset.bad.nunique() == 2
        segment_rows.append(dict(segment=name, rows=len(subset), bads=int(subset.bad.sum()),
                                 auc=roc_auc_score(subset.bad, subset.risk) if has_both else np.nan,
                                 ap=average_precision_score(subset.bad, subset.risk) if has_both else np.nan,
                                 brier=brier_score_loss(subset.bad, subset.risk) if len(subset) else np.nan))
    pd.DataFrame(segment_rows).to_csv(out / "segment_metrics.csv", index=False)
    review.to_csv(out/"policy_by_month.csv",index=False)
    actions.to_csv(out/"actions.csv.gz",index=False)
    losses.to_csv(out/"loss_scenarios.csv",index=False)
    joblib.dump(dict(models=models, chosen=chosen, features=FEATURES),out/"models.joblib")
    (out/"run_metadata.json").write_text(json.dumps(dict(source=args.source, horizon=horizon, **input_summary,
        eligible_panel_rows=len(data), chosen_model=chosen, features=FEATURES),indent=2),encoding="utf-8")
    print(metrics.to_string(index=False))
    print(review.to_string(index=False))


if __name__ == "__main__":
    main()



