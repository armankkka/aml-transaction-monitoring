"""
Step 2 - Transaction monitoring: rule-based scenarios + unsupervised anomaly
score, customer risk scoring and evaluation against the synthetic ground truth.

Outputs (in output/):
  alerts.csv              - one row per alert, with rule & reason code
  customer_risk.csv       - risk score (0-100) per customer, with reason codes
  rule_evaluation.csv     - precision / recall / FPR per rule
  metrics.json            - headline numbers used by the dashboards
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

from config import SEED, FATF_BLACK, FATF_GREY, TYPOLOGIES

BASE = os.path.join(os.path.dirname(__file__), "..")
tx = pd.read_csv(os.path.join(BASE, "data", "transactions.csv"), parse_dates=["timestamp"])
cust = pd.read_csv(os.path.join(BASE, "data", "customers.csv"))
C = cust.set_index("customer_id")
OUT = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)

# --------------------------------------------------------------------------
# Rule catalogue (thresholds are illustrative, chosen like a TM analyst would
# tune them: simple, explainable, and tied to a typology)
# --------------------------------------------------------------------------
RULES = {
    "R01": dict(name="Structuring: cash just under EUR 10k", typology="STRUCTURING", weight=25,
                reason="RC01 - 3+ cash deposits of EUR 8,000-9,999 within 30 days"),
    "R02": dict(name="Rapid in-out (pass-through)", typology="MULE", weight=25,
                reason="RC02 - >=80% of inflows >= EUR 10k (and >= 75% of monthly profile) moved out within 3 days"),
    "R03": dict(name="Repeated round-amount transfers", typology="ROUND", weight=10,
                reason="RC03 - 3+ non-card transactions >= EUR 3,000 in exact thousands within 30 days"),
    "R04": dict(name="Activity spike vs KYC profile", typology="SPIKE", weight=15,
                reason="RC04 - monthly inflows > 3x expected turnover and >= EUR 15,000"),
    "R05": dict(name="FATF high-risk jurisdiction", typology="HIGH_RISK_GEO", weight=20,
                reason="RC05 - any FATF black-list flow, or >= EUR 5,000 grey-list flows in 30 days"),
    "R06": dict(name="Dormant account reactivation", typology="DORMANT", weight=20,
                reason="RC06 - first activity after 90+ days dormant with >= EUR 5,000 moved in 30 days"),
    "R07": dict(name="Fan-in (many-to-one)", typology="FAN_IN", weight=20,
                reason="RC07 - inbound from 10+ distinct payers in 7 days (25+ for businesses)"),
}

alerts: list[dict] = []


def raise_alert(rule, cid, ts, amount, detail):
    alerts.append(dict(rule_id=rule, customer_id=cid, alert_date=pd.Timestamp(ts).normalize(),
                       amount_eur=round(float(amount), 2), detail=detail))


def window_count_alerts(rule, g, min_count, days, label):
    """Alert when >= min_count rows of g fall inside a rolling `days` window.
    After an alert, the same customer is not re-alerted for `days` days."""
    times = g.timestamp.to_numpy()
    amts = g.amount_eur.to_numpy()
    last_alert = None
    j = 0
    for i in range(len(g)):
        while times[i] - times[j] > np.timedelta64(days, "D"):
            j += 1
        if i - j + 1 >= min_count and (last_alert is None or times[i] - last_alert > np.timedelta64(days, "D")):
            raise_alert(rule, g.customer_id.iloc[i], times[i], amts[j:i + 1].sum(),
                        f"{i-j+1} {label} in {days} days")
            last_alert = times[i]


# ---- R01 Structuring -----------------------------------------------------
cash = tx[(tx.channel == "CASH_DEPOSIT") & tx.amount_eur.between(8000, 9999.99)]
for cid, g in cash.groupby("customer_id"):
    window_count_alerts("R01", g, 3, 30, "cash deposits of EUR 8-10k")

# ---- R03 Round amounts ---------------------------------------------------
rnd = tx[(tx.channel != "CARD") & (tx.amount_eur >= 3000) & (tx.amount_eur % 1000 == 0)]
for cid, g in rnd.groupby("customer_id"):
    window_count_alerts("R03", g, 3, 30, "round-amount transfers")

# ---- R02 Rapid in-out (daily aggregation, 3-day rolling window) ------------
tx["day"] = tx.timestamp.dt.normalize()
daily = tx.pivot_table(index=["customer_id", "day"], columns="direction", values="amount_eur",
                       aggfunc="sum", fill_value=0).reset_index()
for cid, g in daily.groupby("customer_id"):
    g = g.set_index("day")[["IN", "OUT"]].asfreq("D", fill_value=0)
    inn = g["IN"].rolling(3, min_periods=1).sum()
    out = g["OUT"].rolling(3, min_periods=1).sum()
    T = C.at[cid, "expected_monthly_turnover"]
    hit = (inn >= max(10000, .75 * T)) & (out >= .8 * inn)
    last = None
    for day in hit[hit].index:
        if last is None or (day - last).days > 7:
            raise_alert("R02", cid, day, inn[day], f"in EUR {inn[day]:,.0f} / out EUR {out[day]:,.0f} within 3 days")
            last = day

# ---- R04 Activity spike vs profile ---------------------------------------
tx["month"] = tx.timestamp.dt.to_period("M")
mon_in = tx[tx.direction == "IN"].groupby(["customer_id", "month"]).amount_eur.sum().reset_index()
mon_in["expected"] = mon_in.customer_id.map(C.expected_monthly_turnover)
for _, r in mon_in[(mon_in.amount_eur > 3 * mon_in.expected) & (mon_in.amount_eur >= 15000)].iterrows():
    raise_alert("R04", r.customer_id, r.month.end_time, r.amount_eur,
                f"inflows {r.amount_eur / r.expected:.1f}x expected monthly turnover")

# ---- R05 High-risk jurisdictions -----------------------------------------
blk = tx[tx.counterparty_country.isin(FATF_BLACK)]
for _, r in blk.iterrows():
    raise_alert("R05", r.customer_id, r.timestamp, r.amount_eur,
                f"{r.direction} flow with FATF black-list country {FATF_BLACK[r.counterparty_country]}")
grey = tx[tx.counterparty_country.isin(FATF_GREY)].sort_values("timestamp")
for cid, g in grey.groupby("customer_id"):
    t = g.timestamp.to_numpy(); a = g.amount_eur.to_numpy(); j = 0; last = None
    for i in range(len(g)):
        while t[i] - t[j] > np.timedelta64(30, "D"):
            j += 1
        s = a[j:i + 1].sum()
        if s >= 5000 and (last is None or t[i] - last > np.timedelta64(30, "D")):
            ctry = ", ".join(sorted({FATF_GREY[x] for x in g.counterparty_country.iloc[j:i + 1]}))
            raise_alert("R05", cid, t[i], s, f"EUR {s:,.0f} with FATF grey-list ({ctry}) in 30 days")
            last = t[i]

# ---- R06 Dormant reactivation --------------------------------------------
START = tx.timestamp.min().normalize()
for cid, g in tx.groupby("customer_id"):
    t = g.timestamp.sort_values().reset_index(drop=True)
    prev = pd.concat([pd.Series([START]), t.iloc[:-1]]).reset_index(drop=True)
    gaps = (t - prev).dt.days
    for i in np.where(gaps >= 90)[0]:
        wake = t[i]
        moved = g[(g.timestamp >= wake) & (g.timestamp <= wake + pd.Timedelta(days=30))].amount_eur.sum()
        if moved >= 5000:
            raise_alert("R06", cid, wake, moved, f"reactivated after {gaps[i]} days; EUR {moved:,.0f} moved in 30 days")

# ---- R07 Fan-in ----------------------------------------------------------
inb = tx[(tx.direction == "IN") & (tx.counterparty_id.str.startswith("P"))].sort_values("timestamp")
for cid, g in inb.groupby("customer_id"):
    thr = 25 if C.at[cid, "segment"] == "Business" else 10
    t = g.timestamp.to_numpy(); p = g.counterparty_id.to_numpy(); a = g.amount_eur.to_numpy()
    j = 0; last = None
    for i in range(len(g)):
        while t[i] - t[j] > np.timedelta64(7, "D"):
            j += 1
        n = len(set(p[j:i + 1]))
        if n >= thr and (last is None or t[i] - last > np.timedelta64(7, "D")):
            raise_alert("R07", cid, t[i], a[j:i + 1].sum(), f"{n} distinct payers in 7 days")
            last = t[i]

al = pd.DataFrame(alerts).sort_values(["alert_date", "customer_id"]).reset_index(drop=True)
al.insert(0, "alert_id", [f"A{i+1:04d}" for i in range(len(al))])
al["rule_name"] = al.rule_id.map(lambda r: RULES[r]["name"])
al["reason_code"] = al.rule_id.map(lambda r: RULES[r]["reason"].split(" - ")[0])

# --------------------------------------------------------------------------
# Unsupervised anomaly score: Isolation Forest on customer-month features
# --------------------------------------------------------------------------
tx["is_cash_dep"] = tx.channel == "CASH_DEPOSIT"
tx["near_10k_cash"] = tx.is_cash_dep & tx.amount_eur.between(8000, 9999.99)
tx["hr"] = tx.counterparty_country.isin(list(FATF_BLACK) + list(FATF_GREY))
tx["round"] = (tx.amount_eur >= 1000) & (tx.amount_eur % 1000 == 0)
tx["in_amt"] = np.where(tx.direction == "IN", tx.amount_eur, 0)
tx["out_amt"] = np.where(tx.direction == "OUT", tx.amount_eur, 0)
grp = tx.groupby(["customer_id", "month"])
feat = pd.DataFrame({
    "n_txn": grp.size(),
    "in_amt": grp.in_amt.sum(),
    "out_amt": grp.out_amt.sum(),
    "max_amt": grp.amount_eur.max(),
    "cash_dep_amt": grp.apply(lambda g: g.amount_eur[g.is_cash_dep].sum(), include_groups=False),
    "n_near_10k": grp.near_10k_cash.sum(),
    "hr_amt": grp.apply(lambda g: g.amount_eur[g.hr].sum(), include_groups=False),
    "n_round": grp["round"].sum(),
    "n_payers": grp.apply(lambda g: g.counterparty_id[(g.direction == "IN")].nunique(), include_groups=False),
}).reset_index()
feat["T"] = feat.customer_id.map(C.expected_monthly_turnover)
X = pd.DataFrame({
    "log_n": np.log1p(feat.n_txn),
    "in_vs_profile": np.log1p(feat.in_amt / feat["T"]),
    "out_vs_profile": np.log1p(feat.out_amt / feat["T"]),
    "max_vs_profile": np.log1p(feat.max_amt / feat["T"]),
    "cash_share": feat.cash_dep_amt / (feat.in_amt + 1),
    "n_near_10k": feat.n_near_10k,
    "hr_share": feat.hr_amt / (feat.in_amt + feat.out_amt + 1),
    "round_share": feat.n_round / feat.n_txn,
    "log_payers": np.log1p(feat.n_payers),
    "passthrough": 1 - (feat.in_amt - feat.out_amt).abs() / (feat.in_amt + feat.out_amt + 1),
})
iso = IsolationForest(n_estimators=300, contamination="auto", random_state=SEED).fit(X)
feat["anomaly"] = -iso.score_samples(X)     # higher = more anomalous
cust_anom = feat.groupby("customer_id").anomaly.max()

# --------------------------------------------------------------------------
# Customer risk score (0-100) = KYC base + rule hits + anomaly percentile
# --------------------------------------------------------------------------
kyc_pts = {"Low": 5, "Medium": 15, "High": 25}
# Risk bands: Low < 35 <= Medium < 60 <= High
BANDS = [-1, 34.99, 59.99, 101]
rules_hit = al.groupby("customer_id").rule_id.apply(lambda s: sorted(set(s)))
risk = cust[["customer_id", "name", "segment", "occupation", "residence_country", "kyc_risk_rating",
             "expected_monthly_turnover", "typology"]].copy()
risk["rules_hit"] = risk.customer_id.map(rules_hit).apply(lambda x: x if isinstance(x, list) else [])
risk["n_alerts"] = risk.customer_id.map(al.customer_id.value_counts()).fillna(0).astype(int)
risk["anomaly_score"] = risk.customer_id.map(cust_anom).fillna(cust_anom.min())
risk["anomaly_pct"] = risk.anomaly_score.rank(pct=True)
risk["rule_points"] = risk.rules_hit.apply(lambda rs: min(50, sum(RULES[r]["weight"] for r in rs)))
risk["risk_score"] = (risk.kyc_risk_rating.map(kyc_pts) + risk.rule_points + 25 * risk.anomaly_pct).round(1).clip(0, 100)
risk["risk_band"] = pd.cut(risk.risk_score, BANDS, labels=["Low", "Medium", "High"]).astype(str)
risk["reason_codes"] = risk.rules_hit.apply(lambda rs: ", ".join(RULES[r]["reason"].split(" - ")[0] for r in rs))
risk["is_suspicious"] = risk.typology != "NONE"
risk = risk.sort_values("risk_score", ascending=False).reset_index(drop=True)

al = al.merge(risk[["customer_id", "risk_score", "typology"]], on="customer_id", how="left")
al["priority"] = pd.cut(al.risk_score, BANDS, labels=["Low", "Medium", "High"]).astype(str)
al["true_positive"] = al.typology != "NONE"     # vs synthetic ground truth

# --------------------------------------------------------------------------
# Evaluation vs injected ground truth (customer level)
# --------------------------------------------------------------------------
susp = set(cust.customer_id[cust.typology != "NONE"])
legit = set(cust.customer_id) - susp
rows = []
for rid, r in RULES.items():
    flagged = set(al.customer_id[al.rule_id == rid])
    target = set(cust.customer_id[cust.typology == r["typology"]])
    n_al = int((al.rule_id == rid).sum())
    rows.append(dict(
        rule_id=rid, rule=r["name"], reason_code=r["reason"].split(" - ")[0], logic=r["reason"].split(" - ")[1],
        target_typology=r["typology"], alerts=n_al, customers_flagged=len(flagged),
        true_positive_customers=len(flagged & susp), false_positive_customers=len(flagged & legit),
        precision=round(len(flagged & susp) / len(flagged), 3) if flagged else None,
        typology_cases=len(target), typology_caught=len(flagged & target),
        recall_on_typology=round(len(flagged & target) / len(target), 3),
        false_positive_rate=round(len(flagged & legit) / len(legit), 4),
    ))
ev = pd.DataFrame(rows)

flag_any = set(al.customer_id)
tp, fp = len(flag_any & susp), len(flag_any & legit)
fn = len(susp - flag_any)
# which suspicious customers did the rules miss, and does the anomaly model rank them high?
top_k = int(round(len(cust) * .10))
top_anom = set(risk.sort_values("anomaly_score", ascending=False).customer_id.head(top_k))
missed = susp - flag_any
auc = roc_auc_score(risk.is_suspicious, risk.anomaly_score)
auc_risk = roc_auc_score(risk.is_suspicious, risk.risk_score)
high = risk[risk.risk_band == "High"]

# Recall per typology for "any rule"
typ_recall = []
for t in TYPOLOGIES:
    ids = set(cust.customer_id[cust.typology == t])
    typ_recall.append(dict(typology=t, label=TYPOLOGIES[t], cases=len(ids), caught_by_any_rule=len(ids & flag_any),
                           caught_by_target_rule=int(ev.loc[ev.target_typology == t, "typology_caught"].iloc[0]),
                           in_anomaly_top10pct=len(ids & top_anom)))
typ_recall = pd.DataFrame(typ_recall)

metrics = dict(
    n_transactions=int(len(tx)), n_customers=int(len(cust)), n_suspicious_customers=len(susp),
    n_suspicious_transactions=int(tx.is_suspicious.sum()),
    total_volume_eur=round(float(tx.amount_eur.sum()), 2),
    n_alerts=int(len(al)), alert_rate_per_1000_txn=round(1000 * len(al) / len(tx), 2),
    customers_alerted=len(flag_any), customers_alerted_pct=round(100 * len(flag_any) / len(cust), 1),
    alert_precision=round(float(al.true_positive.mean()), 3),
    customer_precision=round(tp / (tp + fp), 3), customer_recall=round(tp / (tp + fn), 3),
    false_positive_rate=round(fp / len(legit), 3), tp=tp, fp=fp, fn=fn,
    iforest_auc=round(float(auc), 3), risk_score_auc=round(float(auc_risk), 3),
    anomaly_top_k=top_k, anomaly_top_k_precision=round(len(top_anom & susp) / top_k, 3),
    anomaly_top_k_recall=round(len(top_anom & susp) / len(susp), 3),
    missed_by_rules=len(missed), missed_but_in_anomaly_top=len(missed & top_anom),
    high_band_customers=int(len(high)), high_band_precision=round(float(high.is_suspicious.mean()), 3) if len(high) else None,
    high_band_recall=round(float(high.is_suspicious.sum()) / len(susp), 3),
    period_start=str(tx.timestamp.min().date()), period_end=str(tx.timestamp.max().date()),
)

al.to_csv(os.path.join(OUT, "alerts.csv"), index=False)
risk.assign(rules_hit=risk.rules_hit.apply(";".join)).to_csv(os.path.join(OUT, "customer_risk.csv"), index=False)
ev.to_csv(os.path.join(OUT, "rule_evaluation.csv"), index=False)
typ_recall.to_csv(os.path.join(OUT, "typology_recall.csv"), index=False)
with open(os.path.join(OUT, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)

pd.set_option("display.width", 200)
print(json.dumps(metrics, indent=2))
print(ev[["rule_id", "alerts", "customers_flagged", "true_positive_customers", "false_positive_customers",
          "precision", "typology_cases", "typology_caught", "recall_on_typology", "false_positive_rate"]].to_string(index=False))
print(typ_recall.to_string(index=False))
