"""
Step 3 - Build the outputs people actually look at:
  output/dashboard_data.json    - compact data bundle for dashboards
  screenshots-img/*.png         - static charts for LinkedIn / README
  docs/index.html               - single-file static dashboard (GitHub Pages ready)
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FATF_BLACK, FATF_GREY, COUNTRY_NAMES, TYPOLOGIES

BASE = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(BASE, "output")
IMG = os.path.join(BASE, "screenshots-img")
DOCS = os.path.join(BASE, "docs")
os.makedirs(IMG, exist_ok=True); os.makedirs(DOCS, exist_ok=True)

tx = pd.read_csv(os.path.join(BASE, "data", "transactions.csv"), parse_dates=["timestamp"])
al = pd.read_csv(os.path.join(OUT, "alerts.csv"), parse_dates=["alert_date"])
risk = pd.read_csv(os.path.join(OUT, "customer_risk.csv"))
ev = pd.read_csv(os.path.join(OUT, "rule_evaluation.csv"))
typ = pd.read_csv(os.path.join(OUT, "typology_recall.csv"))
m = json.load(open(os.path.join(OUT, "metrics.json")))

# ---------------- data bundle ----------------
tx["month"] = tx.timestamp.dt.strftime("%Y-%m")
al["month"] = al.alert_date.dt.strftime("%Y-%m")
monthly = (tx.groupby("month").agg(transactions=("txn_id", "size"), volume_eur=("amount_eur", "sum"))
           .join(al.groupby("month").agg(alerts=("alert_id", "size"), true_alerts=("true_positive", "sum")))
           .fillna(0).reset_index())
hr = tx[tx.counterparty_country.isin(list(FATF_BLACK) + list(FATF_GREY))]
hr_flows = (hr.groupby(["counterparty_country", "direction"]).amount_eur.sum().unstack(fill_value=0)
            .reindex(columns=["IN", "OUT"], fill_value=0))
hr_flows["txns"] = hr.groupby("counterparty_country").size()
hr_flows["customers"] = hr.groupby("counterparty_country").customer_id.nunique()
hr_flows = hr_flows.reset_index().rename(columns={"counterparty_country": "code", "IN": "inbound_eur", "OUT": "outbound_eur"})
hr_flows["country"] = hr_flows.code.map(COUNTRY_NAMES)
hr_flows["list"] = np.where(hr_flows.code.isin(FATF_BLACK), "FATF black list", "FATF grey list")
hr_flows["total_eur"] = hr_flows.inbound_eur + hr_flows.outbound_eur
hr_flows = hr_flows.sort_values("total_eur", ascending=False)

by_rule = ev[["rule_id", "rule", "reason_code", "logic", "target_typology", "alerts", "customers_flagged",
              "true_positive_customers", "false_positive_customers", "precision", "typology_cases",
              "typology_caught", "recall_on_typology", "false_positive_rate"]]
top = risk.head(15)[["customer_id", "name", "segment", "occupation", "kyc_risk_rating", "risk_score",
                     "risk_band", "n_alerts", "reason_codes", "typology"]].fillna("")
queue = al[["alert_id", "alert_date", "customer_id", "rule_id", "rule_name", "reason_code", "amount_eur",
            "detail", "priority", "risk_score", "true_positive"]].copy()
queue["alert_date"] = queue.alert_date.dt.strftime("%Y-%m-%d")
queue = queue.sort_values(["risk_score", "alert_date"], ascending=[False, True])

bundle = dict(metrics=m, monthly=monthly.round(2).to_dict("records"), by_rule=by_rule.to_dict("records"),
              typology=typ.to_dict("records"), hr_flows=hr_flows.round(2).to_dict("records"),
              top_customers=top.to_dict("records"), alerts=queue.to_dict("records"),
              risk_bands=risk.groupby(["risk_band", "is_suspicious"]).size().unstack(fill_value=0)
              .rename(columns={True: "suspicious", False: "legitimate"}).reset_index().to_dict("records"))
with open(os.path.join(OUT, "dashboard_data.json"), "w") as f:
    json.dump(bundle, f, indent=1, default=str)

# ---------------- PNG charts ----------------
BLUE, YEL, CYAN, GREY, INK = "#1F6FEB", "#E3B341", "#2BB3C0", "#9AA4AE", "#1B1F24"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#C9D1D9", "axes.titleweight": "bold", "axes.titlesize": 12})
SHORT = {"R01": "Structuring", "R02": "Rapid in-out", "R03": "Round amounts", "R04": "Activity spike",
         "R05": "FATF jurisdiction", "R06": "Dormant reactivation", "R07": "Fan-in"}
SUB = "Synthetic data · 400 customers · Jan–Jun 2026 · Built by Arman Serikkazy"

# 1) Overview dashboard image
fig = plt.figure(figsize=(14, 8), dpi=150)
fig.suptitle("AML Transaction Monitoring Dashboard", x=.04, ha="left", fontsize=18, fontweight="bold", color=INK)
fig.text(.04, .915, SUB, fontsize=10, color="#57606A")
kpis = [("Transactions", f"{m['n_transactions']:,}"), ("Alerts", f"{m['n_alerts']}"),
        ("Alerts per 1,000 txns", f"{m['alert_rate_per_1000_txn']}"),
        ("Alert precision", f"{m['alert_precision']*100:.0f}%"),
        ("Customer recall", f"{m['customer_recall']*100:.0f}%")]
for i, (k, v) in enumerate(kpis):
    ax = fig.add_axes([.04 + i * .19, .74, .17, .13]); ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fc="#F6F8FA", ec="#D0D7DE", transform=ax.transAxes))
    ax.text(.08, .62, v, fontsize=22, fontweight="bold", color=INK, transform=ax.transAxes)
    ax.text(.08, .2, k, fontsize=10, color="#57606A", transform=ax.transAxes)
ax1 = fig.add_axes([.17, .08, .32, .55])
r = by_rule.sort_values("alerts")
ax1.barh(r.rule_id + "  " + r.rule_id.map(SHORT), r.alerts, color=BLUE)
for y, v in enumerate(r.alerts):
    ax1.text(v + 1, y, str(v), va="center", fontsize=9)
ax1.set_title("Alerts by scenario", loc="left"); ax1.set_xlabel("Alerts")
ax2 = fig.add_axes([.57, .08, .4, .55])
x = pd.to_datetime(monthly.month).dt.strftime("%b")
ax2.bar(x, monthly.alerts, color=BLUE, label="Alerts")
ax2.bar(x, monthly.alerts - monthly.true_alerts, color=YEL, label="False positives (vs ground truth)")
ax2.set_title("Alerts per month", loc="left"); ax2.legend(frameon=False, fontsize=9, loc="upper left")
fig.savefig(os.path.join(IMG, "01_dashboard_overview.png"), facecolor="white"); plt.close(fig)

# 2) Rule performance
fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
e = by_rule
xx = np.arange(len(e)); w = .38
ax.bar(xx - w / 2, e.precision * 100, w, color=BLUE, label="Precision (flagged customers truly suspicious)")
ax.bar(xx + w / 2, e.recall_on_typology * 100, w, color=CYAN, label="Recall on target typology")
for i in range(len(e)):
    ax.text(xx[i] - w / 2, e.precision[i] * 100 + 1.5, f"{e.precision[i]*100:.0f}%", ha="center", fontsize=8)
    ax.text(xx[i] + w / 2, e.recall_on_typology[i] * 100 + 1.5, f"{e.recall_on_typology[i]*100:.0f}%", ha="center", fontsize=8)
ax.set_xticks(xx, [f"{a}\n{SHORT[a]}" for a in e.rule_id], fontsize=9)
ax.set_ylim(0, 115); ax.set_ylabel("%")
ax.set_title("Scenario performance vs injected ground truth", loc="left", fontsize=14, pad=28)
ax.text(0, 1.025, SUB, transform=ax.transAxes, fontsize=9, color="#57606A")
ax.legend(frameon=False, loc="upper right", fontsize=9, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(IMG, "02_rule_performance.png"), facecolor="white"); plt.close(fig)

# 3) Risk score separation + high-risk jurisdiction flows
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6), dpi=150, gridspec_kw={"width_ratios": [1, 1.1]})
bins = np.arange(0, 85, 5)
a.hist(risk.risk_score[~risk.is_suspicious], bins=bins, color=GREY, label="Legitimate customers")
a.hist(risk.risk_score[risk.is_suspicious], bins=bins, color=BLUE, alpha=.9, label="Injected suspicious customers")
a.axvline(60, color=INK, ls="--", lw=1); a.text(61, a.get_ylim()[1] * .9, "High-risk band ≥ 60", fontsize=9)
a.set_title("Customer risk score (KYC + rules + Isolation Forest)", loc="left"); a.set_xlabel("Risk score (0–100)")
a.set_ylabel("Customers"); a.legend(frameon=False, fontsize=9)
h = hr_flows.head(12).iloc[::-1]
b.barh(h.country, h.outbound_eur / 1000, color=BLUE, label="Outbound")
b.barh(h.country, h.inbound_eur / 1000, left=h.outbound_eur / 1000, color=YEL, label="Inbound")
b.set_title("Flows with FATF-listed jurisdictions (EUR k)", loc="left"); b.legend(frameon=False, fontsize=9)
for y, (_, rr) in enumerate(h.iterrows()):
    b.text(rr.total_eur / 1000 + 2, y, "black list" if rr.list == "FATF black list" else "", va="center", fontsize=8)
fig.text(.01, .01, SUB + " · FATF lists as of 30 Oct 2026 plenary", fontsize=9, color="#57606A")
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(os.path.join(IMG, "03_risk_and_jurisdictions.png"), facecolor="white"); plt.close(fig)

# ---------------- static HTML dashboard ----------------
tpl = open(os.path.join(os.path.dirname(__file__), "dashboard_template.html"), encoding="utf-8").read()
html = tpl.replace("/*__DATA__*/null", json.dumps(bundle, default=str))
with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8") as f:
    f.write(html)
print("wrote output/dashboard_data.json, screenshots-img/*.png, docs/index.html")
