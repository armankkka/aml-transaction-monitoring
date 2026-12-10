"""
Step 1 - Generate a SYNTHETIC banking dataset with injected money-laundering
typologies (the "ground truth" used later to evaluate the detection rules).

Outputs (in data/):
  customers.csv      - KYC-style customer profiles
  counterparties.csv - external parties customers transact with
  transactions.csv   - ~40k transactions, each labelled with a typology or NONE

Design notes
------------
* Normal behaviour is driven by each customer's KYC profile (segment,
  occupation, expected monthly turnover).
* Seven typologies are injected into a disjoint set of customers.
* Deliberate "legitimate noise" is added (cash-heavy restaurants, family
  remittances to grey-list countries, one-off property sales...) so that the
  rules generate realistic false positives.
* A few typology cases are deliberately "evasive" (e.g. cash deposits at
  EUR 6.5-7.9k instead of just under 10k) so that recall is not trivially 100%.
"""
from __future__ import annotations

import os
from datetime import timedelta

import numpy as np
import pandas as pd

from config import (SEED, START, END, N_INDIVIDUALS, N_BUSINESSES,
                    FATF_BLACK, FATF_GREY)

rng = np.random.default_rng(SEED)
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
DAYS = (END - START).days + 1

# --------------------------------------------------------------------------
# 1. Customers (KYC profiles)
# --------------------------------------------------------------------------
IND_OCCUPATIONS = {  # occupation: (weight, median monthly turnover EUR)
    "Employee": (0.50, 3200), "Student": (0.14, 900), "Self-employed": (0.12, 4500),
    "Retired": (0.10, 2200), "Healthcare worker": (0.08, 3800),
    "Unemployed": (0.03, 800), "Company director": (0.03, 9000),
}
BUS_TYPES = {  # business type: (weight, median monthly turnover, cash intensive?)
    "Restaurant / cafe": (0.18, 45000, True), "Retail shop": (0.18, 38000, True),
    "IT consultancy": (0.14, 60000, False), "Construction": (0.12, 90000, False),
    "Import / export": (0.10, 120000, False), "Car wash": (0.06, 18000, True),
    "Professional services": (0.12, 50000, False),
    "Money service business": (0.04, 150000, True),
    "Online retailer": (0.06, 70000, False),
}
FIRST = ["Aoife", "Sean", "Ciara", "Conor", "Niamh", "Liam", "Saoirse", "Cian",
         "Emma", "Jack", "Anna", "Piotr", "Marta", "Lukas", "Elena", "Ravi",
         "Priya", "Chen", "Wei", "Ana", "Joao", "Ola", "Tomas", "Ivana", "Sofia",
         "Daniel", "Grace", "Oisin", "Roisin", "Mateo", "Aisling", "Darragh"]
LAST = ["Murphy", "Kelly", "O'Brien", "Walsh", "Byrne", "Ryan", "O'Connor",
        "Doyle", "McCarthy", "Nowak", "Kowalski", "Silva", "Kumar", "Li", "Garcia",
        "Novak", "Horvath", "Petrov", "Smith", "Brennan", "Lynch", "Quinn",
        "Fitzgerald", "Nolan", "Moran", "Daly"]
BUS_SUFFIX = ["Ltd", "Trading Ltd", "Services Ltd", "Group Ltd", "& Co"]
BUS_WORDS = ["Liffey", "Shannon", "Emerald", "Harbour", "Celtic", "Atlantic",
             "Phoenix", "Granite", "Oak", "Northside", "Corrib", "Kestrel",
             "Copper", "Lantern", "Summit", "Clover", "Beacon", "Willow"]


def pick(d: dict) -> str:
    keys = list(d)
    w = np.array([v[0] for v in d.values()], dtype=float)
    return keys[rng.choice(len(keys), p=w / w.sum())]


def residence_country() -> str:
    # Mostly Irish residents, some EU and non-EU nationals living in Ireland
    return rng.choice(["IE", "PL", "LT", "ES", "SK", "GB", "IN", "BR", "NG", "CN", "KZ"],
                      p=[.70, .06, .03, .03, .02, .04, .04, .03, .02, .02, .01])


customers = []
for i in range(N_INDIVIDUALS + N_BUSINESSES):
    is_bus = i >= N_INDIVIDUALS
    if is_bus:
        occ = pick(BUS_TYPES)
        _, med, cash_int = BUS_TYPES[occ]
        name = f"{rng.choice(BUS_WORDS)} {occ.split(' /')[0].split(' ')[0]} {rng.choice(BUS_SUFFIX)}"
        country = "IE" if rng.random() < 0.9 else rng.choice(["GB", "DE", "NL"])
    else:
        occ = pick(IND_OCCUPATIONS)
        med = IND_OCCUPATIONS[occ][1]
        cash_int = False
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        country = residence_country()
    turnover = float(np.round(med * rng.lognormal(0, 0.35), -1))
    pep = bool(rng.random() < 0.015)
    # Simple KYC risk rating, as an onboarding team would assign it
    pts = 0
    pts += 2 if occ in ("Money service business",) else 0
    pts += 1 if cash_int else 0
    pts += 1 if country not in ("IE", "GB", "DE", "NL", "PL", "LT", "ES", "SK") else 0
    pts += 2 if pep else 0
    pts += 1 if occ in ("Import / export", "Company director", "Unemployed") else 0
    rating = "High" if pts >= 2 else ("Medium" if pts == 1 else "Low")
    opened = START - timedelta(days=int(rng.integers(120, 3650)))
    customers.append(dict(
        customer_id=f"C{i+1:04d}", account_id=f"IE{rng.integers(10,99)}BANK{93_000_000+i:08d}",
        name=name, segment="Business" if is_bus else "Individual", occupation=occ,
        residence_country=country, pep=pep, kyc_risk_rating=rating,
        expected_monthly_turnover=turnover, cash_intensive=cash_int,
        account_opened=opened.date().isoformat(),
    ))
cust = pd.DataFrame(customers)

# --------------------------------------------------------------------------
# 2. Counterparties (external payers / payees)
# --------------------------------------------------------------------------
CP_COUNTRIES = ["IE"] * 60 + ["GB"] * 8 + ["DE"] * 5 + ["FR"] * 4 + ["NL"] * 4 + \
               ["PL"] * 4 + ["LT"] * 2 + ["ES"] * 3 + ["US"] * 4 + ["CN"] * 3 + ["IN"] * 2 + ["AE"] * 2 + ["TR"] * 1
cps = []
for j in range(1500):
    cps.append(dict(counterparty_id=f"P{j+1:05d}", country=rng.choice(CP_COUNTRIES),
                    name=f"{rng.choice(BUS_WORDS)} {rng.choice(['Supplies','Holdings','Foods','Tech','Motors','Logistics','Property','Media'])} {rng.choice(BUS_SUFFIX)}"
                    if rng.random() < .5 else f"{rng.choice(FIRST)} {rng.choice(LAST)}"))
# Extra counterparties located in FATF grey/black-list jurisdictions
HR_CODES = list(FATF_GREY) + list(FATF_BLACK)
for k, c in enumerate(HR_CODES * 4):
    cps.append(dict(counterparty_id=f"P{len(cps)+1:05d}", country=c,
                    name=f"{rng.choice(BUS_WORDS)} {rng.choice(['Trading','General Trading','Exchange','Import'])} {rng.choice(['LLC','Co','Ltd'])}"))
cp = pd.DataFrame(cps)
cp_local = cp[~cp.country.isin(HR_CODES)].counterparty_id.to_numpy()
cp_by_country = cp.groupby("country").counterparty_id.apply(list).to_dict()
cp_country = dict(zip(cp.counterparty_id, cp.country))
cp_name = dict(zip(cp.counterparty_id, cp.name))

# --------------------------------------------------------------------------
# 3. Transaction helpers
# --------------------------------------------------------------------------
rows: list[dict] = []


def add(cid, ts, direction, amount, channel, cp_id, typology="NONE"):
    rows.append(dict(timestamp=ts, customer_id=cid, direction=direction,
                     amount_eur=round(float(amount), 2), channel=channel,
                     counterparty_id=cp_id, typology=typology))


def rand_ts(day_from=0, day_to=DAYS - 1):
    d = int(rng.integers(day_from, day_to + 1))
    return START + timedelta(days=d, hours=int(rng.integers(7, 22)), minutes=int(rng.integers(0, 60)))


def local_cp():
    return rng.choice(cp_local)


# --------------------------------------------------------------------------
# 4. Choose which customers carry which typology (disjoint sets)
# --------------------------------------------------------------------------
ind_ids = cust[cust.segment == "Individual"].customer_id.tolist()
bus_ids = cust[cust.segment == "Business"].customer_id.tolist()
rng.shuffle(ind_ids); rng.shuffle(bus_ids)
assign = {}
plan = [("STRUCTURING", 9, 3), ("MULE", 12, 0), ("ROUND", 5, 5), ("SPIKE", 7, 3),
        ("HIGH_RISK_GEO", 6, 4), ("DORMANT", 8, 0), ("FAN_IN", 9, 0)]
ii = bi = 0
for typ, n_ind, n_bus in plan:
    for _ in range(n_ind):
        assign[ind_ids[ii]] = typ; ii += 1
    for _ in range(n_bus):
        assign[bus_ids[bi]] = typ; bi += 1
# Legitimate customers that will create realistic false positives
legit_ind = ind_ids[ii:]; legit_bus = bus_ids[bi:]
legit_dormant = set(legit_ind[:10])            # dormant, then wake up legitimately
legit_remit = set(legit_ind[10:28])            # family remittances to grey-list countries
legit_windfall = set(legit_ind[28:34])         # one-off property sale / inheritance
legit_savings = set(legit_ind[34:44])          # round-amount savings transfers
cash_bus = [b for b in legit_bus if cust.set_index("customer_id").at[b, "cash_intensive"]]
legit_cash_heavy = set(cash_bus[:6])           # cash-heavy restaurants/shops
cust["typology"] = cust.customer_id.map(assign).fillna("NONE")

dormant_all = {c for c, t in assign.items() if t == "DORMANT"} | legit_dormant

# --------------------------------------------------------------------------
# 5. Normal (legitimate) behaviour for everyone
# --------------------------------------------------------------------------
months = pd.date_range(START, END, freq="MS")
C = cust.set_index("customer_id")
for cid, c in C.iterrows():
    T = c.expected_monthly_turnover
    active_from = 0
    if cid in dormant_all:
        active_from = DAYS  # no normal activity at all -> dormant account
    for m in months:
        m0 = (m - START).days
        m1 = min(m0 + m.days_in_month - 1, DAYS - 1)
        if m0 < active_from:
            continue
        if c.segment == "Individual":
            # Monthly income (salary, pension, grant, self-employed invoices)
            if c.occupation in ("Employee", "Healthcare worker", "Company director", "Retired"):
                add(cid, START + timedelta(days=min(m0 + 24, m1), hours=9), "IN",
                    T * rng.uniform(.75, .9), "SEPA", f"EMP-{cid}")
            elif c.occupation == "Self-employed":
                for _ in range(rng.integers(2, 5)):
                    add(cid, rand_ts(m0, m1), "IN", T * rng.uniform(.15, .4), "SEPA", local_cp())
            else:  # students / unemployed: small transfers, part-time pay
                for _ in range(rng.integers(1, 3)):
                    add(cid, rand_ts(m0, m1), "IN", T * rng.uniform(.3, .6), "SEPA", local_cp())
            # Spending: card purchases, rent/bills, ATM withdrawals, P2P
            for _ in range(rng.poisson(9)):
                add(cid, rand_ts(m0, m1), "OUT", min(rng.lognormal(3.4, .8), T * .3), "CARD", local_cp())
            add(cid, START + timedelta(days=m0 + 1, hours=8), "OUT", T * rng.uniform(.25, .4), "SEPA", f"LL-{cid}")
            for _ in range(rng.integers(0, 3)):
                add(cid, rand_ts(m0, m1), "OUT", rng.choice([50, 100, 150, 200, 300]), "CASH_WITHDRAWAL", "ATM")
            for _ in range(rng.poisson(1)):
                add(cid, rand_ts(m0, m1), rng.choice(["IN", "OUT"]), rng.lognormal(4, .7), "INSTANT", local_cp())
        else:
            # Business: customer receipts, cash takings, suppliers, payroll
            n_in = rng.poisson(14)
            cash_share = .35 if c.cash_intensive else 0
            for _ in range(n_in):
                add(cid, rand_ts(m0, m1), "IN", T * (1 - cash_share) / max(n_in, 1) * rng.uniform(.5, 1.5),
                    rng.choice(["SEPA", "CARD_SETTLEMENT"]), local_cp())
            if c.cash_intensive:
                n_cash = rng.integers(4, 9)
                for _ in range(n_cash):
                    add(cid, rand_ts(m0, m1), "IN", min(T * cash_share / n_cash * rng.uniform(.6, 1.4), 7500),
                        "CASH_DEPOSIT", "BRANCH")
            for _ in range(rng.poisson(9)):
                add(cid, rand_ts(m0, m1), "OUT", T * .55 / 9 * rng.uniform(.4, 1.6), "SEPA", local_cp())
            add(cid, START + timedelta(days=min(m0 + 27, m1), hours=10), "OUT", T * rng.uniform(.25, .35),
                "SEPA", f"PAYROLL-{cid}")
            if c.occupation == "Import / export":
                for _ in range(rng.integers(1, 4)):
                    add(cid, rand_ts(m0, m1), "OUT", T * rng.uniform(.05, .15), "SWIFT",
                        rng.choice(cp_by_country["CN"] + cp_by_country["US"] + cp_by_country["TR"]))

# --------------------------------------------------------------------------
# 6. Legitimate behaviour that LOOKS suspicious (source of false positives)
# --------------------------------------------------------------------------
for cid in sorted(legit_cash_heavy):      # busy restaurant banking weekend takings
    for m in months:
        m0 = (m - START).days
        if rng.random() < .35:
            for _ in range(rng.integers(2, 4)):
                add(cid, rand_ts(m0, m0 + 25), "IN", rng.uniform(8200, 9800), "CASH_DEPOSIT", "BRANCH")
for cid in sorted(legit_remit):           # family support to Kenya / Vietnam / Nepal / Lebanon
    dest = rng.choice(["KE", "VN", "NP", "LB"])
    pay = cp_by_country[dest][0]
    big = rng.random() < .3
    for m in months:
        m0 = (m - START).days
        add(cid, rand_ts(m0, m0 + 27), "OUT", rng.uniform(1800, 3200) if big else rng.uniform(200, 700),
            "SWIFT", pay)
for cid in sorted(legit_windfall):        # one-off house sale / inheritance, then deposit for new home
    d = int(rng.integers(20, 150))
    amt = rng.uniform(60000, 250000)
    add(cid, rand_ts(d, d), "IN", amt, "SEPA", local_cp())
    add(cid, rand_ts(d + 3, d + 20), "OUT", amt * rng.uniform(.3, .9), "SEPA", local_cp())
for cid in sorted(legit_savings):         # round transfers to own savings / credit union
    for m in months:
        if rng.random() < .6:
            m0 = (m - START).days
            add(cid, rand_ts(m0, m0 + 27), "OUT", float(rng.choice([1000, 2000, 3000, 5000])), "SEPA", f"SAV-{cid}")
for cid in sorted(legit_dormant):         # dormant account, owner returns and uses it lightly
    d = int(rng.integers(120, 160))
    for _ in range(rng.integers(2, 6)):
        add(cid, rand_ts(d, min(d + 25, DAYS - 1)), rng.choice(["IN", "OUT"]),
            rng.uniform(100, 1500) if rng.random() < .7 else rng.uniform(3000, 6000), "SEPA", local_cp())
# A couple of busy small businesses legitimately receive many small payments
for cid in legit_bus[-6:]:
    d = int(rng.integers(0, DAYS - 10))
    for _ in range(rng.integers(20, 35)):
        add(cid, rand_ts(d, d + 6), "IN", rng.uniform(40, 400), "INSTANT", local_cp())

# --------------------------------------------------------------------------
# 7. Inject money-laundering typologies (ground truth)
# --------------------------------------------------------------------------
for cid, typ in assign.items():
    c = C.loc[cid]
    T = c.expected_monthly_turnover
    evasive = rng.random() < .2       # ~20% of cases try harder to stay under the radar
    if typ == "STRUCTURING":
        d0 = int(rng.integers(5, DAYS - 50))
        if evasive:   # smaller deposits spread over ~6 weeks
            for _ in range(rng.integers(4, 7)):
                add(cid, rand_ts(d0, d0 + 42), "IN", rng.uniform(6500, 7900), "CASH_DEPOSIT", "BRANCH", typ)
        else:         # several deposits just under EUR 10k within ~3 weeks
            for _ in range(rng.integers(4, 9)):
                add(cid, rand_ts(d0, d0 + 20), "IN", rng.uniform(9000, 9950), "CASH_DEPOSIT", "BRANCH", typ)
        add(cid, rand_ts(d0 + 21, d0 + 45), "OUT", rng.uniform(15000, 40000), "SWIFT",
            rng.choice(cp_by_country["AE"] + cp_by_country["GB"]), typ)
    elif typ == "MULE":
        for _ in range(rng.integers(1, 4)):          # 1-3 "rounds" of pass-through
            d0 = int(rng.integers(5, DAYS - 5))
            total = rng.uniform(3000, 8000) if evasive else rng.uniform(12000, 45000)
            parts = rng.dirichlet(np.ones(rng.integers(2, 6))) * total
            for p in parts:
                add(cid, START + timedelta(days=d0, hours=int(rng.integers(8, 20))), "IN", p,
                    rng.choice(["SEPA", "INSTANT"]), local_cp(), typ)
            out_cp = rng.choice(cp_by_country[rng.choice(["LT", "GB", "AE", "TR"])] if rng.random() < .6
                                else cp_local)
            add(cid, START + timedelta(days=d0 + int(rng.integers(0, 2)), hours=21), "OUT",
                total * rng.uniform(.9, .98), rng.choice(["SWIFT", "INSTANT"]), out_cp, typ)
    elif typ == "ROUND":
        d0 = int(rng.integers(5, DAYS - 40))
        n = rng.integers(2, 4) if evasive else rng.integers(3, 7)
        for _ in range(n):
            add(cid, rand_ts(d0, d0 + 28), "OUT", float(rng.choice([5000, 10000, 15000, 20000, 25000])),
                rng.choice(["SWIFT", "SEPA"]), rng.choice(cp_by_country[rng.choice(["AE", "CN", "TR", "GB"])]), typ)
        add(cid, rand_ts(d0, d0 + 3), "IN", n * 15000, "SEPA", local_cp(), typ)
    elif typ == "SPIKE":
        m = months[rng.integers(1, len(months))]
        m0 = (m - START).days
        mult = rng.uniform(2.2, 2.8) if evasive else rng.uniform(5, 12)
        total = T * mult
        for p in rng.dirichlet(np.ones(rng.integers(3, 7))) * total:
            add(cid, rand_ts(m0, m0 + 25), "IN", p, "SEPA", local_cp(), typ)
        for p in rng.dirichlet(np.ones(rng.integers(2, 4))) * total * .85:
            add(cid, rand_ts(m0 + 2, m0 + 27), "OUT", p, rng.choice(["SEPA", "SWIFT"]), local_cp(), typ)
    elif typ == "HIGH_RISK_GEO":
        black = rng.random() < .3
        codes = list(FATF_BLACK) if black else ["SY", "YE", "VE", "IQ", "LB", "VG", "HT"]
        for _ in range(rng.integers(2, 6)):
            dest = rng.choice(codes)
            amt = rng.uniform(900, 2000) if evasive else rng.uniform(3000, 25000)
            add(cid, rand_ts(), rng.choice(["IN", "OUT"]), amt, "SWIFT", rng.choice(cp_by_country[dest]), typ)
    elif typ == "DORMANT":
        d0 = int(rng.integers(120, DAYS - 25))   # no activity for 4+ months, then...
        total = rng.uniform(20000, 80000)
        for p in rng.dirichlet(np.ones(rng.integers(2, 5))) * total:
            add(cid, rand_ts(d0, d0 + 10), "IN", p, rng.choice(["SEPA", "SWIFT"]), local_cp(), typ)
        for p in rng.dirichlet(np.ones(rng.integers(2, 4))) * total * .9:
            add(cid, rand_ts(d0 + 2, d0 + 20), "OUT", p, rng.choice(["SEPA", "SWIFT", "CASH_WITHDRAWAL"]),
                local_cp(), typ)
    elif typ == "FAN_IN":
        d0 = int(rng.integers(5, DAYS - 25))
        span = 21 if evasive else 6
        senders = rng.choice(cp_local, size=int(rng.integers(12, 30)), replace=False)
        total = 0
        for s in senders:
            a = rng.uniform(150, 1800); total += a
            add(cid, rand_ts(d0, d0 + span), "IN", a, "INSTANT", s, typ)
        add(cid, rand_ts(d0 + span, d0 + span + 3), "OUT", total * .92, "SWIFT",
            rng.choice(cp_by_country["GB"] + cp_by_country["AE"]), typ)

# --------------------------------------------------------------------------
# 8. Assemble and save
# --------------------------------------------------------------------------
tx = pd.DataFrame(rows)
tx = tx[(tx.timestamp >= START) & (tx.timestamp <= END)].sort_values("timestamp").reset_index(drop=True)
tx.insert(0, "txn_id", [f"T{i+1:06d}" for i in range(len(tx))])


def cp_ctry(x):
    if x in cp_country:
        return cp_country[x]
    return "IE"   # internal counterparties (employer, landlord, payroll, ATM, branch)


tx["counterparty_country"] = tx.counterparty_id.map(cp_ctry)
tx["counterparty_name"] = tx.counterparty_id.map(lambda x: cp_name.get(x, x.split("-")[0]))
tx["is_suspicious"] = tx.typology != "NONE"

os.makedirs(DATA_DIR, exist_ok=True)
cust.to_csv(os.path.join(DATA_DIR, "customers.csv"), index=False)
cp.to_csv(os.path.join(DATA_DIR, "counterparties.csv"), index=False)
tx.to_csv(os.path.join(DATA_DIR, "transactions.csv"), index=False)
print(f"customers: {len(cust)} | suspicious customers: {(cust.typology!='NONE').sum()}")
print(f"transactions: {len(tx):,} | suspicious transactions: {tx.is_suspicious.sum():,}")
print(cust.typology.value_counts().to_string())
