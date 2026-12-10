"""
Shared configuration for the AML transaction monitoring demo.

Everything in this project is SYNTHETIC. No real customer, bank or
transaction data is used anywhere.
"""
from datetime import datetime

SEED = 42

# Simulation window (6 months of synthetic activity)
START = datetime(2026, 1, 1)
END = datetime(2026, 6, 30, 23, 59)

N_INDIVIDUALS = 320
N_BUSINESSES = 80

# FATF lists as published after the FATF Plenary of 30 October 2026
# Source: https://www.fatf-gafi.org/en/publications/Fatfgeneral/outcomes-fatf-plenary-october-2026.html
# "Black list" = High-risk jurisdictions subject to a call for action
FATF_BLACK = {
    "KP": "North Korea (DPRK)",
    "IR": "Iran",
    "MM": "Myanmar",
}
# "Grey list" = Jurisdictions under increased monitoring (18 after Oct 2026)
FATF_GREY = {
    "AO": "Angola",
    "BO": "Bolivia",
    "BA": "Bosnia and Herzegovina",
    "CM": "Cameroon",
    "HT": "Haiti",
    "IQ": "Iraq",
    "KE": "Kenya",
    "KW": "Kuwait",
    "LA": "Lao PDR",
    "LB": "Lebanon",
    "NP": "Nepal",
    "PG": "Papua New Guinea",
    "SS": "South Sudan",
    "SY": "Syria",
    "VE": "Venezuela",
    "VN": "Vietnam",
    "VG": "Virgin Islands (UK)",
    "YE": "Yemen",
}
HIGH_RISK = {**FATF_BLACK, **FATF_GREY}

# Ordinary (non-listed) countries used for customers and counterparties
COUNTRY_NAMES = {
    "IE": "Ireland", "GB": "United Kingdom", "DE": "Germany", "FR": "France",
    "PL": "Poland", "ES": "Spain", "LT": "Lithuania", "SK": "Slovakia",
    "NL": "Netherlands", "US": "United States", "IN": "India", "BR": "Brazil",
    "NG": "Nigeria", "CN": "China", "KZ": "Kazakhstan", "AE": "United Arab Emirates",
    "TR": "Turkey", **HIGH_RISK,
}

# Human-readable typology names (ground truth labels)
TYPOLOGIES = {
    "STRUCTURING": "Structuring / smurfing (cash just under EUR 10k)",
    "MULE": "Rapid in-out / pass-through (mule) account",
    "ROUND": "Repeated round-amount transfers",
    "SPIKE": "Sudden activity spike vs customer profile",
    "HIGH_RISK_GEO": "Flows to/from FATF-listed jurisdictions",
    "DORMANT": "Dormant account suddenly reactivated",
    "FAN_IN": "Many-to-one fan-in (collection account)",
}
