"""ShanghaiT2DM insulin and drug records -> time-stamped events (inputs only; no glucose is read).

Sources (data/external/shanghai/raw/Shanghai_T2DM/*.xls[x]); every record row carries a timestamp ('Date'):
  'Insulin dose - s.c.'             free text, one or more "<agent>, <N> IU" pairs
  'Insulin dose - i.v.'             infusion text containing "<N> IU Novolin R"
  'CSII - bolus insulin (...)'      pump bolus, IU (Novolin R = regular human insulin)
  'CSII - basal insulin (...)', '胰岛素泵基础量 (...)'   pump basal rate, IU/h ("temporarily suspend..." -> 0)
  'Non-insulin hypoglycemic agents' free text, comma-separated "<drug> <dose>"
Agents are classed by configs/shanghai_drug_classes.csv. Insulin: first matching rule (ordered). Oral drugs:
every matching class (combination tablets such as sitagliptin/metformin flag both classes).
Oral drug doses are NOT used (recorded doses contain obvious unit errors, e.g. "voglibose 0.2 g"); drugs enter
the models as binary indicators only.

Outputs:
  data/processed/shanghai_insulin_events.parquet
     sid, t, kind in {record_start, sc, iv, csii_bolus, csii_basal, drug}, agent, cls, iu (bolus IU), rate_iu_h (basal),
     rapid_frac, regular_frac, nph_frac, long_frac
  results/treatment/agent_audit.csv   every distinct agent string with its class and count (for audit)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/external/shanghai/raw/Shanghai_T2DM"
RULES = ROOT / "configs/shanghai_drug_classes.csv"
OUT = ROOT / "data/processed/shanghai_insulin_events.parquet"
AUDIT = ROOT / "results/treatment/agent_audit.csv"

SC_PAIR = re.compile(r"(?P<agent>[A-Za-z][A-Za-z0-9 /\-\.]*?)\s*,?\s*(?P<iu>\d+(?:\.\d+)?)\s*IU", re.I)
IU_ANY = re.compile(r"(\d+(?:\.\d+)?)\s*IU", re.I)
FRACS = ["rapid_frac", "regular_frac", "nph_frac", "long_frac"]
INSULIN_CLASSES = {"insulin_premix", "insulin_long", "insulin_rapid", "insulin_regular"}


def load_rules(path=RULES):
    R = pd.read_csv(path).sort_values("order")
    return [(re.compile(r.pattern, re.I), r.drug_class, {f: (float(getattr(r, f)) if pd.notna(getattr(r, f)) else 0.0)
                                                          for f in FRACS}) for r in R.itertuples()]


def classify_insulin(agent: str, rules):
    """First matching insulin rule -> (class, fractions); (None, None) if no insulin rule matches."""
    a = agent.lower().strip()
    for pat, cls, fr in rules:
        if cls in INSULIN_CLASSES and pat.search(a):
            return cls, fr
    return None, None


def classify_drugs(text: str, rules):
    """All non-insulin classes matched by one drug item."""
    a = text.lower()
    return sorted({cls for pat, cls, _ in rules if cls not in INSULIN_CLASSES and pat.search(a)})


def parse_sc(text: str):
    """'insulin glargine, 14 IU, Humulin 70/30, 12 IU' -> [('insulin glargine', 14.0), ('Humulin 70/30', 12.0)]"""
    return [(m.group("agent").strip(" ,"), float(m.group("iu"))) for m in SC_PAIR.finditer(str(text))]


def parse_iv(text: str):
    """Total IU in an i.v. infusion text (None if no IU amount, e.g. a misplaced header)."""
    v = [float(x) for x in IU_ANY.findall(str(text))]
    return sum(v) if v else None


def parse_rate(v):
    """Pump basal cell -> IU/h (suspension -> 0; unparseable -> None)."""
    s = str(v).strip().lower()
    if "suspend" in s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        return None


def column_roles(columns):
    roles = {}
    for c in columns:
        l = str(c).lower()
        if l.startswith("insulin dose - s.c"):
            roles[c] = "sc"
        elif l.startswith("insulin dose - i.v"):
            roles[c] = "iv"
        elif "bolus" in l and "csii" in l:
            roles[c] = "csii_bolus"
        elif ("basal" in l and "csii" in l) or "胰岛素泵基础量" in str(c):
            roles[c] = "csii_basal"
        elif l.startswith("non-insulin"):
            roles[c] = "drug"
    return roles


def file_events(d: pd.DataFrame, sid: str, rules, audit: list):
    cols = {c: str(c).lower() for c in d.columns}
    tcol = next(c for c, l in cols.items() if l.startswith("date"))
    d = d.assign(_t=pd.to_datetime(d[tcol], errors="coerce")).dropna(subset=["_t"])
    blank = dict.fromkeys(FRACS, 0.0)
    ev = [dict(sid=sid, t=d["_t"].min(), kind="record_start", agent=None, cls=None, iu=np.nan, rate_iu_h=np.nan, **blank)]

    def add_drug_text(t, text):
        for item in [x.strip() for x in str(text).split(",") if x.strip()]:
            cl = classify_drugs(item, rules)
            audit.append(dict(kind="drug", agent=item, cls="|".join(cl) or None))
            for c in cl:
                ev.append(dict(sid=sid, t=t, kind="drug", agent=item, cls=c, iu=np.nan, rate_iu_h=np.nan, **blank))

    for c, role in column_roles(d.columns).items():
        for t, v in zip(d["_t"], d[c]):
            if pd.isna(v) or str(v).strip() == "":
                continue
            if role == "sc":
                pairs = parse_sc(v)
                if not pairs:
                    audit.append(dict(kind="sc_unparsed", agent=str(v), cls=None))
                for agent, iu in pairs:
                    cls, fr = classify_insulin(agent, rules)
                    audit.append(dict(kind="sc", agent=agent, cls=cls))
                    ev.append(dict(sid=sid, t=t, kind="sc", agent=agent, cls=cls, iu=iu, rate_iu_h=np.nan,
                                   **(fr or blank)))
            elif role == "iv":
                iu = parse_iv(v)
                audit.append(dict(kind="iv" if iu is not None else "iv_unparsed", agent=str(v), cls="insulin_regular"))
                if iu is not None:
                    ev.append(dict(sid=sid, t=t, kind="iv", agent=str(v), cls="insulin_regular", iu=iu,
                                   rate_iu_h=np.nan, **blank))
            elif role == "csii_bolus":
                try:
                    iu = float(v)
                except ValueError:          # a drug name typed into the bolus column
                    audit.append(dict(kind="csii_bolus_text", agent=str(v), cls=None))
                    add_drug_text(t, v)
                    continue
                if iu > 0:
                    ev.append(dict(sid=sid, t=t, kind="csii_bolus", agent="Novolin R (CSII)", cls="insulin_regular",
                                   iu=iu, rate_iu_h=np.nan, **{**blank, "regular_frac": 1.0}))
            elif role == "csii_basal":
                r = parse_rate(v)
                audit.append(dict(kind="csii_basal" if r is not None else "csii_basal_unparsed", agent=str(v),
                                  cls="insulin_regular"))
                if r is not None:
                    ev.append(dict(sid=sid, t=t, kind="csii_basal", agent="Novolin R (CSII basal)",
                                   cls="insulin_regular", iu=np.nan, rate_iu_h=r, **blank))
            elif role == "drug":
                add_drug_text(t, v)
    return ev


def main(cohort="t2dm"):
    """cohort t1dm: treatment-aware additional analysis 1 (external transfer test) -> *_t1dm outputs."""
    global OUT, AUDIT
    raw = RAW if cohort == "t2dm" else RAW.parent / "Shanghai_T1DM"
    if cohort != "t2dm":
        OUT = ROOT / "data/processed/shanghai_t1dm_insulin_events.parquet"
        AUDIT = ROOT / "results/treatment/t1dm/agent_audit.csv"
    rules = load_rules()
    events, audit = [], []
    for f in sorted(raw.glob("*.xls*")):
        sid = re.sub(r"\.xlsx?$", "", f.name)
        events += file_events(pd.read_excel(f), sid, rules, audit)
    E = pd.DataFrame(events).sort_values(["sid", "t", "kind"]).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    E.to_parquet(OUT, index=False)
    A = (pd.DataFrame(audit).fillna({"cls": "UNCLASSIFIED"}).value_counts(["kind", "agent", "cls"])
         .rename("n").reset_index().sort_values(["kind", "n"], ascending=[True, False]))
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    A.to_csv(AUDIT, index=False, encoding="utf-8")
    summ = E.groupby(["kind", "cls"], dropna=False).agg(n=("sid", "size"), files=("sid", "nunique"))
    print(summ.to_string())
    print("unclassified s.c. agents:", sorted(A[(A.kind == "sc") & (A.cls == "UNCLASSIFIED")].agent.unique()))
    print("unparsed:", A[A.kind.str.endswith(("unparsed", "_text"))][["kind", "agent", "n"]].to_string(index=False))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "t2dm"))
