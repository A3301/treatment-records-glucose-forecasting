"""Unit tests for Paper 2 insulin modules on synthetic inputs (no ShanghaiT2DM glucose involved).
Run: .venv\\Scripts\\python.exe tests\\test_m2_insulin.py   (or pytest)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "m2"))
import insulin_events as ie  # noqa: E402
import insulin_pk as pk  # noqa: E402

SYN = {"ke": 0.138, "VI": 0.12, "tmax_rapid": 60.0, "tmax_regular": 120.0, "tmax_nph": 300.0}  # synthetic values


def test_parse_sc():
    assert ie.parse_sc("insulin glargine, 14 IU, Humulin 70/30, 12 IU") == [("insulin glargine", 14.0),
                                                                             ("Humulin 70/30", 12.0)]
    assert ie.parse_sc("Humulin 70/30  8 IU") == [("Humulin 70/30", 8.0)]
    assert ie.parse_sc("insulin aspart 70/30, 14 IU") == [("insulin aspart 70/30", 14.0)]
    assert ie.parse_sc("nothing here") == []


def test_parse_iv_rate():
    assert ie.parse_iv("500ml 0.9% sodium chloride, 15 IU Novolin R, 10 ml 10% potassium chloride") == 15.0
    assert ie.parse_iv("CSII - basal insulin (Novolin R, IU / H)") is None
    assert ie.parse_rate("temporarily suspend insulin delivery") == 0.0
    assert ie.parse_rate("0.45") == 0.45
    assert ie.parse_rate("abc") is None


def test_classify():
    rules = ie.load_rules()
    cases = {"insulin aspart 70/30": ("insulin_premix", 0.30, 0.0, 0.70),
             "Novolin 30R": ("insulin_premix", 0.0, 0.30, 0.70),
             "Gansulin 40R": ("insulin_premix", 0.0, 0.40, 0.60),
             "SciLin M30": ("insulin_premix", 0.0, 0.30, 0.70),
             "insulin glarigine": ("insulin_long", 0, 0, 0),
             "insulin glulisine": ("insulin_rapid", 1.0, 0, 0),
             "Novolin R": ("insulin_regular", 0, 1.0, 0),
             "Gansulin R": ("insulin_regular", 0, 1.0, 0)}
    for a, (cls, r, g, n) in cases.items():
        c, fr = ie.classify_insulin(a, rules)
        assert c == cls, (a, c)
        assert np.allclose([fr["rapid_frac"], fr["regular_frac"], fr["nph_frac"]], [r, g, n]), a
    assert ie.classify_drugs("sitagliptinphosphate/metforminhydrochloride tablets 50 mg / 500 mg", rules) == ["biguanide", "dpp4"]
    assert ie.classify_drugs("voglibose 0.2 g", rules) == ["agi"]


def test_unit_appearance_integrates_to_one():
    t = np.linspace(0, 5000, 500001)
    for tau in (20.0, 60.0, 250.0):
        assert abs(np.trapezoid(pk.appearance(t, tau), t) - 1) < 1e-4


def test_closed_form_matches_rk4():
    taus = pk.class_taus(SYN)
    grid = np.arange(-180, 121, 5.0)
    doses = [(-200.0, 10, 0.0, 0.3, 0.7), (-15.0, 6, 1.0, 0.0, 0.0), (10.0, 4, 0.0, 1.0, 0.0)]
    a = pk.exo_concentration(grid, doses, 0.5 / 60, 70.0, SYN, taus)
    b = pk.rk4_reference(grid, doses, 0.5 / 60, 70.0, SYN, taus, dt=0.05, t_start=-300.0)
    assert np.max(np.abs(a - b)) < 1e-3 * max(1.0, np.max(a)), np.max(np.abs(a - b))


def test_peak_matches_target_tmax():
    for c in pk.COMPONENTS:
        tau = pk.tau_for_peak(SYN[f"tmax_{c}"], SYN["ke"])
        assert abs(pk.plasma_peak_time(tau, SYN["ke"]) - SYN[f"tmax_{c}"]) < 0.5


def test_future_dose_has_no_effect_before_it():
    grid = np.arange(-180, 121, 5.0)
    a = pk.exo_concentration(grid, [(10.0, 8, 1, 0, 0)], 0.0, 70.0, SYN)
    assert np.all(a[grid <= 10] == 0) and a[-1] > 0


def test_steady_state_basal():
    a = pk.exo_concentration(np.array([0.0]), [], 1.0 / 60, 80.0, SYN)
    assert abs(a[0] - 1000 * (1 / 60 / SYN["ke"]) / (SYN["VI"] * 80)) < 1e-9


if __name__ == "__main__":
    n = 0
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f(); n += 1; print("ok", name)
    print(f"{n} tests passed")
