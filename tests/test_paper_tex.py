"""Phase 7 helpers: number formatting for the manuscript and the paired bootstrap behind the XAI tables."""

import numpy as np
import pandas as pd

import scripts.make_paper_tex as mpt
import scripts.xai_tables as xt


def test_format_has_no_negative_zero_and_uses_text_minus():
    assert mpt.f(-0.0004, 2) == "0.00"
    assert mpt.f(-0.0004, 2, sign=True) == "+0.00"
    assert mpt.f(-1.234, 2) == "\\textminus{}1.23"
    assert mpt.f(float("nan")) == "--"
    assert mpt.ci(-0.07, 0.0041, 1, 100) == "\\textminus{}7.0 to 0.4"


def test_pm_and_p_values():
    assert mpt.pm("77.0 ± 1.1") == "77.0\\,$\\pm$\\,1.1"
    assert mpt.pm("nan") == "--"
    assert mpt.pval(0.0004) == "$<$0.001"
    assert mpt.pval(0.0123) == "0.012"


def _paired_frame(shift: float, n_groups: int = 60, per_group: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    ids = [f"img{i}" for i in range(n_groups * per_group)]
    groups = pd.Series(np.repeat(np.arange(n_groups), per_group), index=ids)
    b = pd.Series(rng.normal(0, 1, len(ids)), index=ids)
    a = b + shift + pd.Series(rng.normal(0, 0.05, len(ids)), index=ids)
    return a, b, groups


def test_paired_bootstrap_recovers_a_known_shift():
    a, b, groups = _paired_frame(0.3)
    r = xt.paired(a, b, groups, n_boot=500)
    assert abs(r["diff"] - 0.3) < 0.02
    assert r["lo"] < r["diff"] < r["hi"] and r["lo"] > 0.25
    assert r["p"] < 0.01 and r["n"] == len(a)


def test_paired_bootstrap_is_null_without_a_shift_and_drops_unpaired_images():
    a, b, groups = _paired_frame(0.0)
    a.iloc[:5] = np.nan  # images explained by only one method are not paired
    r = xt.paired(a, b, groups, n_boot=500)
    assert r["n"] == len(a) - 5
    assert r["lo"] < 0 < r["hi"] and r["p"] > 0.05
    assert xt.paired(a.iloc[:0], b.iloc[:0], groups, n_boot=10) == {}
