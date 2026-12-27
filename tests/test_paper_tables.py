"""make_paper_tables on synthetic run folders: E1 picks the best post-hoc map and gets the direction right,
E3 pairs seeds and decides non-inferiority from the bootstrap bound."""

import json

import numpy as np
import pandas as pd
import pytest

import scripts.make_paper_tables as mpt

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def fake_run(d, y, groups, correct_rate, seed):
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True)
    logits = rng.normal(0, 1, (len(y), len(CLASSES)))
    hit = rng.random(len(y)) < correct_rate
    logits[np.arange(len(y)), np.where(hit, y, (y + 1) % len(CLASSES))] += 6.0
    frame = pd.DataFrame({"image_id": [f"im{i}" for i in range(len(y))], "group_id": groups, "y": y,
                          **{f"logit_{c}": logits[:, k] for k, c in enumerate(CLASSES)}})
    frame.to_parquet(d / "preds_test.parquet")
    unit = {"temperature": 1.0, "bias": {c: 0.0 for c in CLASSES}}
    (d / "calibration.json").write_text(json.dumps({"scalers": {"bcts_bal": unit, "bcts": unit}}))
    (d / "metrics.json").write_text(json.dumps({"test": {}}))


def xai_records(d, images, groups, methods, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for m, (road, srg) in methods.items():
        for i, g in zip(images, groups):
            rows.append({"set": "ham_test", "image_id": i, "group_id": g, "method": m,
                         "road_gap": road + rng.normal(0, 0.02), "srg_blur_p16": srg + rng.normal(0, 0.02)})
    (d / "xai").mkdir()
    pd.DataFrame(rows).to_parquet(d / "xai" / "main_shard_00000.parquet")


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(mpt, "RUNS", tmp_path)
    rng = np.random.default_rng(0)
    n = 400
    y, groups = rng.integers(0, len(CLASSES), n), np.arange(n) // 2
    p2 = tmp_path / "phase2"
    for s in (1, 2, 3):
        fake_run(p2 / f"bb-swin-ham-s{s}", y, groups, 0.80, seed=10 + s)
        fake_run(p2 / f"scope-swin-ham-s{s}", y, groups, 0.80, seed=20 + s)
    fake_run(p2 / "bb-convnext-ham-s1", y, groups, 0.90, seed=31)
    fake_run(p2 / "scope-convnext-ham-s1", y, groups, 0.60, seed=32)
    ids = [f"im{i}" for i in range(n)]
    xai_records(p2 / "scope-swin-ham-s1", ids, groups,
                {"scope": (0.30, 0.10), "gradcam_post": (0.20, 0.15), "attnlrp": (0.25, 0.12),
                 "center_gaussian": (0.90, 0.90)}, seed=1)
    xai_records(p2 / "bb-swin-ham-s1", ids, groups, {"gradcam_post": (0.22, 0.20), "smoothgrad": (0.10, 0.05)}, seed=2)
    return tmp_path


def test_e1_best_posthoc_and_direction(runs, tmp_path):
    numbers = {}
    notes = mpt.e1({}, numbers, tmp_path, n_boot=300)
    res = numbers["e1"]["results"]
    same = res["ham/swin/ham_test/road_gap/same SCOPE model"]
    assert same["best_posthoc"] == "attnlrp"  # the control (centre Gaussian) is never "best post-hoc"
    assert same["superior"] and abs(same["diff"] - 0.05) < 0.01
    twin = res["ham/swin/ham_test/srg_blur_p16/black-box twin"]
    assert twin["best_posthoc"] == "gradcam_post" and not twin["superior"] and twin["diff"] < 0
    assert any("convnext" in n for n in notes)  # no XAI records for ConvNeXt: noted, not an error


def test_e3_pools_seeds_and_flags_inferiority(runs, tmp_path):
    numbers = {}
    mpt.e3({}, numbers, tmp_path, n_boot=300)
    res = numbers["e3"]["results"]
    assert {"ham/swin/s1", "ham/swin/s2", "ham/swin/s3", "ham/swin/pooled", "ham/convnext/s1"} <= set(res)
    pooled = res["ham/swin/pooled"]
    assert np.isclose(pooled["diff"], np.mean([res[f"ham/swin/s{s}"]["diff"] for s in (1, 2, 3)]))
    assert not res["ham/convnext/s1"]["noninferior"] and res["ham/convnext/s1"]["hi"] < 0
    assert set(numbers["e3"]["p_holm"]) == {"ham/swin", "ham/convnext"}


def test_loso_reports_the_held_out_source(runs, tmp_path):
    rng = np.random.default_rng(3)
    n = 300
    y, groups = rng.integers(0, len(CLASSES), n), np.arange(n) // 3
    for m, rate in (("bb", 0.8), ("scope", 0.7)):
        d = tmp_path / "phase3" / f"{m}-swin-isic19-loso-ham"
        fake_run(d, y, groups, rate, seed=40 + len(m))
        (d / "preds_test.parquet").rename(d / "preds_holdout_ham.parquet")
        fake_run(d.with_name(d.name + "-tmp"), y, groups, rate + 0.1, seed=50 + len(m))
        (d.with_name(d.name + "-tmp") / "preds_test.parquet").rename(d / "preds_test.parquet")
    numbers = {}
    notes = mpt.loso({}, numbers, tmp_path, n_boot=200)
    res = numbers["loso"]["results"]["ham"]
    assert {"bcn", "msk"} == {n.split()[1] for n in notes if n.startswith("loso:")}
    acc = res["acc"]
    assert acc["bb/held-out"] < acc["bb/test"] and acc["scope/held-out"] < acc["scope/test"]
    d = res["scope_minus_bb_heldout"]
    assert d["lo"] <= d["diff"] <= d["hi"] and d["diff"] < 0


def test_secondary_rule_falls_back_to_reruns_and_primary_never_does(runs, tmp_path):
    p2 = tmp_path / "phase2"
    for s in (1, 2, 3):
        for m in ("bb", "scope"):
            d = p2 / f"{m}-swin-ham-s{s}"
            target = d if s > 1 else d.with_name(d.name + "-rerun")  # seed 1 predates the rule: only its re-run has it
            target.mkdir(exist_ok=True)
            for f in ("preds_test", "calibration"):
                ext = ".parquet" if f == "preds_test" else ".json"
                (target / f"{f}_alt{ext}").write_bytes((d / f"{f}{ext}").read_bytes())
    alt = mpt.find_runs("ham", "scope-swin", "_alt")
    assert alt[1].name == "scope-swin-ham-s1-rerun" and alt[2].name == "scope-swin-ham-s2"
    assert mpt.find_runs("ham", "scope-swin")[1].name == "scope-swin-ham-s1"
    numbers = {}
    mpt.e3({}, numbers, tmp_path, n_boot=100, suffix="_alt")
    assert "ham/swin/pooled" in numbers["e3_alt"]["results"]


def test_weighted_auroc_matches_sklearn_with_ties_and_weights():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.normal(y * 0.8, 1.0), 1)  # rounding creates many ties
    w = rng.integers(0, 4, (6, 300))
    got = mpt.weighted_auroc(s, y, w)
    for b in range(6):
        assert np.isclose(got[b], roc_auc_score(y, s, sample_weight=w[b]))
    assert np.isclose(mpt.weighted_auroc(s, y, np.ones((1, 300)))[0], roc_auc_score(y, s))
