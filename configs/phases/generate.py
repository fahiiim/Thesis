"""Regenerate configs/phases/phase*.yaml: python configs/phases/generate.py"""
import yaml
from pathlib import Path
out = Path(__file__).parent
M = "configs/models/"
def train(name, cfg, est, sets=None, args=None):
    j = {"name": name, "kind": "train", "config": M + cfg, "est_hours": est}
    if sets: j["set"] = sets
    if args: j["args"] = args
    return j
def script(name, cmd, est):
    return {"name": name, "kind": "script", "cmd": cmd, "est_hours": est}
def pending(name, why, est):
    return {"name": name, "kind": "pending", "note": why, "est_hours": est}

phases = {}
phases["phase0"] = {"title": "Setup and data: registry, cache, leakage audit, CSM-v2 priors (CPU only)", "budget_hours": 0, "jobs": [
    # HAM10000 first (ISIC 2019 is still downloading); the full build runs at the start of Phase 3.
    # Splits and cache indices are stable when datasets are added (tiered splits, append-only cache).
    script("prepare-data-ham", ["python", "-m", "scripts.prepare_data", "--allow-missing", "--skip", "isic2019"], 0),
    script("prior-masks-ham", ["python", "-m", "scripts.build_prior_masks"], 0),
]}
smoke = ["--max-steps", "120", "--limit", "4000"]
phases["phase1"] = {"title": "Tests, smoke runs, throughput, MONET pseudo-labels, HPO at full 20-epoch length", "budget_hours": 4, "jobs": [
    script("unit-tests", ["python", "-m", "pytest", "-q", "tests"], 0),
    script("monet-pseudolabels", ["python", "-m", "scripts.pseudolabel_monet"], 0.5),
    train("smoke-bb-swin", "blackbox_swin.yaml", 0.05, {"optim.epochs": 1}, smoke),
    train("smoke-scope-swin", "scope_swin.yaml", 0.05, {"optim.epochs": 1}, smoke),
    train("smoke-bb-convnext", "blackbox_convnext.yaml", 0.05, {"optim.epochs": 1}, smoke),
    train("smoke-scope-convnext", "scope_convnext.yaml", 0.05, {"optim.epochs": 1}, smoke),
    train("smoke-cbm-swin", "cbm_swin.yaml", 0.05, {"optim.epochs": 1}, smoke),
    train("smoke-bcos-vit", "bcos_vit.yaml", 0.05, {"optim.epochs": 1}, smoke),
    train("smoke-pipnet-convnext", "pipnet_convnext.yaml", 0.05,
          {"optim.epochs": 3, "pipnet.pretrain_epochs": 1, "pipnet.finetune_epochs": 1, "pipnet.freeze_epochs": 2},
          ["--max-steps", "40", "--limit", "4000"]),
] + [train(f"hpo-bb-swin-lr{lr}", "blackbox_swin.yaml", 0.17, {"optim.lr_backbone": lr})
     for lr in (2.5e-5, 5.0e-5, 1.0e-4)]
  # SCOPE terms are tuned on the shared recipe's tuned backbone lr (1e-4, best for both black boxes)
  + [train(f"hpo-scope-swin-{tag}", "scope_swin.yaml", 0.2, {"optim.lr_backbone": 1.0e-4, **s}) for tag, s in [
      ("default", {}), ("align0.2", {"loss.align": 0.2}), ("align0.05", {"loss.align": 0.05}),
      ("concept1.0", {"loss.concept": 1.0}), ("res16", {"model.residual": 16})]]
  # the default SCOPE config at the untuned base lr 5e-5 (run first, 2026-12-22): kept as an lr-sensitivity point
  + [train("hpo-scope-swin-lr5e-05", "scope_swin.yaml", 0.2, {"optim.lr_backbone": 5.0e-5})]
  + [train(f"hpo-bb-convnext-lr{lr}", "blackbox_convnext.yaml", 0.15, {"optim.lr_backbone": lr})
     for lr in (2.5e-5, 5.0e-5, 1.0e-4)]
  # B-cos baseline gets the same 3-point learning-rate search as the black boxes (head lr = 10x backbone)
  + [train(f"hpo-bcos-vit-lr{lr}", "bcos_vit.yaml", 0.3, {"optim.lr_backbone": lr, "optim.lr_head": lr * 10})
     for lr in (5.0e-5, 1.0e-4, 2.0e-4)]
  # PIP-Net: the two backbone learning rates of the official configurations (CUB/CARS 5e-4, PETS 1e-4)
  + [train(f"hpo-pipnet-convnext-lr{lr}", "pipnet_convnext.yaml", 0.4, {"optim.lr_net": lr, "optim.lr_block": lr})
     for lr in (1.0e-4, 5.0e-4)]
  # Gate follow-up (user decision, 2026-12-23). (a) Every backbone-lr optimum was at the top of the grid, so
  # the grid is extended to 2e-4 for both black boxes and for the best SCOPE setting (concept 1.0).
  + [train("hpo-bb-swin-lr0.0002", "blackbox_swin.yaml", 0.17, {"optim.lr_backbone": 2.0e-4}),
     train("hpo-bb-convnext-lr0.0002", "blackbox_convnext.yaml", 0.15, {"optim.lr_backbone": 2.0e-4}),
     train("hpo-scope-swin-concept1.0-lr0.0002", "scope_swin.yaml", 0.2,
           {"optim.lr_backbone": 2.0e-4, "loss.concept": 1.0})]
  # (b) Residual sweep: the residual carried 85-93% of the logit in every SCOPE run. J = 0 is the pure
  # concept head; the residual-logit penalty (scale-free, class-centred) traces accuracy vs residual share.
  + [train(f"hpo-scope-swin-{tag}", "scope_swin.yaml", 0.2, {"optim.lr_backbone": 1.0e-4, "loss.concept": 1.0, **s})
     for tag, s in [("res0", {"model.residual": 0}), ("rlogit0.03", {"loss.residual_logit": 0.03}),
                    ("rlogit0.1", {"loss.residual_logit": 0.1}), ("rlogit0.3", {"loss.residual_logit": 0.3})]]
  # (c) Head learning-rate fix (2026-12-23). Every run above trained W, V and b at the shared head lr 3e-4:
  # W stayed at its init (0.127-0.137) and the decision residual share was 0.97-0.999. The additive head now
  # has its own lr (optim.lr_additive); runs above set it explicitly to 3e-4 to stay reproducible.
  + [train(f"hpo-scope-swin-{tag}", "scope_swin.yaml", 0.22, {"optim.lr_backbone": 1.0e-4, "loss.concept": 1.0, **s})
     for tag, s in [("hlr0.003", {"optim.lr_additive": 3.0e-3}), ("hlr0.01", {"optim.lr_additive": 1.0e-2}),
                    ("hlr0.03", {"optim.lr_additive": 3.0e-2}),
                    ("hlr0.01-res0", {"optim.lr_additive": 1.0e-2, "model.residual": 0}),
                    ("hlr0.01-rlogit0.1", {"optim.lr_additive": 1.0e-2, "loss.residual_logit": 0.1})]]
  + [train("hpo-cbm-swin-hlr0.01", "cbm_swin.yaml", 0.2, {"optim.lr_backbone": 1.0e-4, "optim.lr_additive": 1.0e-2})]
  # (d) A faster head alone left the decision share at 0.98-0.99 (lr_additive 3e-3: 0.994; 1e-2: 0.982): once the
  # residual solves the task, W gets no consistent gradient. The concept-path loss trains the concept-only
  # logits as a classifier; the residual-logit penalty then charges the residual for duplicating them.
  + [train(f"hpo-scope-swin-cpath1.0{tag}", "scope_swin.yaml", 0.22,
           {"optim.lr_backbone": 1.0e-4, "loss.concept": 1.0, "optim.lr_additive": 3.0e-3, "loss.concept_path": 1.0, **s})
     for tag, s in [("", {}), ("-rlogit0.1", {"loss.residual_logit": 0.1}), ("-rlogit0.3", {"loss.residual_logit": 0.3})]]}
# Pin Phase 1 runs to the settings they ran with, so they regenerate as run after the freeze changed the defaults:
# W/V/b (and the CBM head) at lr_head 3e-4 before the head-lr fix, selection by balanced accuracy, the pre-freeze
# SCOPE loss weights, and the pre-freeze shared backbone lr 5e-5 for jobs that did not set one.
for j in phases["phase1"]["jobs"]:
    if j["kind"] != "train":
        continue
    pins = {"runtime.select_metric": "balanced_accuracy", "optim.lr_backbone": 5.0e-5}
    if any(k in j["config"] for k in ("/scope_", "/cbm_")):
        pins["optim.lr_additive"] = 3.0e-4
    if "/scope_" in j["config"]:
        pins.update({"loss.concept": 0.5, "loss.residual_logit": 0.0, "loss.concept_path": 0.0})
    if "/pipnet_" in j["config"] or "/bcos_" in j["config"]:
        pins.pop("optim.lr_backbone")  # their configs set their own learning rates, unchanged by the freeze
    for k, v in pins.items():
        j.setdefault("set", {}).setdefault(k, v)

def pcbm(protocol):  # post-hoc CBM on the seed-1 Swin black box: one embedding pass on the GPU, then CPU
    return script(f"posthoc-cbm-swin-{protocol}", ["python", "-m", "scripts.posthoc_cbm", "--phase", "{phase}",
                  "--blackbox-run", f"{{run:{{phase}}/bb-swin-{protocol}-s1}}",
                  "--out", f"{{runs}}/{{phase}}/posthoc-cbm-swin-{protocol}"], 0.02)

def matrix(protocol, est):
    jobs = []
    tag = protocol
    for s in (1, 2, 3):
        jobs.append(train(f"bb-swin-{tag}-s{s}", "blackbox_swin.yaml", est["bb"], {"runtime.seed": s, "data.protocol": protocol}))
        jobs.append(train(f"scope-swin-{tag}-s{s}", "scope_swin.yaml", est["scope"], {"runtime.seed": s, "data.protocol": protocol}))
    jobs.append(train(f"bb-convnext-{tag}-s1", "blackbox_convnext.yaml", est["bb"], {"runtime.seed": 1, "data.protocol": protocol}))
    jobs.append(train(f"scope-convnext-{tag}-s1", "scope_convnext.yaml", est["scope"], {"runtime.seed": 1, "data.protocol": protocol}))
    if protocol == "ham":  # frozen-choice sensitivity (user, 2026-12-23): SCOPE without the residual-logit penalty
        jobs.append(train(f"scope-swin-{tag}-nopen-s1", "scope_swin.yaml", est["scope"],
                          {"runtime.seed": 1, "data.protocol": protocol, "loss.residual_logit": 0.0}))
    cbm_seeds = (1, 2, 3) if protocol == "ham" else (1,)
    for s in cbm_seeds:
        jobs.append(train(f"cbm-swin-{tag}-s{s}", "cbm_swin.yaml", est["bb"] * 1.1, {"runtime.seed": s, "data.protocol": protocol}))
    jobs.append(train(f"bcos-vit-{tag}-s1", "bcos_vit.yaml", est["bb"] * 1.3, {"runtime.seed": 1, "data.protocol": protocol}))
    # PIP-Net on HAM: 3 seeds after the Phase 2 gate (user, 2026-12-24); one run swung 5 pts on validation vs Phase 1
    for s in ((1, 2, 3) if protocol == "ham" else (1,)):
        jobs.append(train(f"pipnet-convnext-{tag}-s{s}", "pipnet_convnext.yaml", est["bb"] * 1.7, {"runtime.seed": s, "data.protocol": protocol}))
    return jobs

def calib(name, *phs, force=False, suffix=""):  # balanced BCTS on each run's cal split (CPU): the primary decision rule
    return script(name, ["python", "-m", "scripts.calibrate_runs"] + [a for ph in phs for a in ("--phase", ph)]
                  + (["--force"] if force else []) + (["--suffix", suffix] if suffix else []), 0)

# Phase 2 gate follow-up (user, 2026-12-24): SCOPE on ConvNeXt inherited the Swin settings and failed the gate (val
# 9.6 pts below its black box). Its two learning rates are re-tuned on HAM validation: a 2x2 grid whose fourth cell is
# the frozen run. The winner sets scope_convnext.yaml from Phase 3 on; the frozen HAM run stays the reported HAM result.
retune_convnext = [train(f"hpo-scope-convnext-{tag}", "scope_convnext.yaml", 0.2, {"runtime.seed": 1, "data.protocol": "ham", **s})
                   for tag, s in [("lr0.0002", {"optim.lr_backbone": 2.0e-4, "optim.lr_additive": 3.0e-3}),
                                  ("lr0.0002-hlr0.01", {"optim.lr_backbone": 2.0e-4, "optim.lr_additive": 1.0e-2}),
                                  ("hlr0.01", {"optim.lr_backbone": 1.0e-4, "optim.lr_additive": 1.0e-2})]]
phases["phase2"] = {"title": "HAM10000 training matrix", "budget_hours": 6.5, "jobs": matrix("ham", {"bb": 0.3, "scope": 0.4})
    + [pcbm("ham"), calib("calibrate-runs", "{phase}")] + retune_convnext + [calib("calibrate-runs-followup", "{phase}")]}
for j in phases["phase2"]["jobs"]:  # ran with the Swin settings, before the re-tune changed scope_convnext.yaml
    if j["name"] == "scope-convnext-ham-s1":
        j.setdefault("set", {}).update({"optim.lr_backbone": 1.0e-4, "optim.lr_additive": 3.0e-3})
p3 = matrix("isic19", {"bb": 0.7, "scope": 0.9})
for src in ("ham", "bcn", "msk"):
    p3.append(train(f"bb-swin-isic19-loso-{src}", "blackbox_swin.yaml", 0.5, {"data.protocol": "isic19", "data.holdout_source": src}))
    p3.append(train(f"scope-swin-isic19-loso-{src}", "scope_swin.yaml", 0.65, {"data.protocol": "isic19", "data.holdout_source": src}))
p3.append(pcbm("isic19"))
p3 = [script("prepare-data-full", ["python", "-m", "scripts.prepare_data", "--allow-missing"], 0),
      script("prior-masks-full", ["python", "-m", "scripts.build_prior_masks"], 0),
      script("monet-pseudolabels-full", ["python", "-m", "scripts.pseudolabel_monet"], 0.3)] + p3
p3.append(calib("calibrate-runs", "{phase}"))
p3.append(calib("calibrate-runs-alt", "{phase}", suffix="_alt"))  # secondary checkpoint rule (2026-12-24)
# Phase 3 follow-up (user, 2026-12-26): the three ISIC 2019 runs that predate the secondary checkpoint rule are re-run
# so its sensitivity analysis covers all three Swin seed pairs. The original runs stay the primary results.
for r, cfgf in (("bb-swin-isic19-s1", "blackbox_swin.yaml"), ("bb-swin-isic19-s2", "blackbox_swin.yaml"),
                ("scope-swin-isic19-s1", "scope_swin.yaml")):
    p3.append(train(f"{r}-rerun", cfgf, 0.45, {"runtime.seed": int(r[-1]), "data.protocol": "isic19"}))
p3.append(calib("calibrate-runs-rerun", "{phase}"))
p3.append(calib("calibrate-runs-rerun-alt", "{phase}", suffix="_alt"))
phases["phase3"] = {"title": "ISIC 2019 training matrix and leave-one-source-out", "budget_hours": 12.5, "jobs": p3}
p4 = [train(f"abl-scope-swin-ham-{tag}", "scope_swin.yaml", 0.4, s) for tag, s in [
    ("no-residual", {"model.residual": 0}), ("no-align", {"loss.align": 0.0}),
    ("no-artifact", {"aug.artifact_prob": 0.0, "loss.artifact": 0.0}), ("no-pseudo", {"data.use_pseudo": False}),
    ("no-pixel", {"loss.concept_pixel": 0.0}), ("signed-head", {"model.nonneg_head": False})]]
p4.append(train("abl-bb-swin-ham-artifact-aug", "blackbox_swin.yaml", 0.3, {"aug.artifact_prob": 0.3}))
p4 += [train(f"labelperm-{m}-swin-ham", f"{cfgf}", 0.15, {"optim.epochs": 10, "data.label_permutation_seed": 99})
       for m, cfgf in (("bb", "blackbox_swin.yaml"), ("scope", "scope_swin.yaml"))]
for art in ("ink", "ruler"):
    for m, cfgf in (("bb", "blackbox_swin.yaml"), ("scope", "scope_swin.yaml")):
        p4.append(train(f"shortcut-{art}-{m}-swin-ham", cfgf, 0.3,
                        {"shortcut": {"kind": art, "class": "mel", "prob": 1.0}, "aug.artifact_prob": 0.0, "loss.artifact": 0.0}))
p4.append(calib("calibrate-runs", "{phase}"))
p4.append(calib("calibrate-runs-alt", "{phase}", suffix="_alt"))  # secondary checkpoint rule (2026-12-24)
phases["phase4"] = {"title": "Ablations, label-randomisation and planted shortcuts", "budget_hours": 4, "jobs": p4}

runs = [j["name"] for j in phases["phase2"]["jobs"] if j["kind"] == "train" and not j["name"].startswith("hpo-")]  # tuning runs are not scored externally
runs3 = [j["name"] for j in phases["phase3"]["jobs"] if j["kind"] == "train" and not j["name"].endswith("-rerun")]
p5 = [script(f"infer-{r}", ["python", "-m", "scripts.infer", "--run-dir", f"{{run:phase2/{r}}}"], 0.04) for r in runs]
p5 += [script(f"infer-{r}", ["python", "-m", "scripts.infer", "--run-dir", f"{{run:phase3/{r}}}"], 0.04) for r in runs3]
p5.append(calib("calibrate-runs-external", "phase2", "phase3", force=True))  # refit to score the external preds
phases["phase5"] = {"title": "Frozen external inference and calibration", "budget_hours": 1, "jobs": p5}

# Phase 6 scope (user, 2026-12-27; the full plan needed ~35 GPU-h of the 33.8 left): test sets keep 600 images, external
# cohorts are capped at 300, ISIC 2019-BCN is dropped for HAM models (the same BCN images as BCN20000), PAD-UFES-20 is
# unavailable, and patch flipping uses the blur baseline only (E1; the mean baseline is no endpoint).
ext = ["test", "ext_ph2", "ext_derm7pt", "ext_isic2019_msk", "ext_bcn20000", "ext_ddi"]
TRIM = ["--per-set-ext", "300", "--baselines", "blur"]
p6 = []
for r in ("bb-swin-ham-s1", "scope-swin-ham-s1"):
    p6.append(script(f"gate-{r}", ["python", "-m", "scripts.fit_gate", "--run-dir", f"{{run:phase2/{r}}}", "--neural", "swin_tcam"], 0.25))
for r, est in (("bb-swin-ham-s1", 2.6), ("scope-swin-ham-s1", 2.8), ("bb-convnext-ham-s1", 2.2), ("scope-convnext-ham-s1", 2.3)):
    p6.append(script(f"xai-{r}", ["python", "-m", "scripts.run_xai_suite", "--run-dir", f"{{run:phase2/{r}}}",
                                  "--sets", *ext, "--per-set", "600", "--expensive-n", "150", *TRIM,
                                  "--kappa-json", f"{{run:phase2/{r.replace('convnext', 'swin')}}}/xai/gate_swin_tcam.yaml"], est))
# interpretable baselines: their own explanation (added automatically) plus IG and the centre-Gaussian control
for r, methods, est in (("bcos-vit-ham-s1", ["integrated_gradients", "center_gaussian"], 0.5),
                        ("pipnet-convnext-ham-s1", ["integrated_gradients", "center_gaussian"], 0.5),
                        ("cbm-swin-ham-s1", ["gradcam_post", "integrated_gradients", "center_gaussian"], 0.5)):
    p6.append(script(f"xai-{r}", ["python", "-m", "scripts.run_xai_suite", "--run-dir", f"{{run:phase2/{r}}}",
                                  "--sets", *ext, "--per-set", "600", *TRIM, "--methods", *methods, "--expensive"], est))
for r in ("bb-swin-ham-s2", "bb-swin-ham-s3", "scope-swin-ham-s2", "scope-swin-ham-s3"):
    p6.append(script(f"xai-{r}", ["python", "-m", "scripts.run_xai_suite", "--run-dir", f"{{run:phase2/{r}}}",
                                  "--sets", "test", "--per-set", "600", "--baselines", "blur", "--expensive", "--kappa-json",
                                  f"{{run:phase2/{r[:-3]}-s1}}/xai/gate_swin_tcam.yaml"], 0.35))
for r in ("bb-swin-isic19-s1", "scope-swin-isic19-s1"):
    p6.append(script(f"xai-{r}", ["python", "-m", "scripts.run_xai_suite", "--run-dir", f"{{run:phase3/{r}}}",
                                  "--sets", "test", "--per-set", "600", "--baselines", "blur", "--expensive"], 0.35))
for r in ("bb-swin-ham-s1", "scope-swin-ham-s1"):
    for mode, est in (("sanity", 0.5), ("robustness", 0.2)):
        p6.append(script(f"{mode}-{r}", ["python", "-m", "scripts.run_xai_suite", "--run-dir", f"{{run:phase2/{r}}}", "--mode", mode], est))
for art in ("ink", "ruler"):
    for m in ("bb", "scope"):
        r = f"shortcut-{art}-{m}-swin-ham"
        p4.append(script(f"xai-{r}", ["python", "-m", "scripts.run_xai_suite", "--run-dir", f"{{run:phase4/{r}}}",
                                      "--mode", "shortcut", "--artifact", art], 0.1))
for r in ("labelperm-bb-swin-ham", "labelperm-scope-swin-ham"):
    p6.append(script(f"xai-{r}", ["python", "-m", "scripts.run_xai_suite", "--run-dir", f"{{run:phase4/{r}}}",
                                  "--sets", "test", "--per-set", "200", "--expensive", "--no-faithfulness"], 0.05))
phases["phase4"]["jobs"] = p4
# SCOPE-v2 XAI (2026-12-27, PREREGISTRATION): same trimmed protocol, after the v1 jobs.
p6.append(script("gate-scope-swin-ham-v2-s1", ["python", "-m", "scripts.fit_gate", "--run-dir", "{run:phase2b/scope-swin-ham-v2-s1}",
                                               "--neural", "swin_tcam"], 0.15))
p6.append(script("xai-scope-swin-ham-v2-s1", ["python", "-m", "scripts.run_xai_suite", "--run-dir", "{run:phase2b/scope-swin-ham-v2-s1}",
                                              "--sets", *ext, "--per-set", "600", "--expensive-n", "150", *TRIM,
                                              "--kappa-json", "{run:phase2b/scope-swin-ham-v2-s1}/xai/gate_swin_tcam.yaml"], 2.6))
phases["phase6"] = {"title": "XAI suite, gate fitting, sanity, robustness, shortcut audits", "budget_hours": 11.5, "jobs": p6}

# SCOPE-v2 (user decision 2026-12-27, PREREGISTRATION): concept supervision adds Derm7pt train/valid (concept-only rows,
# automatic once Derm7pt is registered) and MONET recalibrated on the same human training labels. Same configs and seeds.
p2b = [script("monet-recalibrate", ["python", "-m", "scripts.pseudolabel_monet", "--phase", "{phase}"], 0.1)]
for protocol, est in (("ham", 0.25), ("isic19", 0.45)):
    for s in (1, 2, 3):
        for m, cfgf in (("scope", "scope_swin.yaml"), ("cbm", "cbm_swin.yaml")):
            p2b.append(train(f"{m}-swin-{protocol}-v2-s{s}", cfgf, est, {"runtime.seed": s, "data.protocol": protocol}))
for tag, sets in (("no-residual", {"model.residual": 0}), ("no-pixel", {"loss.concept_pixel": 0.0})):
    for s in (1, 2, 3):
        p2b.append(train(f"abl-scope-swin-ham-v2-{tag}-s{s}", "scope_swin.yaml", 0.25,
                         {"runtime.seed": s, "data.protocol": "ham", **sets}))
p2b += [calib("calibrate-runs", "{phase}"), calib("calibrate-runs-alt", "{phase}", suffix="_alt")]
p2b += [script(f"infer-{j['name']}", ["python", "-m", "scripts.infer", "--run-dir", f"{{run:phase2b/{j['name']}}}",
                                      "--phase", "{phase}"], 0.04)
        for j in list(p2b) if j["kind"] == "train" and not j["name"].startswith("abl-")]
p2b.append(calib("calibrate-runs-external", "{phase}", force=True))  # refit to score the external predictions
# E2's post-hoc CBM comparator: frozen external concept scores from the fitted (v1) post-hoc CBMs
for ph, r in (("phase2", "posthoc-cbm-swin-ham"), ("phase3", "posthoc-cbm-swin-isic19")):
    p2b.append(script(f"infer-{r}", ["python", "-m", "scripts.posthoc_cbm_external", "--run-dir", f"{{run:{ph}/{r}}}",
                                     "--phase", "{phase}"], 0.1))
phases["phase2b"] = {"title": "SCOPE-v2 and CBM-v2: human concept supervision (Derm7pt) + recalibrated MONET",
                     "budget_hours": 6, "jobs": p2b}

# E4 for SCOPE-v2 (2026-12-28, PREREGISTRATION): the Phase 4 planted shortcuts retrained on the v2 data/config.
p4b = []
for art in ("ink", "ruler"):
    r = f"shortcut-{art}-scope-swin-ham-v2"
    p4b.append(train(r, "scope_swin.yaml", 0.3, {"runtime.seed": 1, "data.protocol": "ham",
                                                  "shortcut": {"kind": art, "class": "mel", "prob": 1.0},
                                                  "aug.artifact_prob": 0.0, "loss.artifact": 0.0}))
for art in ("ink", "ruler"):
    r = f"shortcut-{art}-scope-swin-ham-v2"
    p4b.append(script(f"xai-{r}", ["python", "-m", "scripts.run_xai_suite", "--run-dir", f"{{run:phase4b/{r}}}",
                                   "--mode", "shortcut", "--artifact", art], 0.1))
phases["phase4b"] = {"title": "E4 for SCOPE-v2: planted shortcuts (ink, ruler) on the v2 data", "budget_hours": 1, "jobs": p4b}

# v1 runs were trained on the registry before the external cohorts and the MONET recalibration (kept in data/registry_v1;
# the image cache only grew, so its indices still match). Pin them so they regenerate as they ran.
for ph in ("phase1", "phase2", "phase3", "phase4"):
    for j in phases[ph]["jobs"]:
        if j["kind"] == "train":
            j.setdefault("set", {}).setdefault("data.registry", "data/registry_v1")

for name, spec in phases.items():
    (out / f"{name}.yaml").write_text(f"# Generated job list for {name}; edit freely. GPU-hour estimates come from the plan.\n"
                                      + yaml.safe_dump(spec, sort_keys=False, width=140))
    print(name, len(spec["jobs"]), "jobs", round(sum(j.get("est_hours", 0) for j in spec["jobs"]), 2), "h")
