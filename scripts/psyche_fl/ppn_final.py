"""Final internal evaluation of the per-person study on the historical test partition (previously evaluated by earlier
models of this project). Plan: results/psyche_fl/per_person_newly/final_evaluation_lock/LOCKED_EVALUATION_PLAN.md

Nothing is selected, tuned or changed here. The script
  1. regenerates the SELECTED models only (the development run saved predictions, not weights): the same code, data,
     learning rate and seed are run again, and the regenerated predictions for the internal-holdout visits must equal the
     saved development predictions before any evaluation number is computed;
  2. applies the frozen selection of results/psyche_fl/per_person_newly/results.json (learning rate, round per seed,
     fine-tuning steps, local steps) through ppn_eval.evaluate, with ppn_eval.select replaced by that frozen selection;
  3. checks that the cut of every model and seed equals the cut stored by the development evaluation.

Modes (from scripts/psyche_fl)
  python ppn_final.py --dry-run   development data only: the validation participants stand in for the held-back partition
                                  (removed from the data, rebuilt from the source, appended, scored). Test rows are never read.
  python ppn_final.py --lock      writes LOCK.json (checksums of code, data, selection, cuts) after a passed dry run
  python ppn_final.py --final     scores the test participants ONCE. Needs FINAL_APPROVAL.json (see the plan); refuses to
                                  run a second time.
"""
from __future__ import annotations
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import ppn_common as C, ppn_fl as F, ppn_eval as E

LOCK_DIR = C.OUT / "final_evaluation_lock"
PRIV_F = C.ROOT / "research_datasets" / "psyche_fl" / "per_person_final"      # participant-level, git-ignored
OUT_F = C.ROOT / "results" / "psyche_fl" / "per_person_final"                 # aggregates only
LABEL = "Final internal evaluation on a previously evaluated partition"
CODE = ("ppn_common.py", "ppn_fl.py", "ppn_eval.py", "ppn_support.py", "ppn_final.py", "features.py", "partition.py", "sensorthings.py", "data_loading.py", "config.py")
ARRAYS = ("y", "T", "X_W", "X_H", "X_Q", "history")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
saved_results = lambda: json.loads((C.OUT / "results.json").read_text())


def needed(sel) -> dict:
    """Learning rates of the selected models, per input set (4 selections each)."""
    return {i: sorted({sel[i][r]["lr"] for r in E.SELECTED}) for i in sel}


def frozen(runs, D, sel) -> dict:
    """The structure of ppn_eval.select, built from the STORED selection: no score is read and nothing is chosen."""
    out = {}
    for i, s in sel.items():
        seeds = list(C.SEEDS); z0 = runs[i, s["fedavg"]["lr"], seeds[0]]; has = z0["has_support"]; ck = list(z0["checkpoint_rounds"]); o = {"rows": z0["rows"], "has_support": has}
        for r in ("fedavg", "fedavg_matched"): o[r] = {**s[r], "pred": [runs[i, s[r]["lr"], sd]["pred_fedavg"][rd] for sd, rd in zip(seeds, s[r]["round_by_seed"])]}
        p = s["personalized"]; j = F.FT_STEPS.index(p["fine_tuning_steps"]); pr = []
        for sd, rd in zip(seeds, p["round_by_seed"]):
            z = runs[i, p["lr"], sd]; x = z["pred_fedavg"][rd].copy(); x[has] = z["pred_personalized"][ck.index(rd), j][has]; pr.append(x)   # shared model where there is no earlier label
        o["personalized"] = {**p, "pred": pr}
        l = s["local"]; o["local"] = {**l, "pred": [runs[i, l["lr"], sd]["pred_local"][F.LOCAL_ONLY_STEPS.index(l["steps"])] for sd in seeds]}
        out[i] = o
    return out


def source():
    """Cohort and input blocks of the cached data set, with participant IDs. Rows are read only for the participants asked for."""
    from run_experiments import dataset
    import sensorthings
    d = dataset(); coh = d["cohort"]; split = d["split"]; names = list(d["W"].columns); stat = [n for n in names if C.is_stat(n)]
    return d, coh, split, names, stat, sensorthings


def build_rows(pids: set, d, coh, names, stat, sensorthings) -> dict:
    """Arrays of ppn data.npz for the given participants, built as ppn_prepare.py and agp_prepare.py built them."""
    m = coh.pid.isin(pids).to_numpy(); c = coh[m]; pid = c.pid.to_numpy(); T = c["T"].to_numpy(np.int16)
    assert (c.target_month.to_numpy() == T + C.HORIZON).all() and (c.y.to_numpy() == (c.phq9_score_end.to_numpy() >= C.CUTOFF)).all()
    mm = sensorthings.Store().wide(properties=stat, month_ge=1, month_le=C.MONTHS); mm = mm[mm.pid.isin(pids)]; u = np.unique(pid); ix = {p: i for i, p in enumerate(u)}
    M = np.full((len(u), C.MONTHS, len(stat)), np.nan); M[mm.pid.map(ix).to_numpy(), mm.month.to_numpy(int) - 1] = mm[stat].to_numpy(float)
    H, hn, core, _ = C.history_block(M[np.array([ix[p] for p in pid])], T, stat)
    return {"pid": pid, "y": c.y.to_numpy(np.int64), "T": T, "X_W": d["W"][m].to_numpy(float), "X_H": H, "X_Q": d["Q"][m].to_numpy(float), "history": core}


def old_pids(coh, split, D) -> np.ndarray:
    """Participant ID of every row of the development data file (same construction as ppn_prepare.py)."""
    c = coh[~coh.pid.isin(set(split["test"]))]; pid = c.pid.to_numpy(); assert np.array_equal(np.unique(pid, return_inverse=True)[1], D["pidx"]); return pid


def append(D, keep, new, code) -> dict:
    """Development rows `keep` followed by the rebuilt rows `new`, which get new participant indices and partition `code`."""
    u, inv = np.unique(new["pid"], return_inverse=True); out = {k: np.concatenate([D[k][keep], new[k].astype(D[k].dtype)]) for k in ARRAYS}
    out["pidx"] = np.concatenate([D["pidx"][keep], (D["pidx"].max() + 1 + inv).astype(D["pidx"].dtype)]); out["part"] = np.concatenate([D["part"][keep], np.full(len(inv), code, D["part"].dtype)])
    for k in ("w_names", "h_names", "synthetic"): out[k] = D[k]
    return out


def regenerate(Dx, lrs: dict, folder: Path) -> dict:
    """Runs the selected jobs again (same code path as the development run). A finished job is not recomputed."""
    folder.mkdir(parents=True, exist_ok=True); runs = {}
    for inp, ls in lrs.items():
        ms = F.scaler(Dx, inp)
        for lr in ls:
            for s in C.SEEDS:
                f = folder / f"{inp.replace('+', '')}_lr{lr}_s{s}.npz"
                if not f.exists(): res = F.run(Dx, inp, lr, s, mu_sd=ms); assert F.save(res, folder) == f.stem; print(f.stem, f"{res['log']['seconds']:.0f}s", flush=True)
                runs[inp, lr, s] = dict(np.load(f))
    return runs


def same_models(new_runs, dev_runs, row_map) -> float:
    """Largest difference between regenerated and saved development predictions on rows present in both (row_map: new
    row index -> development row index). FedAvg predictions of every round, fine-tuned and local-only predictions."""
    worst = 0.0
    for k, z in new_runs.items():
        o = dev_runs[k]; pos_o = {int(r): j for j, r in enumerate(o["rows"])}; a, b = [], []
        for j, r in enumerate(z["rows"]):
            if int(r) in row_map and row_map[int(r)] in pos_o: a.append(j); b.append(pos_o[row_map[int(r)]])
        assert len(a) > 100, k
        for key in ("pred_fedavg", "pred_personalized", "pred_local"):
            x, y_ = z[key][..., a], o[key][..., b]; assert np.array_equal(np.isnan(x), np.isnan(y_)), (k, key); worst = max(worst, float(np.nanmax(np.abs(x - y_))))
        assert np.array_equal(z["has_support"][a], o["has_support"][b])
    return worst


def evaluate_frozen(Dx, runs, sel, n_boot=E.N_BOOT):
    orig = E.select; E.select = lambda r, d: frozen(r, d, sel)
    try: return E.evaluate(Dx, runs, None, n_boot=n_boot)
    finally: E.select = orig


def cuts_equal(R, dev, inputs) -> int:
    n = 0
    for name in R["sets"]:
        for k, m in R["sets"][name]["models"].items():
            if " | " in k and k.split(" | ")[1] not in inputs: continue
            a, b = np.array(m["threshold_by_seed"], float), np.array(dev["sets"][name]["models"][k]["threshold_by_seed"], float); assert np.allclose(a, b, rtol=0, atol=1e-9, equal_nan=True), (name, k, a, b); n += len(a)
    return n


def available_by_T(new, names, stat, Mrows) -> dict:
    """Direct checks on the scored rows: (1) the wearable window mean of the 27 statistics, recomputed from months
    T-2..T only, equals the stored input; (2) the personal-history block does not change when every month after T is
    blanked; (3) the questionnaire block holds the scores at T and T-3 only (the outcome column is not in it)."""
    T = new["T"].astype(int); win = np.stack([Mrows[np.arange(len(T)), np.clip(T - 1 - k, 0, C.MONTHS - 1)] for k in range(3)])
    with np.errstate(all="ignore"): import warnings; warnings.simplefilter("ignore"); mean = np.nanmean(win, 0)
    col = [names.index(n) for n in stat]; a, b = new["X_W"][:, col], mean; same = np.isclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)
    blank = Mrows.copy()
    for i, t in enumerate(T): blank[i, t:] = np.nan
    H2 = C.history_block(blank, new["T"], stat)[0]
    assert same.all(), f"wearable window mean differs in {int((~same).sum())} cells"; assert np.array_equal(H2, new["X_H"], equal_nan=True); assert new["X_Q"].shape[1] == 4 and (T >= 3).all()
    return {"wearable_window_cells_recomputed_from_months_up_to_T": int(same.size), "history_block_unchanged_when_months_after_T_are_blanked": True, "questionnaire_columns": 4}


def score(D, new, Mrows, names, stat, inputs, runs_folder, out_dir, label, dev, map_new_to=None) -> tuple:
    """The one code path of the dry run and of the final evaluation. The development validation rows are dropped, the
    rows `new` are appended as the evaluation partition, the selected jobs are regenerated and checked against the
    saved development predictions, and the frozen selection, cuts and benchmarks are applied."""
    import ppn_support as S
    sel = {i: dev["selection"][i] for i in inputs}; keep = np.flatnonzero(D["part"] != C.VAL); Dx = append(D, keep, new, C.VAL); ev = Dx["part"] == C.VAL
    assert not set(Dx["pidx"][ev]) & set(Dx["pidx"][~ev]), "an evaluation participant is also in fitting, tuning or reference"
    chk = {"participants_shared_between_evaluation_and_fitting_tuning_reference": 0, "inputs_available_by_T": available_by_T(new, names, stat, Mrows)}
    el = C.eligible(Dx); sup = C.supports(Dx["pidx"], Dx["T"], el); te = np.flatnonzero(el & ev)
    for i in te: assert all(Dx["pidx"][j] == Dx["pidx"][i] and Dx["T"][j] + C.HORIZON <= Dx["T"][i] and el[j] for j in sup[i])       # adaptation labels: own participant, outcome observed by T
    row_map = {j: int(r) for j, r in enumerate(keep)}; row_map.update({len(keep) + j: int(r) for j, r in enumerate(map_new_to if map_new_to is not None else [])})
    runs = regenerate(Dx, {i: needed(sel)[i] for i in inputs}, runs_folder); worst = same_models(runs, E.load_runs(C.PRIV / "runs", D), row_map); assert worst < 1e-9, worst
    chk["regenerated_models_equal_saved_models"] = {"jobs": sorted(f"{k[0].replace('+', '')}_lr{k[1]}_s{k[2]}" for k in runs), "largest_absolute_difference_of_any_shared_prediction": worst}
    R = evaluate_frozen(Dx, runs, sel); R["status"] = label; chk["cuts_equal_stored_cuts"] = cuts_equal(R, dev, inputs)
    fz = frozen(runs, Dx, sel); base = E.baselines(Dx, fz[inputs[0]]["rows"]); bs = {k: v["setting"] for k, v in base.items() if v["setting"] and k.split(" | ")[-1] in inputs}
    assert bs == {k: v for k, v in benchmark_settings(dev).items() if k in bs} and bs, "benchmark settings differ from the development evaluation"; chk["benchmark_settings_equal_development_settings"] = bs
    R["counts"] = {"participants_with_a_row": int(len(np.unique(Dx["pidx"][ev]))), "visits": int(ev.sum()), "eligible_visits": int(len(te)), "eligible_participants": int(len(np.unique(Dx["pidx"][te]))), "newly_elevated": int(Dx["y"][te].sum()),
                   "eligible_visits_with_earlier_labels": int(sum(len(sup[i]) > 0 for i in te)), "participants_with_such_a_visit": int(len({int(Dx["pidx"][i]) for i in te if len(sup[i])})),
                   "newly_elevated_among_visits_with_earlier_labels": int(sum(Dx["y"][i] for i in te if len(sup[i]))), "eligible_visits_using_the_shared_model_as_fallback": int(sum(len(sup[i]) == 0 for i in te)),
                   "visits_with_earlier_labels_of_one_class_only": int(sum(len(set(Dx["y"][sup[i]])) == 1 for i in te if len(sup[i])))}
    assert R["counts"]["eligible_visits"] == R["sets"]["all"]["visits"] and R["counts"]["eligible_visits_with_earlier_labels"] == R["sets"]["matched"]["visits"] and R["counts"]["newly_elevated"] == R["sets"]["all"]["positive"]
    out_dir.mkdir(parents=True, exist_ok=True); (out_dir / "results.json").write_text(json.dumps(R, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (out_dir / "RESULTS_TABLES.md").write_text(f"# {label}\n\nCounts: {json.dumps(R['counts'])}\n\n" + E.tables(R))
    if {"W", "W+Q"} <= set(inputs): S.OUT = out_dir; S.RUN = f"regenerated selected jobs ({runs_folder.relative_to(C.ROOT)})"; S.main(D=Dx, sel=fz, saved=R, check=False)
    return R, chk, Dx


def benchmark_settings(dev) -> dict:
    """Settings of the pooled benchmarks chosen on the internal holdout (refitted from the development data; no test row)."""
    D = C.load(); rows = np.flatnonzero(C.eligible(D) & np.isin(D["part"], (C.FIT, C.INNER, C.VAL))); return {k: v["setting"] for k, v in E.baselines(D, rows).items() if v["setting"]}


def lock_manifest() -> dict:
    dev = saved_results(); here = Path(__file__).parent
    return {"code_sha256": {f: sha(here / f) for f in CODE}, "development_data_sha256": sha(C.PRIV / "data.npz"), "development_results_sha256": sha(C.OUT / "results.json"), "protocol_sha256": sha(C.OUT / "PROTOCOL.md"),
            "calibration_sha256": sha(C.OUT / "manuscript_support" / "calibration.json"), "development_run_files": {f.name: sha(f) for f in sorted((C.PRIV / "runs").glob("*.npz"))},
            "selection": {i: {r: {k: v for k, v in dev["selection"][i][r].items() if k in ("lr", "round_by_seed", "fine_tuning_steps", "steps")} for r in E.SELECTED} for i in dev["selection"]},
            "jobs_to_regenerate": {i: [f"{i.replace('+', '')}_lr{lr}_s{s}" for lr in ls for s in C.SEEDS] for i, ls in needed(dev["selection"]).items()},
            "cuts_by_seed": {n: {k: m["threshold_by_seed"] for k, m in dev["sets"][n]["models"].items()} for n in dev["sets"]}, "benchmark_settings": benchmark_settings(dev),
            "seeds": list(C.SEEDS), "bootstrap": {"resamples": E.N_BOOT, "seed": E.BOOT_SEED, "unit": "participant"}, "fixed_share_flagged": E.FLAG_SHARE,
            "architecture": {"hidden": list(F.HIDDEN), "dropout": F.DROPOUT, "rounds": F.ROUNDS, "local_steps": F.LOCAL_STEPS, "fine_tuning_steps_grid": list(F.FT_STEPS), "local_only_steps_grid": list(F.LOCAL_ONLY_STEPS), "learning_rate_grid": list(F.LR_GRID)}}


def rows_and_months(pids, d, coh, names, stat, st):
    new = build_rows(pids, d, coh, names, stat, st); mm = st.Store().wide(properties=stat, month_ge=1, month_le=C.MONTHS); mm = mm[mm.pid.isin(pids)]; u = np.unique(new["pid"]); ix = {p: i for i, p in enumerate(u)}
    M = np.full((len(u), C.MONTHS, len(stat)), np.nan); M[mm.pid.map(ix).to_numpy(), mm.month.to_numpy(int) - 1] = mm[stat].to_numpy(float); return new, M[np.array([ix[p] for p in new["pid"]])]


def dry_run():
    """Development data only. The validation participants play the part of the held-back partition; test rows are never read."""
    t0 = time.time(); D = C.load(); dev = saved_results(); rep = {"mode": "dry run on development data; the validation participants stand in for the held-back partition; the test participants were not read", "checks": {}}
    dev_runs = E.load_runs(C.PRIV / "runs", D); live = E.select(dev_runs, D); fz = frozen(dev_runs, D, dev["selection"]); n = 0
    for i in live:                                                                    # 1. the frozen selection is the development selection
        for r in E.SELECTED:
            for a, b in zip(live[i][r]["pred"], fz[i][r]["pred"]): assert np.array_equal(a, b, equal_nan=True), (i, r); n += 1
    rep["checks"]["frozen_selection_gives_the_selected_predictions"] = f"{n} prediction vectors identical (4 input sets x 4 selections x 5 seeds)"
    d, coh, split, names, stat, st = source(); assert names == list(D["w_names"]); pid_old = old_pids(coh, split, D); val = D["part"] == C.VAL; vp = set(pid_old[val]); assert not vp & set(split["test"])
    new, Mrows = rows_and_months(vp, d, coh, names, stat, st); del d; assert np.array_equal(new["pid"], pid_old[val])          # 2. the row builder reproduces the development rows
    for k in ARRAYS: assert np.array_equal(new[k].astype(float), D[k][val].astype(float), equal_nan=True), k
    rep["checks"]["row_builder_reproduces_validation_rows"] = f"{int(val.sum())} rows, arrays {list(ARRAYS)} identical"
    inputs = ("W", "W+Q"); R, chk, _ = score(D, new, Mrows, names, stat, inputs, PRIV_F / "dry_run_runs", PRIV_F / "dry_run_output", "DRY RUN on development data (validation participants as stand-in); not a result", dev, map_new_to=np.flatnonzero(val))
    rep["checks"].update(chk); worst_ci = 0.0                                          # 3. the scoring path returns the development results
    for name in ("matched", "all"):
        assert (R["sets"][name]["visits"], R["sets"][name]["participants"], R["sets"][name]["positive"]) == (dev["sets"][name]["visits"], dev["sets"][name]["participants"], dev["sets"][name]["positive"])
        for k, m in R["sets"][name]["models"].items():
            o = dev["sets"][name]["models"][k]
            for key in ("auroc", "auprc", "sensitivity", "specificity", "accuracy", "balanced_accuracy"): assert abs(m[key] - o[key]) < 1e-9, (name, k, key)
            worst_ci = max(worst_ci, float(max(abs(np.array(m["ci95"]["auroc"]) - np.array(o["ci95"]["auroc"])))))
    for i in inputs: assert abs(R["sets"]["matched"]["paired_differences"][f"personalized | {i} minus fedavg | {i}"]["auroc"]["estimate"] - dev["sets"]["matched"]["paired_differences"][f"personalized | {i} minus fedavg | {i}"]["auroc"]["estimate"]) < 1e-9
    cal_new = json.loads((PRIV_F / "dry_run_output" / "calibration.json").read_text()); cal_dev = json.loads((C.OUT / "manuscript_support" / "calibration.json").read_text()); worst_cal = 0.0
    for s_ in cal_dev["sets"]:
        for m_, v in cal_dev["sets"][s_]["models"].items():
            for tag in ("original", "recalibrated_on_internal_holdout"):
                for key in ("brier", "intercept", "slope"):
                    a, b = cal_new["sets"][s_]["models"][m_][tag][key], v[tag][key]
                    if a == a or b == b: worst_cal = max(worst_cal, abs(a - b))
    assert worst_cal < 1e-9, worst_cal
    rep["checks"]["stand_in_results_equal_development_results"] = {"point_estimates": "identical for every model and benchmark with inputs W and W+Q, matched and all visits; calibration and recalibration identical", "primary_difference": R["primary"]["auroc"],
        "development_primary_difference": dev["primary"]["auroc"], "largest_change_of_an_AUROC_interval_bound": worst_ci, "note": "interval bounds can move slightly because the appended participants are resampled in a different order"}
    rep["counts_of_the_stand_in"] = R["counts"]; rep["seconds"] = time.time() - t0; rep["passed"] = True
    LOCK_DIR.mkdir(parents=True, exist_ok=True); (LOCK_DIR / "DRY_RUN_REPORT.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))


def final():
    plan, lock = LOCK_DIR / "LOCKED_EVALUATION_PLAN.md", LOCK_DIR / "LOCK.json"; ap = LOCK_DIR / "FINAL_APPROVAL.json"
    assert ap.exists(), f"no approval on file ({ap}); the test participants stay closed"
    a = json.loads(ap.read_text()); assert a.get("plan_sha256") == sha(plan) and a.get("lock_sha256") == sha(lock), "the plan or the lock changed after the approval"
    started = PRIV_F / "FINAL_STARTED.json"; assert not started.exists() and not (OUT_F / "results.json").exists(), "the final evaluation has already been started; it is run once (see the plan for what to do after a technical failure)"
    L = json.loads(lock.read_text()); here = Path(__file__).parent
    assert all(sha(here / f) == h for f, h in L["code_sha256"].items()) and sha(C.PRIV / "data.npz") == L["development_data_sha256"] and sha(C.OUT / "results.json") == L["development_results_sha256"], "code, data or development results differ from the lock"
    t0 = time.time(); D = C.load(); dev = saved_results(); log = {"label": LABEL, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "approval": a, "command": "python ppn_final.py --final", "lock_sha256": sha(lock), "plan_sha256": sha(plan)}
    PRIV_F.mkdir(parents=True, exist_ok=True); started.write_text(json.dumps(log, indent=1))
    d, coh, split, names, stat, st = source(); assert names == list(D["w_names"]); pid_old = old_pids(coh, split, D); tp = set(split["test"]); assert not tp & set(pid_old)
    new, Mrows = rows_and_months(tp, d, coh, names, stat, st); del d
    label = LABEL + ". Earlier models of this project were scored on these participants, which can introduce optimism; this does not replace independent external validation."
    R, chk, Dx = score(D, new, Mrows, names, stat, tuple(dev["selection"]), PRIV_F / "runs", OUT_F, label, dev)
    np.savez_compressed(PRIV_F / "data.npz", **{k: Dx[k] for k in ARRAYS + ("pidx", "part")}, pid_evaluation=new["pid"])
    log.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": time.time() - t0, "test_participants_in_the_split": len(tp), "counts": R["counts"], "checks": chk, "primary": R["primary"],
                "local_only_on_the_same_visits": R["local_only_on_the_same_visits"], "data_sha256": sha(PRIV_F / "data.npz"), "prediction_files": {f.name: sha(f) for f in sorted((PRIV_F / "runs").glob("*.npz"))}})
    (OUT_F / "REPRODUCIBILITY_LOG.json").write_text(json.dumps(log, indent=1)); print(json.dumps(log, indent=1, default=str))


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--dry-run" in a: dry_run()
    elif "--lock" in a:
        assert json.loads((LOCK_DIR / "DRY_RUN_REPORT.json").read_text())["passed"]; (LOCK_DIR / "LOCK.json").write_text(json.dumps(lock_manifest(), indent=1)); print("lock written", sha(LOCK_DIR / "LOCK.json"))
    elif "--final" in a: final()
    else: print(__doc__)
