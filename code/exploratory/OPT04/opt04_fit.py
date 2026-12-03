"""Reconcile frozen OPT03 references and execute matched FULL refits only."""
import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

CODE_HERE = Path(__file__).resolve().parent
import sys as _runtime_sys
_runtime_sys.path.insert(0, str(CODE_HERE.parent))
from private_workspace import expected_sha256, workspace

HERE = workspace() / "PHASEIII" / CODE_HERE.name
OPT03 = HERE.parent / "OPT03"
sys.path.insert(0, str(CODE_HERE.parent / "OPT03"))
import opt03_fit as fit

STAB = HERE.parents[1] / "PHASEII/STAB01/RESULTS/restricted"
MODELS, TARGETS, STATES, N, K = fit.MODELS, fit.TARGETS, fit.STATES, fit.N, fit.K
REPS, LEARNERS, STAB_SEED, BAG_SEED = 50, 50, 2026111901, 2026112704
DRAW_SHA = expected_sha256(STAB / "draw_log.json")
EXPECTED_CAPTURE = {"B0": (146,51), "B1": (145,55), "M1": (146,52), "M2": (149,49), "M3": (147,54)}
STATE = None
THREAD_LIMIT = None


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False)+"\n")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def reference(out):
    lock = json.loads((OPT03/"OPT03_RUN_RECORD.json").read_text())
    require(lock["status"] == "FIT_AND_EVALUATION_COMPLETE"
            and lock["bag_size"] == LEARNERS
            and sha(OPT03/"opt03_fit.py") == lock["fit_script_sha256"]
            and sha(OPT03/"OPT03_EXECUTION_SPEC.md") == lock["execution_spec_sha256"],
            "OPT03 fit specification mismatch")
    env = {name:importlib.metadata.version(name) for name in lock["packages"]}
    require(env == lock["packages"] and platform.python_version() == lock["python"],
            "Runtime differs from frozen OPT03 runtime")
    d = OPT03/"restricted"
    needed = ["cohort_key.parquet","average_predictions.parquet","outer_and_repeat_predictions.parquet",
              "fit_log.csv"]
    for name in needed:
        require(sha(d/name) == lock["restricted_assets"][name], f"OPT03 protected reference mismatch: {name}")
    x, _, ids, groups, y, state, folds, saved, sources = fit.original_assets()
    require(sources == lock["source_sha256"], "Phase I source authority differs from OPT03")
    cohort = pd.read_parquet(d/"cohort_key.parquet").sort_values("row")
    require(np.array_equal(cohort.row,np.arange(N)) and np.array_equal(cohort.id.astype(str),ids)
            and np.array_equal(cohort.community.astype(str),groups)
            and np.array_equal(cohort[["M1","R1"]],y)
            and np.array_equal(cohort[["fold_repeat_1","fold_repeat_2"]].to_numpy().T-1,folds),
            "OPT03 reference cohort/labels/folds mismatch")
    cohort.to_parquet(out/"restricted/cohort_key.parquet",index=False)
    averages = pd.read_parquet(d/"average_predictions.parquet").query("block=='FULL'")
    repeats = pd.read_parquet(d/"outer_and_repeat_predictions.parquet").query("block=='FULL'")
    logs = pd.read_csv(d/"fit_log.csv").query("block=='FULL'")
    selected = pd.read_csv(OPT03/"OPT03_HYPERPARAMETERS.csv").query("block=='FULL' and selected")
    params = pd.read_csv(OPT03/"OPT03_SELECTED_PARAMETERS_QC.csv").query("block=='FULL'")
    require(len(params)==10 and not params.duplicated(["repeat","outer_fold"]).any(),"OPT03 fold tuning records incomplete")
    params = params.sort_values(["repeat","outer_fold"])
    parameters = {(int(row.repeat)-1,int(row.outer_fold)-1):
                   dict(cs=[float(row.C_M),float(row.C_R)], kappa=float(row.kappa), gamma=float(row.gamma),
                        c_multinomial=float(row.C_multinomial)) for row in params.itertuples()}
    require(set(parameters) == {(r,f) for r in range(2) for f in range(5)}, "OPT03 fold keys incomplete")

    ref, ref_joint = {}, None
    results = {}
    for model in MODELS:
        try:
            a = averages.loc[averages.model.eq(model)].sort_values("row")
            require(np.array_equal(a.row,np.arange(N)) and np.array_equal(a.id.astype(str),ids)
                    and np.array_equal(a[["M1","R1"]],y), "Invalid reference ID or endpoint alignment")
            pair = []
            for r in range(2):
                z = repeats.loc[repeats.model.eq(model)&repeats.repeat.eq(r+1)].sort_values("row")
                require(np.array_equal(z.row,np.arange(N)) and np.array_equal(z.id.astype(str),ids)
                        and np.array_equal(z[["M1","R1"]],y) and np.array_equal(z.fold,folds[r]+1),
                        "Invalid repeat-level prediction alignment")
                pair.append(z[["p_M","p_R"]].to_numpy())
            p = a[["p_M","p_R"]].to_numpy()
            require(np.isfinite(p).all() and ((0<=p)&(p<=1)).all() and np.array_equal(p,np.mean(pair,axis=0)),
                    "Saved OOF averages not reproduced from saved repeats")
            use = []
            for t in range(2):
                ix = fit.top(p[:,t],np.arange(N),ids,K)
                require(len(np.unique(ix))==K,"Reference capacity mismatch")
                use.append(int(y[ix,t].sum()))
            require(tuple(use)==EXPECTED_CAPTURE[model],"Reference list event capture mismatch")
            for (r,f), ps in parameters.items():
                h = selected.loc[selected.model.eq(model)&selected.repeat.eq(r+1)&selected.outer_fold.eq(f+1)]
                ff = logs.loc[logs.model.eq(model)&logs.repeat.eq(r+1)&logs.outer_fold.eq(f+1)]
                if model in {"B0","B1","M3"}:
                    for t, target in enumerate(TARGETS):
                        c = 1. if model=="B0" else ps["cs"][t]
                        sub = ff.loc[ff.target.eq(target)&ff.stage.eq("bag" if model=="M3" else "outer")]
                        require(h.loc[h.target.eq(target),"candidate"].item()==c
                                and len(sub)==(LEARNERS if model=="M3" else 1)
                                and sub.C.eq(c).all() and sub.converged.all(), "Target C or convergence authority mismatch")
                        if model=="M3":
                            require(set(sub.learner)==set(range(1,LEARNERS+1)), "Historical M3 members absent")
                else:
                    value = ps["kappa"] if model=="M1" else ps["c_multinomial"]
                    field = "kappa" if model=="M1" else "C"
                    sub = ff.loc[ff.stage.eq("outer")]
                    require(h.candidate.item()==value and sub[field].item()==value and sub.converged.item(),
                            "M1/M2 fit parameter authority mismatch")
                    if model=="M1":
                        b1 = selected.loc[selected.model.eq("B1")&selected.repeat.eq(r+1)&selected.outer_fold.eq(f+1)]
                        require(all(b1.loc[b1.target.eq(t),"candidate"].item()==ps["cs"][j]
                                    for j,t in enumerate(TARGETS))
                                and abs(ps["gamma"]-value/np.sqrt(np.prod(ps["cs"])))<=1e-10
                                and abs(sub.gamma.item()-ps["gamma"])<=1e-10, "Coupled ridge penalties mismatch")
            if model=="B0":
                require(np.array_equal(p,saved[["FULL_M","FULL_R"]]),"B0 does not match Phase I")
            if model=="M2":
                path = d/"multinomial_joint_predictions.parquet"
                require(sha(path)==lock["restricted_assets"][path.name],"M2 joint reference SHA mismatch")
                q = pd.read_parquet(path).query("block=='FULL' and repeat==0").sort_values("row")
                ref_joint = q[[f"p{s}" for s in STATES]].to_numpy()
                require(np.array_equal(q.row,np.arange(N)) and np.array_equal(q.id.astype(str),ids)
                        and np.array_equal(q[["M1","R1"]],y)
                        and np.max(np.abs(ref_joint.sum(axis=1)-1))<=1e-12
                        and np.max(np.abs(p-fit.margins(ref_joint)))<=1e-14, "M2 joint reference mismatch")
            # The saved M3 ensemble is the reference. No historical learners are rebuilt.
            ref[model] = p
            results[model] = dict(status="ready", captures=dict(zip(TARGETS,use)))
        except (ValueError,KeyError,OSError) as error:
            results[model] = dict(status="blocked", reason=str(error))
    write_json(out/"OPT04_REFERENCE_QC.json", dict(n=N, events=y.sum(axis=0).tolist(), communities=len(set(groups)),
        expected_lists=EXPECTED_CAPTURE, model_reference_checks=results, phase1_sha256=sources,
        opt03_run_sha256=sha(OPT03/"OPT03_RUN_RECORD.json"),
        opt03_parameters_sha256=sha(OPT03/"OPT03_SELECTED_PARAMETERS_QC.csv"),
        opt03_candidates_sha256=sha(OPT03/"OPT03_HYPERPARAMETERS.csv"), environment=env))
    require(ref,"No valid model references")
    arrays = {m:ref.get(m,np.full((N,2),np.nan)) for m in MODELS}
    if "M2" in ref:
        arrays["M2_joint"] = ref_joint
    np.savez_compressed(out/"restricted/reference_predictions.npz",**arrays)
    return x, ids, groups, y, state, folds, parameters, tuple(ref)


def historical(folds, communities, path):
    require(sha(STAB/"draw_log.json")==DRAW_SHA,"STAB01 draw-log hash mismatch")
    raw = json.loads((STAB/"draw_log.json").read_text())
    prior = {(o["replicate"],o["repeat"],o["fold"]):o for o in raw}
    require(len(prior)==len(raw)==2000,"STAB01 draw log keys incomplete")
    parts = {}
    for r in range(2):
        for f in range(5):
            tr, te = np.flatnonzero(folds[r]!=f),np.flatnonzero(folds[r]==f)
            groups = np.unique(communities[tr])
            require(not set(groups)&set(communities[te]),"Fixed holdout/training community overlap")
            rows = [tr[communities[tr]==g] for g in groups]
            parts[r,f] = (te,groups,rows)
    all_draws = {}
    carry = []
    for b, child in enumerate(np.random.SeedSequence(STAB_SEED).spawn(REPS),1):
        rng = np.random.Generator(np.random.PCG64(child))
        local = {}
        for (r,f),(te,groups,rows) in parts.items():
            g = len(groups)
            picked = rng.integers(0,g,size=g)
            keys = groups[picked].tolist()
            n = sum(len(rows[i]) for i in picked)
            h = hashlib.sha256("\n".join(keys).encode()).hexdigest()
            p = prior[b,r,f]
            require((h, n, g, list(child.spawn_key)) == (p["draw_hash"],p["sample_rows"],p["groups"],p["spawn_key"]),
                    f"STAB01 draw mismatch at {b}/{r}/{f}")
            local[r,f] = picked
            carry.append(dict(perturbation=b,repeat=r+1,fold=f+1,sampled_rows=n,draw_hash=h,
                              ordered_community_draw=keys))
        all_draws[b] = local
    path.write_text("".join(json.dumps(z)+"\n" for z in carry))
    return parts, all_draws


def init_worker(x, y, state, params, enabled, parts, data):
    global STATE, THREAD_LIMIT
    THREAD_LIMIT = threadpool_limits(1)
    # Reuse only the verified Phase I preprocessor functions, through OPT03's loader.
    _, template, *_ = fit.original_assets()
    STATE = x, y, state, params, enabled, parts, data, template


def estimators(b, destination):
    x,y,state,params,enabled,parts,draws,template = STATE
    t0 = time.monotonic()
    prediction = np.full((len(MODELS),2,N,2),np.nan)
    joint = np.full((2,N,4),np.nan)
    records = []
    inner = np.full((10,LEARNERS,max(len(p[1]) for p in parts.values())),65535,dtype=np.uint16)
    errors = {}
    fit.FIT_LOG.clear()
    for j, ((r,f),(te,groups,rows)) in enumerate(parts.items()):
        picked = draws[b][r,f]
        copies = [rows[i] for i in picked]
        ix = np.concatenate(copies)
        cs = np.array(params[r,f]["cs"])
        kappa = params[r,f]["kappa"]
        m2c = params[r,f]["c_multinomial"]
        scope = dict(perturbation=b,repeat=r+1,fold=f+1,stage="perturbed_outer")
        pre = template("FULL").named_steps["preprocess"]
        a,u = pre.fit_transform(x.iloc[ix]),pre.transform(x.iloc[te])
        held = x.iloc[te]
        pair = None
        for m in enabled:
            context = dict(scope,model=m)
            try:
                if m=="B0":
                    out = [fit.status_fit(template("FULL").named_steps["model"],a,y[ix,t],
                                          dict(context,target=name,C=1.)) for t,name in enumerate(TARGETS)]
                    prob = fit.pair_prob(out,u)
                elif m in {"B1","M1"}:
                    if pair is None:
                        actual_model = "B1" if "B1" in enabled else "B1_start_for_M1"
                        pair = [fit.binary(a,y[ix,t],cs[t],dict(scope,model=actual_model,target=name))
                                for t,name in enumerate(TARGETS)]
                    if m=="B1" or kappa==0:
                        prob = fit.pair_prob(pair,u)
                        if m=="M1":
                            fit.FIT_LOG.append(dict(context,target="both",kappa=0.,gamma=0.,n_train=len(ix),
                                                    iterations=0,converged=True,reuses_B1=True))
                    else:
                        start = np.stack([fit.theta(e) for e in pair])
                        beta = fit.coupled(a,y[ix],start,1/cs,params[r,f]["gamma"],
                                           dict(context,target="both",kappa=kappa))
                        prob = fit.coupled_predict(u,beta)
                elif m=="M2":
                    classifier = fit.multinomial(a,state[ix],m2c,dict(context,target="joint"))
                    q = classifier.predict_proba(u)
                    require(np.max(np.abs(q.sum(axis=1)-1))<=1e-12,"Invalid M2 joint probabilities")
                    joint[r,te] = q
                    prob = fit.margins(q)
                else:
                    g = len(copies)
                    rng = np.random.default_rng(np.random.SeedSequence([BAG_SEED,b,r,f]))
                    indices = rng.integers(0,g,size=(LEARNERS,g))
                    inner[j,:,:g] = indices
                    member = np.empty((LEARNERS,len(te),2))
                    for learner, pos in enumerate(indices,1):
                        bag = np.concatenate([copies[i] for i in pos])
                        local = template("FULL").named_steps["preprocess"]
                        features,test = local.fit_transform(x.iloc[bag]),local.transform(held)
                        bagfit = [fit.binary(features,y[bag,t],cs[t],
                                   dict(context,stage="inner_bag",learner=learner,target=name))
                                  for t,name in enumerate(TARGETS)]
                        member[learner-1] = fit.pair_prob(bagfit,test)
                    prob = member.mean(axis=0)
                require(np.isfinite(prob).all() and ((0<=prob)&(prob<=1)).all(),"Invalid marginal probabilities")
                prediction[MODELS.index(m),r,te] = prob
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                errors.setdefault(m,[]).append(dict(repeat=r+1,fold=f+1,reason=str(error)))
        records.extend(fit.FIT_LOG)
        fit.FIT_LOG.clear()
    complete = np.isfinite(prediction).all(axis=(1,2,3))
    log = json.dumps(records,default=lambda x:x.item(),allow_nan=False)
    dst = destination/f"perturbation_{b:02d}.npz"
    tmp = dst.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream,perturbation=np.array(b),probability=prediction,joint_probability=joint,
                            complete=complete,outer_fold_order=np.array(list(parts))+1,
                            bag_draw_positions=inner,fit_records_json=np.array(log),
                            failures_json=np.array(json.dumps(errors)),seconds=np.array(time.monotonic()-t0))
    tmp.replace(dst)
    return b, complete.tolist(), len(records), time.monotonic()-t0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--reference-only",action="store_true")
    args = parser.parse_args()
    out = args.output_dir
    os.umask(0o077)
    out.mkdir(parents=True,exist_ok=True)
    private = out/"restricted"
    private.mkdir(mode=0o700,exist_ok=True)
    private.chmod(0o700)
    batches = private/"batches"
    batches.mkdir(exist_ok=True)
    require(not any(batches.glob("perturbation_*.npz")),"Existing batch outputs found. Use a new output path.")
    x,ids,communities,y,s,folds,params,enabled = reference(out)
    parts,draws = historical(folds,communities,private/"outer_training_draws.jsonl")
    write_json(private/"selected_full_parameters.json",[
        dict(repeat=r+1,fold=f+1,**z) for (r,f),z in params.items()])
    print(f"Reference ready for {len(enabled)}/5 models. Historical hashes verified for 500/500 training draws.",flush=True)
    if args.reference_only:
        return
    start = time.monotonic()
    jobs = []
    worker_args = (x,y,s,params,enabled,parts,draws)
    if args.workers==1:
        init_worker(*worker_args)
        for b in range(1,REPS+1):
            jobs.append(estimators(b,batches))
            if b==1 or b%5==0:
                print(f"Completed {b}/{REPS} perturbations in {time.monotonic()-start:.1f}s",flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,
                mp_context=multiprocessing.get_context("spawn"),initializer=init_worker,initargs=worker_args) as pool:
            fs = [pool.submit(estimators,b,batches) for b in range(1,REPS+1)]
            for future in concurrent.futures.as_completed(fs):
                jobs.append(future.result())
                if len(jobs)==1 or len(jobs)%5==0:
                    print(f"Completed {len(jobs)}/{REPS} perturbations in {time.monotonic()-start:.1f}s",flush=True)
    jobs.sort()
    ready = dict(zip(MODELS,np.sum([j[1] for j in jobs],axis=0).tolist()))
    write_json(out/"OPT04_RUN_RECORD.json",dict(
        status="FIT_COMPLETE",script_sha256=sha(Path(__file__)),execution_spec_sha256=sha(HERE/"OPT04_EXECUTION_SPEC.md"),
        reference_qc_sha256=sha(out/"OPT04_REFERENCE_QC.json"),STAB01_outer_draw_seed=STAB_SEED,
        opt04_internal_bag_seed=BAG_SEED,verified_STAB01_draw_log_sha256=DRAW_SHA,
        outer_perturbations=REPS,outer_training_draws=REPS*10,bag_learners=LEARNERS,worker_processes=args.workers,
        complete_by_model=ready,total_fit_records=sum(j[2] for j in jobs),wall_seconds=time.monotonic()-start,
        summed_perturbation_seconds=sum(j[3] for j in jobs),assets={f.name:sha(f) for f in private.iterdir() if f.is_file()},
        batches={f.name:sha(f) for f in sorted(batches.glob("*.npz"))},
        batch_array_axes={"probability":["model in B0/B1/M1/M2/M3 order","repeat","cohort row","M/R"],
                          "joint_probability":["repeat","cohort row","00/01/10/11"],
                          "bag_draw_positions":["repeat-fold task (order stored)","learner","ordered sampled outer occurrence position (0-based); 65535 padding"]},
        python=platform.python_version()))
    print(f"Finished planned refitting. Model-complete perturbations: {ready}",flush=True)


if __name__ == "__main__":
    main()
