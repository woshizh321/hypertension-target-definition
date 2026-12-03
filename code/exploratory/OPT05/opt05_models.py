"""OPT05 development uses CHARLS only. External data integrity is handled separately."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

CODE_HERE = Path(__file__).resolve().parent
import sys as _runtime_sys
_runtime_sys.path.insert(0, str(CODE_HERE.parent))
from private_workspace import workspace

HERE = workspace() / "PHASEIII" / CODE_HERE.name
ROOT = HERE.parents[1]
OPT02 = HERE.parent / "OPT02"
OPT03 = HERE.parent / "OPT03"
sys.path[:0] = [str(CODE_HERE.parent / name) for name in ("OPT03", "OPT02")]
import opt03_fit as core

MODELS, TARGETS, STATES = core.MODELS,core.TARGETS,core.STATES
SEED, LEARNERS, BOOT = 2026112705,50,2000
BASE = ["age","sbp","dbp","sex"]


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def ranked(score, ids, k, original_pos=None):
    pos = np.arange(len(ids))
    original = pos if original_pos is None else original_pos
    return np.lexsort((pos,original,ids,-score))[:k]


def protected(out):
    out.mkdir(parents=True,exist_ok=True)
    d = out/"restricted"
    d.mkdir(mode=0o700,exist_ok=True)
    d.chmod(0o700)
    return d


def charls():
    inherited = json.loads((OPT03/"OPT03_RUN_RECORD.json").read_text())
    require(inherited["status"]=="FIT_AND_EVALUATION_COMPLETE"
            and inherited["fit_script_sha256"]==sha(OPT03/"opt03_fit.py"),"OPT03 model method authority mismatch")
    x,template,ids,groups,y,state,folds,_,sources = core.original_assets()
    require(inherited["source_sha256"]==sources,"CHARLS frozen source differs from OPT03")
    return x.loc[:,BASE],template,ids,groups,y,state,folds,sources


def b0_fit(x,y,template):
    pair = []
    for j,t in enumerate(TARGETS):
        pipe = template("BASE")
        with warnings.catch_warnings(record=True) as log:
            warnings.simplefilter("always",ConvergenceWarning)
            pipe.fit(x,y[:,j])
        n = int(max(pipe.named_steps["model"].n_iter_))
        ok = n<3000 and not any(issubclass(w.category,ConvergenceWarning) for w in log)
        core.FIT_LOG.append(dict(model="B0",stage="final",target=t,C=1.,n_train=len(x),
                                 iterations=n,converged=ok))
        require(ok,"Final original C=1 BASE model did not converge")
        pair.append(pipe)
    return pair


def validate_development_folds(groups,state,folds):
    parts = []
    for r in range(2):
        require(set(folds[r])==set(range(5)), "Incomplete frozen validation folds")
        for f in range(5):
            tr,va = np.flatnonzero(folds[r]!=f),np.flatnonzero(folds[r]==f)
            require(not set(groups[tr])&set(groups[va]) and set(state[tr])=={0,1,2,3},
                    "Community leakage or missing development state")
            parts.append((r+1,f+1,tr,va))
    return parts


def tune(x,y,state,template,parts):
    grid,kappas = core.CS,core.KAPPAS
    bin_losses = np.empty((len(grid),len(parts),2))
    multi_losses = np.empty_like(bin_losses)
    cache = []
    for j,(r,f,tr,va) in enumerate(parts):
        prep = template("BASE").named_steps["preprocess"]
        a,u = prep.fit_transform(x.iloc[tr]),prep.transform(x.iloc[va])
        meta = dict(stage="development_cv",repeat=r,fold=f)
        trained = []
        for i,c in enumerate(grid):
            pair = [core.binary(a,y[tr,t],c,dict(meta,model="B1",target=name)) for t,name in enumerate(TARGETS)]
            trained.append(pair)
            bin_losses[i,j] = core.loss(y[va],core.pair_prob(pair,u))
            multi = core.multinomial(a,state[tr],c,dict(meta,model="M2",target="joint"))
            multi_losses[i,j] = core.loss(y[va],core.margins(multi.predict_proba(u)))
        cache.append((a,u,tr,va,trained,meta))
    ind = [core.choice(bin_losses[:,:,t].mean(axis=1)) for t in range(2)]
    cs = grid[ind]
    lambdas = 1/cs
    joint_index = core.choice(multi_losses.mean(axis=(1,2)))
    coupled_loss = np.empty((len(kappas),len(parts),2))
    max_identity = []
    for j,(a,u,tr,va,trained,meta) in enumerate(cache):
        pair = [trained[i][t] for t,i in enumerate(ind)]
        initial = np.stack([core.theta(e) for e in pair])
        independent = core.pair_prob(pair,u)
        for k,kappa in enumerate(kappas):
            gamma = kappa*np.sqrt(lambdas.prod())
            beta = core.coupled(a,y[tr],initial,lambdas,gamma,
                                dict(meta,model="M1",target="both",kappa=kappa))
            p = core.coupled_predict(u,beta)
            if kappa==0:
                err = float(np.max(np.abs(p-independent)))
                require(err<=core.IDENTITY_TOL,"Development gamma=0 comparison failed")
                max_identity.append(err)
                p = independent
            coupled_loss[k,j] = core.loss(y[va],p)
    kappa_index = core.choice(coupled_loss.mean(axis=(1,2)))
    hyper = []
    split_rows = []
    for t,name in enumerate(TARGETS):
        for i,c in enumerate(grid):
            hyper.append(dict(model="B1",target=name,parameter="C",candidate=c,selected=i==ind[t],
                              development_log_loss=bin_losses[i,:,t].mean()))
            for j,(r,f,_,_) in enumerate(parts):
                split_rows.append(dict(model="B1",target=name,parameter="C",candidate=c,repeat=r,fold=f,
                                       validation_log_loss=bin_losses[i,j,t]))
    for m,par,values,idx,scores in [("M1","kappa",kappas,kappa_index,coupled_loss),
                                     ("M2","C",grid,joint_index,multi_losses)]:
        for i,value in enumerate(values):
            hyper.append(dict(model=m,target="both",parameter=par,candidate=value,selected=i==idx,
                              development_log_loss=scores[i].mean(),M_development_log_loss=scores[i,:,0].mean(),
                              R_development_log_loss=scores[i,:,1].mean()))
            for j,(r,f,_,_) in enumerate(parts):
                for t,name in enumerate(TARGETS):
                    split_rows.append(dict(model=m,target=name,parameter=par,candidate=value,repeat=r,fold=f,
                                           validation_log_loss=scores[i,j,t]))
    for t,name in enumerate(TARGETS):
        hyper.append(dict(model="B0",target=name,parameter="C",candidate=1.,selected=True))
        hyper.append(dict(model="M3",target=name,parameter="C_from_B1",candidate=cs[t],selected=True,learners=LEARNERS))
    return cs,float(kappas[kappa_index]),float(grid[joint_index]),max(max_identity),hyper,split_rows


def final_models(x,y,state,groups,template,b0,cs,kappa,multi_c,d):
    prep = template("BASE").named_steps["preprocess"]
    a = prep.fit_transform(x)
    scope = dict(stage="final")
    b1 = [core.binary(a,y[:,t],cs[t],dict(scope,model="B1",target=name)) for t,name in enumerate(TARGETS)]
    initial = np.stack([core.theta(m) for m in b1])
    lambdas = 1/cs
    zero = core.coupled(a,y,initial,lambdas,0.,dict(scope,model="M1_zero_check",target="both",kappa=0.))
    err = float(np.max(np.abs(core.coupled_predict(a,zero)-core.pair_prob(b1,a))))
    require(err<=core.IDENTITY_TOL,"Final gamma=0 comparison failed")
    gamma = kappa*np.sqrt(lambdas.prod())
    if kappa:
        beta = core.coupled(a,y,initial,lambdas,gamma,dict(scope,model="M1",target="both",kappa=kappa))
    else:
        beta = initial.copy()
        core.FIT_LOG.append(dict(scope,model="M1",target="both",kappa=0.,gamma=0.,n_train=len(x),
                                 iterations=0,converged=True,reuses_B1=True))
    multinom = core.multinomial(a,state,multi_c,dict(scope,model="M2",target="joint"))
    bag = []
    keys = np.unique(groups)
    rows = {g:np.flatnonzero(groups==g) for g in keys}
    rng = np.random.default_rng(np.random.SeedSequence([SEED,1]))
    draws = []
    for b in range(1,LEARNERS+1):
        order = rng.choice(keys,size=len(keys),replace=True).tolist()
        ix = np.concatenate([rows[g] for g in order])
        trans = template("BASE").named_steps["preprocess"]
        ab = trans.fit_transform(x.iloc[ix])
        models = [core.binary(ab,y[ix,t],cs[t],dict(stage="bag",model="M3",target=name,learner=b))
                  for t,name in enumerate(TARGETS)]
        bag.append((trans,models))
        draws.append(dict(learner=b,sampled_rows=len(ix),ordered_training_communities=order))
    (d/"CHARLS_bag_draws.jsonl").write_text("".join(json.dumps(z)+"\n" for z in draws))
    params = dict(C_M=float(cs[0]),C_R=float(cs[1]),lambda_M=float(lambdas[0]),lambda_R=float(lambdas[1]),
                  kappa=kappa,gamma=float(gamma),C_multinomial=multi_c,bag_learners=len(bag))
    names = ["intercept",*prep.get_feature_names_out()]
    coef = pd.DataFrame(dict(feature=names,B1_M=initial[0],B1_R=initial[1],M1_M=beta[0],M1_R=beta[1],
                             change_M=beta[0]-initial[0],change_R=beta[1]-initial[1]))
    return dict(B0=b0,preprocess=prep,B1=b1,M1=beta,M1_zero=zero,M2=multinom,M3=bag,parameters=params),coef,err


def predict(pack,features):
    """Only baseline features enter this function."""
    require(list(features.columns)==BASE,"External scoring received an unexpected feature set")
    a = pack["preprocess"].transform(features)
    p0 = core.pair_prob(pack["B0"],features)
    p1 = core.pair_prob(pack["B1"],a)
    zero = core.coupled_predict(a,pack["M1_zero"])
    err = float(np.max(np.abs(zero-p1)))
    require(err<=core.IDENTITY_TOL,"External gamma=0 comparison failed")
    c = core.coupled_predict(a,pack["M1"]) if pack["parameters"]["kappa"] else p1.copy()
    q = pack["M2"].predict_proba(a)
    require(np.isfinite(q).all() and ((0<=q)&(q<=1)).all()
            and np.max(np.abs(q.sum(axis=1)-1))<=1e-12,"Invalid M2 external simplex")
    member = np.stack([core.pair_prob(pair,tr.transform(features)) for tr,pair in pack["M3"]])
    p = np.stack([p0,p1,c,core.margins(q),member.mean(axis=0)])
    require(np.isfinite(p).all() and ((0<=p)&(p<=1)).all(),"Invalid external predictions")
    return p,q,member,err


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["baseline","develop"])
    parser.add_argument("--output-dir",type=Path,required=True)
    args = parser.parse_args()
    out = args.output_dir
    d = protected(out)
    os.umask(0o077)
    with threadpool_limits(1):
        x,template,ids,groups,y,state,folds,sources = charls()
        if args.action=="baseline":
            require(not (d/"CHARLS_B0.joblib").exists(),"Existing OPT05 B0 found")
            pack = b0_fit(x,y,template)
            joblib.dump(pack,d/"CHARLS_B0.joblib",compress=3)
            write_json(d/"B0_development_identity.json",dict(model_sha256=sha(d/"CHARLS_B0.joblib"),
                sources=sources,fit_records=core.FIT_LOG,phase1_environment=platform.python_version()))
            print("Original B0 trained only on frozen CHARLS.",flush=True)
            return
        require(not (out/"OPT05_DEVELOPMENT_RECORD.json").exists(),"Existing development outputs found")
        gate = json.loads((out/"OPT05_BASELINE_QC.json").read_text())
        require(any(z["status"]=="ready" for z in gate["external"].values()),"No verified historical external B0 cohort")
        require(sha(d/"CHARLS_B0.joblib")==gate["b0_model_sha256"],"Baseline model changed after QC")
        b0 = joblib.load(d/"CHARLS_B0.joblib")
        cs,kappa,mc,cv_err,hyper,splits = tune(x,y,state,template,validate_development_folds(groups,state,folds))
        pack,coef,final_err = final_models(x,y,state,groups,template,b0,cs,kappa,mc,d)
        joblib.dump(pack,d/"CHARLS_frozen_OPT05_models.joblib",compress=3)
        pd.DataFrame(hyper).to_csv(out/"OPT05_FINAL_HYPERPARAMETERS.csv",index=False,float_format="%.15g")
        pd.DataFrame(splits).to_csv(d/"CHARLS_development_cv_losses.csv",index=False,float_format="%.15g")
        pd.DataFrame(core.FIT_LOG).to_csv(d/"CHARLS_fit_log.csv",index=False,float_format="%.15g")
        coef.to_csv(out/"OPT05_FINAL_COUPLED_COEFFICIENTS.csv",index=False,float_format="%.15g")
        env = {name:importlib.metadata.version(name) for name in
               ["numpy","pandas","scipy","scikit-learn","statsmodels","pyarrow","joblib","threadpoolctl"]}
        write_json(out/"OPT05_DEVELOPMENT_RECORD.json",dict(
            status="CHARLS_MODELS_FROZEN", development_n=len(x),M_events=int(y[:,0].sum()),R_events=int(y[:,1].sum()),
            training_communities=len(set(groups)), parameter_selection_folds=10, selected=pack["parameters"],
            charls_development_groups="two frozen repeats of five community folds",
            gamma0_max_cv=cv_err,gamma0_max_final_CHARLS=final_err,gamma0_tolerance=core.IDENTITY_TOL,
            main_seed=SEED,bag_seed_entropy=[SEED,1], fit_records_after_B0=len(core.FIT_LOG),
            fit_records_all_converged=all(bool(z["converged"]) for z in core.FIT_LOG), python=platform.python_version(),
            packages=env,fit_sha256=sha(Path(__file__)),opt03_fit_sha256=sha(OPT03/"opt03_fit.py"),
            execution_spec_sha256=sha(HERE/"OPT05_EXECUTION_SPEC.md"), source_sha256=sources,
            baseline_qc_sha256=sha(out/"OPT05_BASELINE_QC.json"),
            assets={f.name:sha(f) for f in [d/"CHARLS_B0.joblib",d/"CHARLS_frozen_OPT05_models.joblib",
                      d/"CHARLS_bag_draws.jsonl",d/"CHARLS_development_cv_losses.csv",d/"CHARLS_fit_log.csv"]}))
        print("Final five CHARLS-only strategies frozen.",flush=True)


if __name__=="__main__":
    main()
