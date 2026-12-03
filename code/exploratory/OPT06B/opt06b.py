"""OPT06B. One fixed-margin log odds ratio fit only in training.
Fixed eta interval [-8,8]; original B0 fits only for missing inner predictions.
Internal joint OOF predictions are assembled within repeat, then averaged.
"""
import argparse
import hashlib
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize_scalar
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

CODE_HERE = Path(__file__).resolve().parent
import sys as _runtime_sys
_runtime_sys.path.insert(0, str(CODE_HERE.parent))
from private_workspace import workspace

HERE = workspace() / "PHASEIII" / CODE_HERE.name
OPT03=HERE.parent/"OPT03"
OPT05=HERE.parent/"OPT05"
sys.path.insert(0, str(CODE_HERE.parent / "OPT05"))
from opt05_external import authority,binary_small,external_input,independent,joint_losses
from opt05_models import core,ranked

BLOCKS=("FULL","BASE")
STATES=("00","01","10","11")
TARGETS=("M","R")
BOUND=(-8.,8.)
FLOOR=1e-15
FIT_RECORDS=[]


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def quad_joint(p,eta):
    """Solve the Plackett/Dale 2×2 equation with adaptive margin reflection.

    Work in cells where both success margins are at most one half. With
    s=a+b the rationalized smaller root is 2*theta*a*b/(A+sqrt(D)),
    A=1+(theta-1)*s. The reflection flips the log OR iff exactly one
    outcome changes coding. No clipping or normalization of four cells.
    """
    if eta==0.:
        return independent(p)
    fa,fb=(p>.5).T
    a,b=np.where(p>.5,1-p,p).T
    logor=np.where(fa^fb,-eta,eta)
    theta=np.exp(logor)
    delta=np.expm1(logor)
    A=1+delta*(a+b)
    D=np.empty_like(A)
    plus=delta>=0
    # For theta>=1, this nonnegative discriminant expression avoids subtracting
    # nearly equal squares. For theta<1 the alternate expression is a sum.
    D[plus]=(1+2*delta*(a*(1-b)+b*(1-a))+np.square(delta*(a-b)))[plus]
    D[~plus]=(np.square(A)-4*delta*theta*a*b)[~plus]
    x=(2*theta*a*b)/(A+np.sqrt(D))
    q=np.column_stack([((1-a)-b)+x,b-x,a-x,x])
    offset=2*fa.astype(int)+fb.astype(int)
    return q[np.arange(len(q))[:,None],np.arange(4)[None,:]^offset[:,None]]


def preserved_margins(q):
    return core.margins(q)


def check_joint(p,q):
    require(np.isfinite(q).all() and (q>=0).all() and (q<=1).all(),"Invalid fixed-margin joint probabilities")
    sumerr=float(np.max(np.abs(q.sum(axis=1)-1)))
    err=np.max(np.abs(preserved_margins(q)-p),axis=0)
    lower=np.maximum(0,p.sum(axis=1)-1.)
    upper=p.min(axis=1)
    tol=3e-15
    require(sumerr<=tol and err.max()<=tol and np.all(q[:,3]>=lower-tol) and np.all(q[:,3]<=upper+tol),
            "Fixed-margin simplex or Frechet check failed")
    return float(err[0]),float(err[1]),sumerr


def numerical_self_check():
    values=[0.,1e-250,1e-80,1e-15,1e-8,.001,.1,.5,.9,1-1e-8,1-1e-15,1.]
    pairs=np.array([(a,b) for a in values for b in values])
    require(np.array_equal(quad_joint(pairs,0.),independent(pairs)),"Independence not recovered exactly")
    maxerr=0.
    maxor=0.
    for logor in np.linspace(-8,8,33):
        q=quad_joint(pairs,logor)
        maxerr=max(maxerr,*check_joint(pairs,q))
        # Check log OR where all four cells are accurately representable and
        # numerator cell pairs are away from the subnormal range.
        select=(q.min(axis=1)>1e-100)&(pairs.min(axis=1)>0)&(pairs.max(axis=1)<1)
        logq=np.log(q[select])
        err=np.max(np.abs(logq@np.array([1.,-1.,-1.,1.])-logor))
        maxor=max(maxor,float(err))
        require(err<1e-9,"Stress-grid OR recovery failure")
    return dict(margin_pairs=len(pairs),eta_grid_points=33,max_absolute_probability_error=maxerr,
                max_interior_log_OR_error=maxor,eta0_exact_product=True)


def loss_vec(yy,q):
    return -np.log(np.maximum(q[np.arange(len(yy)),yy],FLOOR))


def fit_eta(p,y,meta):
    require(len(p)==len(y) and len(p)>0 and np.isfinite(p).all() and ((p>0)&(p<1)).all(),
            "Invalid association training scores")
    require(set(y)==set(range(4)),"Joint training likelihood lacks a state")
    def objective(eta):
        return float(loss_vec(y,quad_joint(p,eta)).sum())

    fit=minimize_scalar(objective,bounds=BOUND,method="bounded",options={"xatol":1e-10,"maxiter":500})
    require(fit.success and np.isfinite(fit.fun),"Bounded eta optimization failed")
    eta=float(fit.x)
    # Fixed-grid and endpoint diagnostics assess the numerical minimum without
    # widening the search or using any evaluation outcomes.
    grid=np.linspace(*BOUND,65)
    score=np.array([objective(v) for v in grid])
    require(fit.fun<=score.min()+1e-8,"Unresolved global eta grid diagnostic")
    dx=1e-3
    curvature=(objective(eta+dx)-2*fit.fun+objective(eta-dx))/dx**2
    at_boundary=min(eta-BOUND[0],BOUND[1]-eta)<=1e-5 or min(score[0],score[-1])<=fit.fun+1e-8
    require(not at_boundary and curvature>1e-6,"Association estimate at boundary or numerically flat")
    check_joint(p,quad_joint(p,eta))
    return dict(meta,training_n=len(y),train_00=int((y==0).sum()),train_01=int((y==1).sum()),
                train_10=int((y==2).sum()),train_11=int((y==3).sum()),eta=eta,theta=float(np.exp(eta)),
                objective_joint_nll=float(fit.fun),independence_nll=objective(0.),lower_eta=BOUND[0],
                upper_eta=BOUND[1],at_search_boundary=bool(at_boundary),solver_status="converged",
                function_evaluations=int(fit.nfev),curvature=float(curvature))


def check_rows(frame,ids,y,fold_col=None):
    require(len(frame)==len(ids) and np.array_equal(frame.row,np.arange(len(ids)))
            and np.array_equal(frame.id.astype(str),ids) and np.array_equal(frame[["M1","R1"]],y),
            "Saved OPT03 score/participant/label alignment mismatch")
    if fold_col is not None:
        require(np.array_equal(frame.fold,fold_col+1),"Saved OPT03 original outer fold mismatch")


def charls_assets():
    lock=json.loads((OPT03/"OPT03_RUN_RECORD.json").read_text())
    require(lock["status"]=="FIT_AND_EVALUATION_COMPLETE" and sha(OPT03/"opt03_fit.py")==lock["fit_script_sha256"],
            "OPT03 training specification authority mismatch")
    d=OPT03/"restricted"
    files=["cohort_key.parquet","inner_validation_assignments.parquet","average_predictions.parquet",
           "outer_and_repeat_predictions.parquet","multinomial_joint_predictions.parquet"]
    require(all(sha(d/f)==lock["restricted_assets"][f] for f in files),"Required OPT03 protected artifact hash mismatch")
    x,template,ids,groups,y,state,outer,saved,sources=core.original_assets()
    require(sources==lock["source_sha256"],"Phase I identity differs from OPT03")
    key=pd.read_parquet(d/"cohort_key.parquet").sort_values("row")
    check_rows(key,ids,y)
    require(np.array_equal(key.community.astype(str),groups)
            and np.array_equal(key[["fold_repeat_1","fold_repeat_2"]].to_numpy().T-1,outer),
            "Frozen community mapping mismatch")
    inner=pd.read_parquet(d/"inner_validation_assignments.parquet")
    require(set(inner.repeat)=={1,2} and set(inner.outer_fold)=={1,2,3,4,5}
            and set(inner.inner_fold)=={1,2,3,4} and not inner.duplicated(["repeat","outer_fold","row"]).any(),
            "Invalid stored OPT03 inner assignment indexes")
    rep=pd.read_parquet(d/"outer_and_repeat_predictions.parquet")
    ave=pd.read_parquet(d/"average_predictions.parquet")
    states=pd.read_parquet(d/"multinomial_joint_predictions.parquet")
    return x,template,ids,groups,y,state,outer,saved,inner,rep,ave,states,sources


def internal_predictions(block,ids,y,outer,saved,rep,ave,states):
    pm={}
    for m in ("B0","B1","M2"):
        for r in (1,2):
            records=rep.loc[rep.block.eq(block)&rep.model.eq(m)&rep.repeat.eq(r)].sort_values("row")
            check_rows(records,ids,y,outer[r-1])
            pm[m,r]=records[["p_M","p_R"]].to_numpy()
        records=ave.loc[ave.block.eq(block)&ave.model.eq(m)].sort_values("row")
        check_rows(records,ids,y)
        pm[m,0]=records[["p_M","p_R"]].to_numpy()
        require(np.array_equal(pm[m,0],np.mean([pm[m,1],pm[m,2]],axis=0)),"Stored averaged margins differ from repeats")
    require(np.array_equal(pm["B0",0],saved[[f"{block}_M",f"{block}_R"]]),"Historical B0 stored scores changed")
    q={}
    for r in (0,1,2):
        records=states.loc[states.block.eq(block)&states.repeat.eq(r)].sort_values("row")
        check_rows(records,ids,y,outer[r-1] if r else None)
        q[r]=records[[f"p{s}" for s in STATES]].to_numpy()
        check_joint(pm["M2",r],q[r])
    require(np.array_equal(q[0],np.mean([q[1],q[2]],axis=0)),"Stored J1 joint average mismatch")
    return pm,q


def inner_oof(block,r,f,x,y,state,groups,outer,inner,template):
    tr=np.flatnonzero(outer[r-1]!=f-1)
    te=np.flatnonzero(outer[r-1]==f-1)
    assignments=inner.loc[inner.repeat.eq(r)&inner.outer_fold.eq(f)].sort_values("row")
    require(np.array_equal(assignments.row,tr),"Inner cohort is not exactly the outer training cohort")
    require(not set(groups[te])&set(groups[tr]),"Outer community leakage")
    labels=assignments.inner_fold.to_numpy()
    require(set(labels)=={1,2,3,4},"Some inner folds absent")
    p=np.full((len(tr),2),np.nan)
    for g in (1,2,3,4):
        train=tr[labels!=g]
        valid=tr[labels==g]
        require(not set(groups[train])&set(groups[valid]) and not np.intersect1d(te,valid).size
                and set(state[train])==set(range(4)),"Inner training design/leakage violation")
        for t,tgt in enumerate(TARGETS):
            est=template(block)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always",ConvergenceWarning)
                est.fit(x.iloc[train],y[train,t])
            iterations=int(max(est.named_steps["model"].n_iter_))
            ok=iterations<3000 and not any(issubclass(z.category,ConvergenceWarning) for z in w)
            FIT_RECORDS.append(dict(block=block,repeat=r,outer_fold=f,inner_fold=g,target=tgt,n_train=len(train),
                                    n_scored=len(valid),iterations=iterations,converged=ok))
            require(ok,"Original B0 inner ridge did not converge")
            p[labels==g,t]=est.predict_proba(x.iloc[valid])[:,1]
    require(np.isfinite(p).all(),"Inner B0 OOF coverage failed")
    return tr,te,p


def evaluate_rows(meta,q,y):
    truth=y@[2,1]
    count=np.bincount(truth,minlength=4); n=len(y)
    per,cal=[],[]
    for m,qs in q.items():
        joint,brier=joint_losses(truth,qs)
        per.append(dict(meta,model=m,component="four_state",joint_log_loss=joint,multiclass_brier=brier,
                        joint_positive_events=int(count[3]),any_positive_events=int(n-count[0])))
        for label,obs,risk in [("joint_positive",(truth==3).astype(int),qs[:,3]),
                               ("any_positive",(truth!=0).astype(int),1-qs[:,0])]:
            per.append(dict(meta,model=m,component=label,events=int(obs.sum()),**binary_small(obs,risk)))
        for j,s in enumerate(STATES):
            exp=qs[:,j].sum()
            cal.append(dict(meta,model=m,state=s,observed_events=int(count[j]),observed_proportion=count[j]/n,
                            mean_predicted_probability=qs[:,j].mean(),expected_events=exp,
                            observed_minus_expected_events=count[j]-exp,observed_minus_expected_pp=100*(count[j]-exp)/n,
                            observed_expected_ratio=count[j]/exp if exp else np.nan))
    return per,cal


def keep_margins(meta,base,q,y,ids):
    eM,eR,simplex=check_joint(base,q)
    # The evaluated J2 margins are exactly the original saved probabilities;
    # the reconstructed sums above only check the joint distribution.
    j2=base.copy()
    ans=[]
    for t,target in enumerate(TARGETS):
        a,b=base[:,t],j2[:,t]
        pick_a=ranked(a,ids,meta["capacity"])
        pick_b=ranked(b,ids,meta["capacity"])
        aa,bb=core.marginal_metrics(y[:,t],a),core.marginal_metrics(y[:,t],b)
        fields={}
        for label in ("AUROC","AP","log_loss","Brier"):
            fields[f"B0_{label}"]=aa[label]
            fields[f"J2_{label}"]=bb[label]
            fields[f"{label}_difference"]=bb[label]-aa[label]
        row=dict(meta,target=target,max_recovery_error=(eM,eR)[t],max_simplex_error=simplex,
                 reported_margin_max_abs_error=float(np.max(np.abs(a-b))),identical_reported_margin=np.array_equal(a,b),
                 identical_risk_order=np.array_equal(np.lexsort((np.arange(len(ids)),ids,-a)),
                                                     np.lexsort((np.arange(len(ids)),ids,-b))),
                 identical_selected_list=np.array_equal(pick_a,pick_b),
                 B0_captured=int(y[pick_a,t].sum()),J2_captured=int(y[pick_b,t].sum()),**fields)
        require(all(row[k] for k in ["identical_reported_margin","identical_risk_order","identical_selected_list"])
                and all(row[f"{label}_difference"]==0 for label in ("AUROC","AP","log_loss","Brier"))
                and row["B0_captured"]==row["J2_captured"],"Marginal preservation check failed")
        ans.append(row)
    return ans


def score_components(y,q):
    states=y@[2,1]
    both=np.clip(q[:,3],1e-9,1-1e-9)
    return np.column_stack([loss_vec(states,q),np.square(q-np.eye(4)[states]).sum(axis=1),
                            -np.log(np.where(states==3,both,1-both))])


METRICS=("joint_log_loss","multiclass_brier","joint_positive_binary_log_loss")


def paired(meta,y,preds,replicates=None):
    score={m:score_components(y,q) for m,q in preds.items()}
    result=[]
    for m in preds:
        if m=="J2":
            continue
        for j,n in enumerate(METRICS):
            a,b=score["J2"][:,j].mean(),score[m][:,j].mean()
            row=dict(meta,model="J2",comparator=m,comparison_role="primary" if m=="J0" and j==0 else
                     "secondary" if m in {"J0","J1"} else "historical_or_supplemental",
                     metric=n,J2_value=a,comparator_value=b,difference_J2_minus_comparator=a-b,
                     relative_change_pct=100*(a-b)/b)
            if replicates is not None:
                v=replicates[:,list(preds).index("J2"),j]-replicates[:,list(preds).index(m),j]
                v=v[np.isfinite(v)]
                lo,hi=np.percentile(v,[2.5,97.5],method="linear") if len(v) else [np.nan,np.nan]
                row.update(conditional_ci95_low=lo,conditional_ci95_high=hi,bootstrap_valid=len(v),
                           bootstrap_invalid=len(replicates)-len(v),
                           bootstrap_invalid_reason="" if len(v)==len(replicates) else "nonfinite_score")
            result.append(row)
    return result


def charls_conditionals(block,assets,private):
    x,template,ids,groups,y,state,outer,saved,inner,rep,ave,states,_=assets
    pm,j1=internal_predictions(block,ids,y,outer,saved,rep,ave,states)
    rows=[]
    archive=[]
    models={}
    for r in (1,2):
        b0=pm["B0",r]
        j2=np.full((len(ids),4),np.nan)
        for f in range(1,6):
            tr,te,p=inner_oof(block,r,f,x,y,state,groups,outer,inner,template)
            fields=dict(cohort="CHARLS",predictor_set=block,estimation_context="inner_OOF_of_outer_training",
                        repeat=r,outer_fold=f,validation_n=len(te))
            info=fit_eta(p,state[tr],fields)
            j2[te]=quad_joint(b0[te],info["eta"])
            check_joint(b0[te],j2[te])
            rows.append(info)
            archive.append(pd.DataFrame(dict(repeat=r,outer_fold=f,row=tr,id=ids[tr],p_M=p[:,0],p_R=p[:,1],
                                              joint_state=state[tr],eta=info["eta"])))
        check_joint(b0,j2)
        models[r]={"J0":independent(b0),"J1":j1[r],"J2":j2,"B1_product":independent(pm["B1",r])}
    models[0]={label:np.mean([models[1][label],models[2][label]],axis=0) for label in ("J0","J1","J2")}
    models[0]["J0_historical_product_of_means"]=independent(pm["B0",0])
    models[0]["B1_product"]=independent(pm["B1",0])
    for name in ("J0","J2","J0_historical_product_of_means"):
        check_joint(pm["B0",0],models[0][name])
    pd.concat(archive).to_parquet(private/f"CHARLS_{block}_association_inner_OOF.parquet",index=False)
    path=private/f"CHARLS_{block}_actual_joint_predictions.npz"
    np.savez_compressed(path,id=ids.astype(str),M1=y[:,0],R1=y[:,1],states=np.array(STATES),
                        original_outer_fold=outer+1,B0_original_margin=np.stack([pm["B0",r] for r in (0,1,2)]),
                        **{f"{m}_repeat_{r}":v for r,rr in models.items() for m,v in rr.items()})
    return pm,models,rows


def historical_external(ds,run):
    d=OPT05/"restricted"
    files=[f"{ds}_evaluation_key.parquet",f"{ds}_external_predictions.npz",f"{ds}_paired_cluster_bootstrap.npz"]
    require(all(sha(d/f)==run["restricted_asset_sha256"][f] for f in files),"OPT05 protected external digest mismatch")
    sources={}
    _,ids,y,frozen,_,groups,reason,design=external_input(ds,sources)
    require(all(run["source_sha256"].get(k)==v for k,v in sources.items()),"OPT05 external source mismatch")
    require(groups is not None,f"OPT05 grouping unavailable: {reason}")
    key=pd.read_parquet(d/files[0]).sort_values("row")
    check_rows(key,ids,y)
    require(all(key[c].equals(design[c]) for c in design.columns),"External source cluster or stratum mismatched")
    with np.load(d/files[1]) as z:
        model_ids=list(z["models"])
        joint_ids=list(z["joint_models"])
        p=z["probability"]
        require(np.array_equal(z["targets"],TARGETS) and np.array_equal(z["states"],STATES),"External probability axes mismatch")
        b0,b1=p[[model_ids.index("B0"),model_ids.index("B1")]]
        require(np.array_equal(b0,frozen),"External B0 fails historical identity")
        j1=z["joint_probabilities"][joint_ids.index("M2")]
        check_joint(p[model_ids.index("M2")],j1)
        require(np.array_equal(independent(b0),z["joint_probabilities"][joint_ids.index("B0_independence")])
                and np.array_equal(independent(b1),z["joint_probabilities"][joint_ids.index("B1_independence")]),
                "Stored OPT05 product outcome arrays mismatch")
    with np.load(d/files[2]) as z:
        require(np.array_equal(z["replicate"],np.arange(1,2001)),"OPT05 paired replicate identifiers differ")
        require(tuple(z["joint_metrics"])==("joint_log_loss","multiclass_brier"),"OPT05 bootstrap metric identity")
        prior={m:z["joint"][:,i] for i,m in enumerate(z["joint_models"])}
        counts=z["draw_stats_n_k_M_R"]
    return ids,y,b0,b1,j1,groups,prior,counts,sources


def bootstrap(ds,y,groups,preds,prior,counts,run,path):
    bootstrap_meta=run["evaluated"][ds]["bootstrap"]
    entropy=list(map(int,bootstrap_meta["seed_entropy"].split("/")))
    rng=np.random.default_rng(np.random.SeedSequence(entropy))
    scores=np.stack([score_components(y,q) for q in preds.values()])
    b=np.empty((2000,len(preds),len(METRICS)))
    multiplicity=np.empty((2000,len(y)),dtype=np.uint16)
    diag_max=0.
    for j in range(2000):
        draw=authority.draw(groups,rng)
        freq=np.bincount(draw,minlength=len(y))
        require(np.array_equal(counts[j],[len(draw),(len(draw)+9)//10,*y[draw].sum(axis=0)]),
                "OPT05 bootstrap diagnostics fail exact reuse")
        multiplicity[j]=freq
        b[j]=scores[:,draw,:].mean(axis=1)
        for label,method in [("J0","B0_independence"),("J1","M2"),("B1_product","B1_independence")]:
            delta=np.max(np.abs(b[j,list(preds).index(label),:2]-prior[method][j]))
            diag_max=max(diag_max,float(delta))
            require(delta<=1e-12,"OPT05 bootstrap score fingerprint changed")
    np.savez_compressed(path,replicate=np.arange(1,2001),multiplicity_by_cohort_row=multiplicity,
                        models=np.array(list(preds)),scores=b,metrics=np.array(METRICS),draw_stats=counts)
    return b,dict(bootstrap_attempted=len(b),bootstrap_score_max_abs_error_vs_OPT05=diag_max,
                   historical_draw_records="regenerated_with_exact_counts_and_3_models_x_2_scores_match",
                   seed_entropy=entropy)


def run(out,private):
    self_qc=numerical_self_check()
    assets=charls_assets()
    x,template,ids,groups,y,state,outer,saved,inner,rep,ave,states,sources=assets
    parameters,perf,cal,margin,comparisons=[],[],[],[],[]
    failures,support,source_ext={}, {},{}
    cached={}
    for block in BLOCKS:
        try:
            pm,models,rows=charls_conditionals(block,assets,private)
            parameters.extend(rows)
            for r in (0,1,2):
                meta=dict(cohort="CHARLS",predictor_set=block,view="repeat_joint_average" if r==0 else "repeat_specific",
                          repeat=r,n=len(y),M_events=int(y[:,0].sum()),R_events=int(y[:,1].sum()),capacity=531)
                rr,ss=evaluate_rows(meta,models[r],y)
                perf.extend(rr); cal.extend(ss)
                margin.extend(keep_margins(meta,pm["B0",r],models[r]["J2"],y,ids))
                comparisons.extend(paired(meta,y,models[r]))
            cached[block]=pm["B0",0]
            support[f"CHARLS/{block}"]=dict(status="complete",outer_tasks=10,participants=len(y))
        except (ValueError,KeyError,OSError) as error:
            failures[f"CHARLS/{block}"]=str(error)
    # Keep final external development independent of an internal fitting failure.
    # The final eta estimand uses authoritative existing averaged B0, one row per person.
    try:
        pdev=saved[["BASE_M","BASE_R"]].to_numpy()
        if "BASE" in cached:
            require(np.array_equal(pdev,cached["BASE"]),"Final CHARLS saved BASE margins mismatch")
        final=fit_eta(pdev,state,dict(cohort="CHARLS",predictor_set="BASE",
                      estimation_context="final_CHARLS_one_average_OOF_per_person",
                      repeat=0,outer_fold=0,validation_n=0))
        parameters.append(final)
        np.savez_compressed(private/"CHARLS_final_BASE_association_input.npz",id=ids.astype(str),
                            margin=pdev,joint_state=state,final_eta=np.array(final["eta"]))
    except (ValueError,KeyError,OSError) as error:
        failures["final_BASE_development"]=str(error)
        final=None

    if final is not None:
        run05=json.loads((OPT05/"OPT05_RUN_RECORD.json").read_text())
        require(run05["status"] in {"EVALUATION_COMPLETE","PARTIAL_EVALUATION"},"OPT05 frozen evaluation incomplete")
        for ds in ("ELSA","HRS"):
            try:
                i,yy,b0,b1,j1,design,prior,counts,ext=historical_external(ds,run05)
                source_ext.update(ext)
                q2=quad_joint(b0,final["eta"])
                check_joint(b0,q2)
                p={"J0":independent(b0),"J1":j1,"J2":q2,"B1_product":independent(b1)}
                meta=dict(cohort=ds,predictor_set="BASE",view="external_frozen",repeat=0,n=len(yy),
                          M_events=int(yy[:,0].sum()),R_events=int(yy[:,1].sum()),capacity=(len(yy)+9)//10)
                rr,ss=evaluate_rows(meta,p,yy);perf.extend(rr);cal.extend(ss)
                margin.extend(keep_margins(meta,b0,q2,yy,i))
                np.savez_compressed(private/f"{ds}_actual_joint_predictions.npz",id=i.astype(str),M1=yy[:,0],
                                   R1=yy[:,1],states=np.array(STATES),B0_original_margin=b0,**p)
                try:
                    samples,qc=bootstrap(ds,yy,design,p,prior,counts,run05,private/f"{ds}_OPT05_paired_resampling.npz")
                    comparisons.extend(paired(meta,yy,p,samples))
                    support[f"{ds}/BASE"]=dict(status="complete",participants=len(yy),**qc)
                except (ValueError,KeyError,OSError) as error:
                    failures[f"{ds}/BASE_bootstrap"]=str(error)
                    comparisons.extend(paired(meta,yy,p))
                    support[f"{ds}/BASE"]=dict(status="point_estimates_only",participants=len(yy))
            except (ValueError,KeyError,OSError) as error:
                failures[f"{ds}/BASE"]=str(error)
    pd.DataFrame(FIT_RECORDS).to_csv(private/"CHARLS_B0_inner_fit_records.csv",index=False)
    names={"ASSOCIATION_PARAMETERS":parameters,"JOINT_PERFORMANCE":perf,"JOINT_STATE_CALIBRATION":cal,
           "MARGINAL_PRESERVATION":margin,"PAIRED_COMPARISONS":comparisons}
    digests={}
    for name,result in names.items():
        if result:
            path=out/f"OPT06B_{name}.csv"
            pd.DataFrame(result).to_csv(path,index=False,float_format="%.16g")
            digests[path.name]=sha(path)
    record=dict(status="COMPLETE" if len(support)==4 and not failures else "PARTIAL" if support else "BLOCKED",
                source_checks=support,failed_branches=failures,probability_self_checks=self_qc,
                b0_missing_inner_fits=len(FIT_RECORDS),b0_missing_inner_fits_converged=sum(bool(z["converged"]) for z in FIT_RECORDS),
                internal_aggregation="within-repeat J0 and J2, which are then averaged. J1 archived joint averages verified.",
                main_external_parameter_estimation="one joint likelihood term per CHARLS participant using the average saved B0 OOF margins",
                joint_scoring_floor=FLOOR,ROOT_algorithm="margin reflection and rationalized quadratic root",
                source_PhaseI_sha256=sources,source_external_sha256=source_ext,
                opt03_run_sha256=sha(OPT03/"OPT03_RUN_RECORD.json"),opt05_run_sha256=sha(OPT05/"OPT05_RUN_RECORD.json"),
                script_sha256=sha(Path(__file__)),restricted_asset_sha256={p.name:sha(p) for p in sorted(private.iterdir()) if p.is_file()},
                aggregate_sha256=digests,numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__)
    (out/"OPT06B_RUN_RECORD.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    print(f"OPT06B: {len(support)}/4 scopes completed, {len(failures)} branch limitations.",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    out=parser.parse_args().output_dir
    out.mkdir(parents=True,exist_ok=True)
    os.umask(0o077)
    private=out/"restricted"; private.mkdir(mode=0o700,exist_ok=True); private.chmod(0o700)
    with threadpool_limits(1):
        run(out,private)


if __name__=="__main__":
    main()
