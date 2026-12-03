"""OPT06A. Frozen FULL draws only. Select from 1–25 and test in 26–50, then reverse.
Use the original reference 85–95 percentile, inclusive, for boundary diagnostics.
S3 uses integer selection counts and a fixed 99% construction-risk floor.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import rankdata

CODE_HERE = Path(__file__).resolve().parent
import sys as _runtime_sys
_runtime_sys.path.insert(0, str(CODE_HERE.parent))
from private_workspace import workspace

HERE = workspace() / "PHASEIII" / CODE_HERE.name
OPT04=HERE.parent/"OPT04"
OPT03=HERE.parent/"OPT03"
N,K,B=5303,531,25
MODELS=("B0","B1")
TARGETS=("M","R")
STRATEGIES=("S0","S1","S2","S3")
DIRECTIONS=("forward_1_25_to_26_50","reverse_26_50_to_1_25")
CONTRASTS=(("S3","S1"),("S2","S1"),("S3","S2"),("S0","S1"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def choose(p,ids,votes=None):
    key=np.arange(len(p))
    return np.lexsort((key,ids,-p) if votes is None else (key,ids,-p,-votes))[:K]


def summary(x):
    x=np.asarray(x)
    q=np.percentile(x,[5,50,95])
    sd=x.std(ddof=1)
    return dict(n=len(x),mean=float(x.mean()),median=float(q[1]),p05=float(q[0]),p95=float(q[2]),
                sd=float(sd),mcse=float(sd/np.sqrt(len(x))),minimum=float(x.min()),maximum=float(x.max()))


def constrained(p,ids,votes,s1,s2):
    ceiling=float(p[s1].sum())
    floor=.99*ceiling
    p2=float(p[s2].sum())
    # Maximizing p among all unconstrained integer-vote optima is achieved
    # by the S2 tie-break. A feasible S2 is therefore lexicographically exact.
    if p2>=floor:
        return s2.copy(),dict(status="optimal_by_unconstrained_bound",votes=int(votes[s2].sum()),
                               vote_dual_bound=int(votes[s2].sum()),vote_relative_gap=0.,
                               secondary_status="exact_vote_tie_sort",secondary_risk_rel_gap=0.,
                               threshold=floor,achieved_risk=p2)
    order=np.argsort(ids,kind="stable")
    v=p[order]
    c=votes[order]
    n=len(order)
    constraint=LinearConstraint(np.vstack([np.ones(n),v]),[K,floor],[K,np.inf])
    opts=dict(mip_rel_gap=0.,mip_abs_gap=1e-9,mip_feasibility_tolerance=1e-9,
              random_seed=0,threads=1,time_limit=60.)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected:.*passed to HiGHS")
        first=milp(-c.astype(float),integrality=np.ones(n),bounds=Bounds(0,1),constraints=constraint,options=opts)
        if first.x is None:
            raise ValueError(f"No S3 integer incumbent returned, status {first.status}")
        chosen=order[np.rint(first.x).astype(bool)]
        require(len(chosen)==K and p[chosen].sum()>=floor-1e-9,"MILP primary infeasible")
        objective=int(votes[chosen].sum())
        bound=float(-first.mip_dual_bound)
        exact=first.status==0 or (np.isfinite(bound) and bound<objective+1-1e-8)
        secondary_status="not_run_unproven_vote_optimum"
        secondary_gap=None
        if exact:
            same=LinearConstraint(c,objective,objective)
            second=milp(-v,integrality=np.ones(n),bounds=Bounds(0,1),constraints=(constraint,same),options=opts)
            secondary_status="optimal" if second.status==0 else f"status_{second.status}"
            if second.x is not None:
                best=order[np.rint(second.x).astype(bool)]
                require(len(best)==K and votes[best].sum()==objective and p[best].sum()>=floor-1e-9,
                        "MILP secondary infeasible")
                if p[best].sum()>=p[chosen].sum()-1e-9:
                    chosen=best
                secondary_gap=float(second.mip_gap)
    return chosen,dict(status="vote_optimal" if exact else "unproven_vote_incumbent",
                       votes=objective,vote_dual_bound=bound,vote_relative_gap=float(first.mip_gap),
                       secondary_status=secondary_status,secondary_risk_rel_gap=secondary_gap,
                       threshold=floor,achieved_risk=float(p[chosen].sum()))


def load():
    d=OPT04/"restricted"
    report=json.loads((OPT04/"OPT04_RUN_RECORD.json").read_text())
    require(report["status"]=="FIT_AND_EVALUATION_COMPLETE","OPT04 evaluation record unavailable")
    file=d/"selection_and_average_probabilities.npz"
    require(sha(file)==report["analysis_archive_sha256"],"Saved OPT04 average/list archive hash mismatch")
    require(all(sha(d/n)==report["assets"][n] for n in ["cohort_key.parquet","reference_predictions.npz"]),
            "OPT04 protected keys/references differ")
    checks=json.loads((OPT04/"OPT04_REFERENCE_QC.json").read_text())
    require(sha(OPT04/"OPT04_REFERENCE_QC.json")==report["reference_qc_sha256"],"OPT04 reference QC differs")
    prod=HERE.parents[1]/"analysis/LABELBIAS_PROD01"
    require(all(sha(prod/n)==h for n,h in checks["phase1_sha256"].items()),"Original Phase I identity mismatch")
    key=pd.read_parquet(d/"cohort_key.parquet")
    original=pd.read_parquet(prod/"08_analytic_inputs/BASELINE_LABEL_PREDICTORS_CHARLS.parquet",
                             columns=["id","cluster","M1","R1","aim3_common"]).query("aim3_common")
    ids=key.id.astype(str).to_numpy()
    y=key[["M1","R1"]].to_numpy()
    require(len(set(ids))==len(key)==N and np.array_equal(key.row,np.arange(N))
            and np.array_equal(ids,original.id.astype(str)) and np.array_equal(key.community,original.cluster)
            and np.array_equal(y,original[["M1","R1"]]) and np.isin(y,[0,1]).all()
            and tuple(y.sum(axis=0))==(602,267),"Frozen area, IDs or outcome mismatch")
    historic_folds=pd.read_csv(prod/"03_aim3/PROD01_PAIRED_FOLD_ASSIGNMENTS.csv",dtype={"id":str,"cluster":str})
    for r in range(2):
        fold=historic_folds.loc[historic_folds.repeat.eq(r)].set_index("id").reindex(ids)
        require(np.array_equal(fold.fold+1,key[f"fold_repeat_{r+1}"]) and
                np.array_equal(fold.cluster,key.community),"Original folds or communities do not match")
    st=pd.read_csv(OPT04/"OPT04_LIST_STABILITY.csv")
    require(sha(OPT04/"OPT04_LIST_STABILITY.csv")==report["aggregate_sha256"]["OPT04_LIST_STABILITY.csv"],
            "OPT04 stability reference changed")
    locked=json.loads((OPT03/"OPT03_RUN_RECORD.json").read_text())
    old=OPT03/"restricted/average_predictions.parquet"
    require(sha(old)==locked["restricted_assets"][old.name],"OPT03 reference predictions changed")
    origp=pd.read_parquet(old).query("block=='FULL'")
    verified,failed={},{}
    with np.load(file) as z, np.load(d/"reference_predictions.npz") as refs:
        require(np.array_equal(z["target"],TARGETS) and np.array_equal(z["perturbation"],np.arange(1,51)),
                "Frozen draw axes mismatch")
        available=list(z["model"])
        require(len(set(available))==len(available),"Duplicate source model labels")
        for m in MODELS:
            try:
                i=available.index(m)
                p=z["mean_OOF_probability"][i]
                ls=z["selection"][i]
                ref=refs[m]
                refmask=z["reference_selection"][i]
                require(p.shape==ls.shape==(50,N,2) and ref.shape==refmask.shape==(N,2)
                        and ls.dtype==refmask.dtype==np.bool_
                        and z["complete"][i].all() and np.isfinite(p).all() and np.isfinite(ref).all()
                        and ((p>=0)&(p<=1)).all() and ((ref>=0)&(ref<=1)).all()
                        and (ls.sum(axis=1)==K).all() and (refmask.sum(axis=0)==K).all(),"Missing data or invalid capacity")
                from03=origp.loc[origp.model.eq(m)].sort_values("row")
                require(np.array_equal(from03.id.astype(str),ids) and np.array_equal(from03[["M1","R1"]],y)
                        and np.array_equal(from03[["p_M","p_R"]],ref),"OPT03 reference scores mismatch")
                hist={}
                for j,t in enumerate(TARGETS):
                    source=np.flatnonzero(refmask[:,j])
                    require(np.array_equal(np.sort(choose(ref[:,j],ids)),source)
                            and y[source,j].sum()==checks["model_reference_checks"][m]["captures"][t],
                            "Reference list mismatch")
                    for draw in range(50):
                        require(np.array_equal(np.sort(choose(p[draw,:,j],ids)),np.flatnonzero(ls[draw,:,j])),
                                f"Saved score/list mismatch in draw {draw+1}")
                    counts=(ls[::2,:,j]&ls[1::2,:,j]).sum(axis=1)
                    tab=st.query("model==@m and target==@t and metric=='independent_overlap'")
                    require(np.array_equal(tab.loc[tab.record_type.eq("refit_pair")].sort_values("index").intersection_n,counts)
                            and abs(tab.loc[tab.record_type.eq("summary"),"mean"].item()-100*counts.mean()/K)<1e-11,
                            "OPT04 primary stability mismatch")
                    hist[t]=float(100*counts.mean()/K)
                verified[m]=(p,ls,ref,refmask,hist)
            except (ValueError,KeyError) as e:
                failed[m]=str(e)
    return ids,y,verified,failed


def construct(ids,data):
    prepared,archive,solvers={},{},{}
    for model,(p,ls,_,refmask,_) in data.items():
        for t,target in enumerate(TARGETS):
            for j,direction in enumerate(DIRECTIONS):
                part,ev=(np.arange(25),np.arange(25,50)) if j==0 else (np.arange(25,50),np.arange(25))
                pp=p[part,:,t].mean(axis=0)
                count=ls[part,:,t].sum(axis=0)
                q=count/B
                require(count.sum()==K*B and q.min()>=0 and q.max()<=1
                        and abs(q.sum()-K)<1e-10,"Selection frequency accounting failed")
                a=choose(pp,ids)
                b=choose(pp,ids,count)
                try:
                    c,solver=constrained(pp,ids,count,a,b)
                except ValueError as error:
                    c=None
                    solver=dict(status="blocked",reason=str(error))
                solvers[f"{model}/{target}/{direction}"]=solver
                fixed={name:ix for name,ix in zip(STRATEGIES,[np.flatnonzero(refmask[:,t]),a,b,c]) if ix is not None}
                require(all(len(np.unique(ix))==K for ix in fixed.values()),"Consensus capacity mismatch")
                prepared[model,target,direction]=(ev,pp,count,fixed)
                archive[f"{model}_{target}_{j}_count"]=count
                archive[f"{model}_{target}_{j}_mean_risk"]=pp
                for name,ix in fixed.items():
                    archive[f"{model}_{target}_{j}_{name}_rows"]=ix
    return prepared,archive,solvers


def compare(y,data,prepared):
    comp,draws,events,boundary=[],[],[],[]
    for model,(p,ls,ref,refmask,hist) in data.items():
        for t,target in enumerate(TARGETS):
            meta=dict(model=model,target=target,evaluation_n=N,capacity=K,events_n=int(y[:,t].sum()))
            rank=100*rankdata(ref[:,t],method="average")/N
            near=(rank>=85)&(rank<=95)
            across={}
            for direction in DIRECTIONS:
                ev,pp,count,fixed=prepared[model,target,direction]
                actual_eval=p[ev,:,t].mean(axis=0)
                q=count/B
                a=fixed["S1"]
                across[direction]=fixed
                mm=dict(meta,direction=direction)
                overlaps={name:ls[ev,:,t][:,ix].sum(axis=1) for name,ix in fixed.items()}
                for name,ix in fixed.items():
                    risk=float(pp[ix].sum())
                    evrisk=float(actual_eval[ix].sum())
                    rec=dict(mm,record_type="strategy",strategy=name,construction_expected_events=risk,
                             construction_expected_loss_vs_S1_pct=100*(1-risk/pp[a].sum()),
                             heldout_expected_events=evrisk,
                             heldout_expected_loss_vs_S1_pct=100*(1-evrisk/actual_eval[a].sum()),
                             construction_overlap_pct=100*q[ix].sum()/K,
                             heldout_overlap_pct=100*overlaps[name].mean()/K,
                             heldout_overlap_mcse_pp=100*overlaps[name].std(ddof=1)/(K*np.sqrt(B)))
                    comp.append(rec)
                    for k,draw in enumerate(ev):
                        draws.append(dict(mm,record_type="draw",strategy=name,draw=draw+1,
                                          intersection_n=int(overlaps[name][k]),overlap_pct=100*overlaps[name][k]/K))
                    draws.append(dict(mm,record_type="summary",strategy=name,**summary(100*overlaps[name]/K)))

                yy=y[:,t]
                for name,ix in fixed.items():
                    n=int(yy[ix].sum())
                    rec=dict(mm,strategy=name,captured_events=n,recall_pct=100*n/yy.sum(),precision_pct=100*n/K)
                    for refname in ("S0","S1"):
                        rr=fixed[refname]
                        add=np.setdiff1d(ix,rr,assume_unique=True)
                        rem=np.setdiff1d(rr,ix,assume_unique=True)
                        ne,me=int(yy[add].sum()),int(yy[rem].sum())
                        require(ne-me==n-int(yy[rr].sum()),"Event replacement accounting")
                        rec.update({f"capture_n_diff_vs_{refname}":ne-me,f"recall_pp_diff_vs_{refname}":100*(ne-me)/yy.sum(),
                                    f"added_vs_{refname}_n":len(add),f"removed_vs_{refname}_n":len(rem),
                                    f"added_vs_{refname}_events_n":ne,f"removed_vs_{refname}_events_n":me,
                                    f"added_vs_{refname}_non_events_n":len(add)-ne,
                                    f"removed_vs_{refname}_non_events_n":len(rem)-me})
                    events.append(rec)
                for u,v in CONTRASTS:
                    if u not in fixed or v not in fixed:
                        continue
                    diff=overlaps[u]-overlaps[v]
                    for k,draw in enumerate(ev):
                        draws.append(dict(mm,record_type="paired_draw",strategy=u,reference=v,draw=draw+1,
                                          intersection_difference_n=int(diff[k]),overlap_difference_pp=100*diff[k]/K))
                    draws.append(dict(mm,record_type="paired_summary",strategy=u,reference=v,
                                      improved_draws=int((diff>0).sum()),worse_draws=int((diff<0).sum()),
                                      tied_draws=int((diff==0).sum()),**summary(100*diff/K)))
                strata={"reference_85_to_95":np.flatnonzero(near),"outside_reference_85_to_95":np.flatnonzero(~near)}
                for name in ("S2","S3"):
                    if name not in fixed:
                        continue
                    add=np.setdiff1d(fixed[name],a,assume_unique=True)
                    rem=np.setdiff1d(a,fixed[name],assume_unique=True)
                    strata[f"{name}_added_vs_S1"]=add
                    strata[f"{name}_removed_vs_S1"]=rem
                    boundary.append(dict(mm,record_type="replacement_difference",group=name,reference="S1",
                                         participants_changed_n=len(add),capture_difference=int(yy[add].sum()-yy[rem].sum()),
                                         construction_expected_event_difference=float(pp[add].sum()-pp[rem].sum()),
                                         heldout_expected_event_difference=float(actual_eval[add].sum()-actual_eval[rem].sum())))
                for label,ix in strata.items():
                    fields=dict(mm,group=label,participants_n=len(ix),boundary_n=int(near[ix].sum()),
                                construction_risk_sum=float(pp[ix].sum()),heldout_risk_sum=float(actual_eval[ix].sum()),
                                observed_events=int(yy[ix].sum()))
                    if len(ix):
                        fields.update(mean_construction_risk=pp[ix].mean(),mean_heldout_risk=actual_eval[ix].mean(),
                                      frequency_mean=q[ix].mean(),frequency_p05=np.percentile(q[ix],5),
                                      frequency_median=np.median(q[ix]),frequency_p95=np.percentile(q[ix],95))
                    boundary.append(dict(fields,record_type="distribution"))
                    for k in range(B+1):
                        boundary.append(dict(mm,record_type="frequency_count",group=label,construction_selected_times=k,
                                             participants_n=int((count[ix]==k).sum())))
            for name in ("S1","S2","S3"):
                if not all(name in across[dr] for dr in DIRECTIONS):
                    continue
                shared=len(np.intersect1d(*(across[dr][name] for dr in DIRECTIONS)))
                comp.append(dict(meta,record_type="two_construction_agreement",strategy=name,
                                 two_construction_intersection_n=shared,two_construction_overlap_pct=100*shared/K))
    return comp,draws,events,boundary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    out=parser.parse_args().output_dir
    out.mkdir(parents=True,exist_ok=True)
    private=out/"restricted";private.mkdir(mode=0o700,exist_ok=True);private.chmod(0o700)
    ids,y,data,failures=load()
    prepared,assets,solvers=construct(ids,data)
    archive=private/"consensus_lists_and_construction_inputs.npz"
    np.savez_compressed(archive,id=ids.astype(str),**assets)
    archive.chmod(0o600)
    p,d,e,b=compare(y,data,prepared)
    for name,rows in dict(STRATEGY_COMPARISON=p,HELDOUT_DRAW_AGREEMENT=d,EVENT_CAPTURE=e,BOUNDARY_ANALYSIS=b).items():
        if rows:
            pd.DataFrame(rows).to_csv(out/f"OPT06A_{name}.csv",index=False,float_format="%.16g")
    record=dict(status="COMPLETE" if data else "BLOCKED",n=N,capacity=K,source_draws=50,construction_draws=25,
                risk_floor_fraction=.99,boundary_reference_percentile_inclusive=[85,95],
                validated_OPT04_independent_overlap_pct={m:z[-1] for m,z in data.items()},blocked_models=failures,
                solver=solvers,restricted_archive_sha256=sha(archive),
                opt04_run_sha256=sha(OPT04/"OPT04_RUN_RECORD.json"),opt03_run_sha256=sha(OPT03/"OPT03_RUN_RECORD.json"),
                script_sha256=sha(Path(__file__)),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__)
    (out/"OPT06A_RUN_RECORD.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    print(f"OPT06A: {len(data)} models, {len(solvers)} constrained candidates.",flush=True)


if __name__=="__main__":
    main()
