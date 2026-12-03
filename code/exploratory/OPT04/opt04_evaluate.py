"""Evaluate matched conditional FULL refits and export aggregate-only tables."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from opt04_fit import HERE, K, MODELS, N, REPS, STATES, TARGETS, fit, require, sha, write_json

PAIRS = (("B1","B0"),("M1","B1"),("M2","B1"),("M3","B1"))
GUARD_PAIRS = PAIRS+(("M1","B0"),("M2","B0"),("M3","B0"))
PERF_METRICS = ("log_loss","brier","AUROC","average_precision","recall_pct","precision_pct","captured_events")
PAIR_IDS = np.arange(1,REPS//2+1)
REPLICATE_IDS = np.arange(1,REPS+1)


def summary(x, monte_carlo=True):
    x = np.asarray(x,dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if not n:
        return dict(n=0)
    sd = x.std(ddof=1) if n>1 else np.nan
    low,mid,high = np.percentile(x,[5,50,95])
    return dict(n=n,mean=x.mean(),median=mid,sd=sd,p05=low,p95=high,
                minimum=x.min(),maximum=x.max(),mcse_mean=sd/np.sqrt(n) if monte_carlo else np.nan)


def format_rows(result, key, data, ids, kind, counts=None, reference_counts=None):
    for j,(index,value) in enumerate(zip(ids,data,strict=True)):
        detail = dict(key,record_type=kind,index=int(index),value=value)
        if kind=="refit_pair":
            detail.update(perturbation_a=2*index-1,perturbation_b=2*index)
        if counts is not None:
            detail["intersection_n"] = counts[j]
        if reference_counts is not None:
            detail["reference_intersection_n"] = reference_counts[j]
        result.append(detail)
    result.append(dict(key,record_type="summary",**summary(data)))


def load(out):
    d = out/"restricted"
    run = json.loads((out/"OPT04_RUN_RECORD.json").read_text())
    require(run["status"] in {"FIT_COMPLETE","FIT_AND_EVALUATION_COMPLETE"},"Refitting record incomplete")
    for name,digest in run["assets"].items():
        require(sha(d/name)==digest,f"Restricted asset hash mismatch: {name}")
    require(len(run["batches"])==REPS,"Missing completed perturbation files")
    cohort = pd.read_parquet(d/"cohort_key.parquet")
    ids = cohort.id.astype(str).to_numpy()
    require(len(set(ids))==N and np.array_equal(cohort.row,np.arange(N)),"Restricted row key mismatch")
    y = cohort[["M1","R1"]].to_numpy()
    require(np.isin(y,[0,1]).all() and np.array_equal(y.sum(axis=0),[602,267])
            and np.array_equal(np.bincount(y @ [2,1]),[4512,189,524,78]),"Outcome denominator mismatch")
    with np.load(d/"reference_predictions.npz") as f:
        ref = np.stack([f[m] for m in MODELS])
    p = np.empty((len(MODELS),REPS,N,2))
    q = np.empty((REPS,N,4))
    complete = np.zeros((len(MODELS),REPS),dtype=bool)
    details = {}
    fit_rows = []
    for b in REPLICATE_IDS:
        f = d/"batches"/f"perturbation_{b:02d}.npz"
        require(sha(f)==run["batches"][f.name],"Restricted batch digest mismatch")
        with np.load(f) as z:
            require(int(z["perturbation"])==b,"Perturbation index mismatch")
            raw = z["probability"]
            require(raw.shape==(len(MODELS),2,N,2),"Restricted probability shape mismatch")
            good = np.isfinite(raw).all(axis=(1,2,3))
            require(np.array_equal(good,z["complete"]),"Complete-replicate flags mismatch")
            p[:,b-1] = raw.mean(axis=1)
            complete[:,b-1] = good
            q[b-1] = z["joint_probability"].mean(axis=0)
            if good[MODELS.index("M2")]:
                require(np.isfinite(q[b-1]).all() and np.max(np.abs(q[b-1].sum(axis=1)-1))<=1e-12
                        and np.max(np.abs(fit.margins(q[b-1])-p[MODELS.index("M2"),b-1]))<=1e-14,
                        "M2 joint/marginal mismatch")
            if good[MODELS.index("M3")]:
                positions = z["bag_draw_positions"]
                require(positions.shape[:2]==(10,50),"M3 internal training draw count mismatch")
                for fold in positions:
                    g = np.sum(fold[0]!=65535)
                    require(np.all(fold[:,:g]<g) and np.all(fold[:,g:]==65535),"Invalid bag occurrence index")
            fail = json.loads(z["failures_json"].item())
            if fail:
                details[int(b)] = fail
            fit_rows.extend(json.loads(z["fit_records_json"].item()))
    require(dict(zip(MODELS,complete.sum(axis=1)))==run["complete_by_model"],"Model completion totals mismatch")
    return ids,y,ref,p,q,complete,details,fit_rows,run


def person_dispersion(values, reference):
    p05,p95 = np.percentile(values,[5,95],axis=0)
    return dict(person_mean=values.mean(axis=0), person_sd=values.std(axis=0,ddof=1),
                person_p05=p05,person_p95=p95,person_p05_p95_width=p95-p05,
                person_mean_abs_change_from_reference=np.abs(values-reference).mean(axis=0))


def mask_list(v, ids):
    z = np.zeros(N,dtype=bool)
    z[fit.top(v,np.arange(N),ids,K)] = True
    require(z.sum()==K,"Capacity mismatch")
    return z


def characterize(ids, y, ref, p, complete, lists):
    stab, risk, rank, boundary = [],[],[],[]
    refs = np.zeros((len(MODELS),N,2),dtype=bool)
    overlaps = np.full((len(MODELS),2,REPS//2),np.nan)
    retention = np.full((len(MODELS),2,REPS),np.nan)
    for m, model in enumerate(MODELS):
        use = complete[m]
        valid_pairs = use[::2] & use[1::2]
        if not use.any():
            continue
        require(np.isfinite(ref[m]).all(),f"Missing reference for completed {model}")
        for t, target in enumerate(TARGETS):
            refm = refs[m,:,t] = mask_list(ref[m,:,t],ids)
            obs = y[:,t]
            prob = p[m,use,:,t]
            rankings = 100*rankdata(prob,axis=1,method="average")/N
            r0 = 100*rankdata(ref[m,:,t],method="average")/N
            for b in np.flatnonzero(use):
                lists[m,b,:,t] = mask_list(p[m,b,:,t],ids)
            ls = lists[m,:,:,t]
            base = dict(model=model,target=target,evaluation_n=N,capacity=K,
                        events=int(obs.sum()),complete_perturbations=int(use.sum()))
            index = np.flatnonzero(use)
            pair_count = np.full(REPS//2,np.nan)
            pair_count[valid_pairs] = (ls[0::2]&ls[1::2])[valid_pairs].sum(axis=1)
            retained = np.full(REPS,np.nan)
            retained[use] = (ls[use]&refm).sum(axis=1)
            overlaps[m,t] = pair_count
            retention[m,t] = retained
            format_rows(stab,dict(base,metric="independent_overlap",unit="percent"),
                        100*pair_count/K,PAIR_IDS,"refit_pair",counts=pair_count)
            format_rows(stab,dict(base,metric="own_reference_retention",unit="percent"),
                        100*retained/K,REPLICATE_IDS,"perturbation",counts=retained)

            freq = ls[use].mean(axis=0)
            require(abs(freq.sum()-K)<=1e-10,"Selection frequency sum is not capacity")
            counts = ls[use].sum(axis=0)
            stab.append(dict(base,metric="selection_frequency_across_people",record_type="summary",
                             unit="percent",**summary(100*freq,False)))
            fsets = {"never":freq==0,"at_least_50pct":freq>=.5,"at_least_90pct":freq>=.9}
            if use.sum()==REPS:
                for lo,hi in [(0,0),(1,4),(5,12),(13,24),(25,37),(38,44),(45,49),(50,50)]:
                    fsets[f"selected_{lo}_to_{hi}_times"] = (counts>=lo)&(counts<=hi)
            else:
                for lo,hi in [(0,.1),(.1,.25),(.25,.5),(.5,.75),(.75,.9),(.9,1.)]:
                    fsets[f"frequency_{lo}_to_{hi}"] = (freq>=lo)&((freq<hi) if hi<1 else (freq<=hi))
            for stratum, included in fsets.items():
                stab.append(dict(base,record_type="frequency_count",metric=stratum,unit="participants",
                                 n=int(included.sum()),reference_list_n=int((included&refm).sum()),
                                 outside_reference_list_n=int((included&~refm).sum())))

            pv = person_dispersion(100*prob,100*ref[m,:,t])
            rv = person_dispersion(rankings,r0)
            for name, value in pv.items():
                risk.append(dict(base,metric=name,unit="risk_percentage_points",**summary(value,False)))
            risk.append(dict(base,metric="person_sd_divided_by_event_prevalence",
                             unit="fraction_of_observed_event_prevalence",
                             **summary(pv["person_sd"]/(100*obs.mean()),False)))
            for name,value in rv.items():
                rank.append(dict(base,metric=name,unit="percentile_points",**summary(value,False)))

            near = (r0>=85.)&(r0<=95.)
            for label, g in {"rank_85_to_95":near,"outside_rank_85_to_95":~near,
                             "in_reference_list":refm,"outside_reference_list":~refm}.items():
                for name, vals, unit in [("rank_sd",rv["person_sd"],"percentile_points"),
                        ("rank_p05_p95_width",rv["person_p05_p95_width"],"percentile_points"),
                        ("mean_absolute_rank_shift",rv["person_mean_abs_change_from_reference"],"percentile_points"),
                        ("selection_frequency",100*freq,"percent"),
                        ("risk_sd",pv["person_sd"],"risk_percentage_points")]:
                    boundary.append(dict(base,group=label,metric=name,unit=unit,**summary(vals[g],False)))
            sorted_score = np.sort(ref[m,:,t])[::-1]
            cut = sorted_score[K-1]
            for name,value in [("reference_531st_risk",100*cut),("reference_532nd_risk",100*sorted_score[K]),
                               ("reference_531st_minus_532nd_gap",100*(cut-sorted_score[K])),
                               ("reference_boundary_risk_span",100*np.ptp(ref[m,near,t]))]:
                boundary.append(dict(base,group="threshold",metric=name,value=value,unit="risk_percentage_points"))
            for window in [.1,.5,1.]:
                close = np.abs(100*(ref[m,:,t]-cut))<=window
                boundary.append(dict(base,group="threshold",metric="participants_within_reference_risk_window",
                                     window_risk_pp=window,value=int(close.sum()),unit="participants",
                                     reference_list_n=int((close&refm).sum()),
                                     outside_reference_list_n=int((close&~refm).sum())))

    diff = []
    for model, comp in PAIRS:
        m,c = MODELS.index(model),MODELS.index(comp)
        for t,target in enumerate(TARGETS):
            for name,a,b,ix,kind in [
                ("independent_overlap_difference",overlaps[m,t],overlaps[c,t],PAIR_IDS,"refit_pair"),
                ("own_reference_retention_difference",retention[m,t],retention[c,t],REPLICATE_IDS,"perturbation"),
            ]:
                key = dict(model=model,reference_model=comp,target=target,metric=name,unit="percentage_points",
                           capacity=K,evaluation_n=N)
                format_rows(diff,key,100*(a-b)/K,ix,kind,counts=a,reference_counts=b)
    return refs,stab,diff,risk,rank,boundary


def performance(y,p,complete,ls):
    perf = np.full((len(MODELS),REPS,2,len(PERF_METRICS)),np.nan)
    for m in range(len(MODELS)):
        for b in np.flatnonzero(complete[m]):
            for t in range(2):
                v = p[m,b,:,t]
                real = y[:,t]
                prob_true = np.where(real==1,v,1-v)
                events = int(real[ls[m,b,:,t]].sum())
                perf[m,b,t] = [-np.log(np.clip(prob_true,1e-15,1.)).mean(),np.mean((v-real)**2),
                               roc_auc_score(real,v),average_precision_score(real,v),
                               100*events/real.sum(),100*events/K,events]
    rows = []
    for m,model in enumerate(MODELS):
        for t,target in enumerate(TARGETS):
            for j,metric in enumerate(PERF_METRICS):
                key = dict(model=model,reference_model="",target=target,metric=metric,
                           evaluation_n=N,capacity=K,events=int(y[:,t].sum()))
                format_rows(rows,key,perf[m,:,t,j],REPLICATE_IDS,"perturbation")
    for model,comp in GUARD_PAIRS:
        m,c = MODELS.index(model),MODELS.index(comp)
        for t,target in enumerate(TARGETS):
            for j,metric in enumerate(PERF_METRICS):
                key = dict(model=model,reference_model=comp,target=target,metric=metric,
                           evaluation_n=N,capacity=K,events=int(y[:,t].sum()))
                a, b = perf[m,:,t,j],perf[c,:,t,j]
                format_rows(rows,key,a-b,REPLICATE_IDS,"perturbation")
                if metric=="log_loss":
                    relative = 100*(a-b)/b
                    format_rows(rows,dict(key,metric="log_loss_relative_change_pct"),
                                relative,REPLICATE_IDS,"perturbation")
                    matched = np.isfinite(relative)
                    if matched.any():
                        rows[-1]["relative_change_of_matched_means_pct"] = 100*(a[matched].mean()/b[matched].mean()-1)
    return rows


def independent_joint(p):
    m,r = p.T
    return np.column_stack([(1-m)*(1-r),(1-m)*r,m*(1-r),m*r])


def joint_performance(y,p,q,complete):
    state = y @ [2,1]
    truth = np.eye(4)[state]
    m1 = MODELS.index("M2")
    b1 = MODELS.index("B1")
    pj = np.full((2,REPS,N,4),np.nan)
    pj[0,complete[m1]] = q[complete[m1]]
    for b in np.flatnonzero(complete[b1]):
        pj[1,b] = independent_joint(p[b1,b])
    labels = ("M2","B1_independence")
    common_key = dict(evaluation_n=N,n_joint_positive=int(truth[:,3].sum()))
    metrics = {}
    rows = []
    for j,name in enumerate(labels):
        probs = pj[j]
        active = np.isfinite(probs).all(axis=(1,2))
        v = probs[active]
        require(not active.any() or np.max(np.abs(v.sum(axis=-1)-1))<=1e-12,"Joint simplex mismatch")
        scores = dict(joint_log_loss=np.full(REPS,np.nan), multiclass_brier=np.full(REPS,np.nan))
        scores["joint_log_loss"][active] = -np.log(np.clip(v[:,np.arange(N),state],1e-15,1.)).mean(axis=1)
        scores["multiclass_brier"][active] = ((v-truth)**2).sum(axis=2).mean(axis=1)
        for t,s in enumerate(STATES):
            scores[f"state_{s}_mean_predicted_pct"] = 100*probs[:,:,t].mean(axis=1)
        metrics[name] = scores
        for metric, z in scores.items():
            info = dict(common_key,model=name,reference_model="",metric=metric)
            if metric.startswith("state_"):
                t = STATES.index(metric.split("_")[1])
                info["observed_state_pct"] = 100*truth[:,t].mean()
            format_rows(rows,info,z,REPLICATE_IDS,"perturbation")
        if len(v)>1:
            for t,s in enumerate(STATES):
                samples = 100*v[:,:,t]
                sd = samples.std(axis=0,ddof=1)
                low,high = np.percentile(samples,[5,95],axis=0)
                for metric,w in [("person_sd_risk_pp",sd),("person_p05_p95_width_risk_pp",high-low)]:
                    rows.append(dict(common_key,model=name,endpoint=s,record_type="participant_distribution",
                                     metric=metric,perturbations=len(v),observed_state_pct=100*truth[:,t].mean(),
                                     **summary(w,False)))
    for metric,z in metrics["M2"].items():
        format_rows(rows,dict(common_key,model="M2",reference_model="B1_independence",metric=metric),
                    z-metrics["B1_independence"][metric],REPLICATE_IDS,"perturbation")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    args = parser.parse_args()
    out = args.output_dir
    ids,y,ref,p,q,complete,fail,fit_rows,run = load(out)
    ls = np.zeros(p.shape,dtype=bool)
    refs,stab,diff,risk,rank,boundary = characterize(ids,y,ref,p,complete,ls)
    perf = performance(y,p,complete,ls)
    joint = joint_performance(y,p,q,complete)
    exports = dict(LIST_STABILITY=stab,PAIRED_STABILITY_DIFFERENCES=diff,PREDICTION_INSTABILITY=risk,
                   RANK_INSTABILITY=rank,SELECTION_BOUNDARY=boundary,PERTURBATION_PERFORMANCE=perf,
                   JOINT_OUTCOME_PERFORMANCE=joint)
    for kind,rows in exports.items():
        pd.DataFrame(rows).to_csv(out/f"OPT04_{kind}.csv",index=False,float_format="%.15g")
    private = out/"restricted"
    archive = private/"selection_and_average_probabilities.npz"
    np.savez_compressed(archive,selection=ls,
                        reference_selection=refs,mean_OOF_probability=p,mean_OOF_M2_joint_probability=q,
                        complete=complete,perturbation=REPLICATE_IDS,model=np.array(MODELS),
                        target=np.array(TARGETS))
    archive.chmod(0o600)
    frame = pd.DataFrame(fit_rows)
    require(len(frame)==run["total_fit_records"],"Fit logs do not match refit record")
    log_counts = {f"{m}:{s}":int(v) for (m,s),v in frame.groupby(["model","stage"]).size().items()}
    if complete[MODELS.index("M3")].all():
        require(log_counts.get("M3:inner_bag")==50*10*50*2,"Incomplete M3 fitted binary member logs")
        require(frame.loc[frame.model.eq("M3")].groupby(
            ["perturbation","repeat","fold","learner"]).size().eq(2).all(),"Unpaired M3 member log")
    run.update(status="FIT_AND_EVALUATION_COMPLETE",analysis_script_sha256=sha(Path(__file__)),
               analysis_archive_sha256=sha(archive),
               aggregate_sha256={f"OPT04_{k}.csv":sha(out/f"OPT04_{k}.csv") for k in exports},
               fit_records_by_model_stage=log_counts,converged_records=int(frame.converged.sum()),
               explicit_reuse_records=int(frame.get("reuses_B1",pd.Series(dtype=bool)).eq(True).sum()),
               failed_perturbation_details=fail)
    write_json(out/"OPT04_RUN_RECORD.json",run)
    print("OPT04 aggregate tables complete.",flush=True)


if __name__=="__main__":
    main()
