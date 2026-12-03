"""Check historical B0 and evaluate the frozen five CHARLS BASE strategies."""
import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score,roc_auc_score
from threadpoolctl import threadpool_limits

from opt05_models import (BASE, BOOT, HERE, MODELS, OPT02, ROOT, SEED, STATES, TARGETS,
                          charls, core, predict, protected, ranked, require, sha, write_json)
import opt02 as authority

COHORTS = {"ELSA":(2075,383,142,208),"HRS":(1623,196,186,163)}
CONTRASTS = (("B1","B0"),("M1","B1"),("M2","B1"),("M3","B1"),
             ("M1","B0"),("M2","B0"),("M3","B0"))
JOINT_MODELS = ("M2","B1_independence","B0_independence")
JOINT_REFERENCES = JOINT_MODELS[1:]


def external_input(ds,sources):
    original = authority.load_provenance()
    cohort,perf,corrected = authority.get_cohort(ds,original,sources)
    path = (corrected["CORR01_HRS_BASELINE_LABEL_PREDICTORS.parquet"][0] if ds=="HRS" else
            authority.PROD/"08_analytic_inputs/BASELINE_LABEL_PREDICTORS_ELSA.parquet")
    cov = pd.read_parquet(path,columns=["id","aim3_common","age","sbp","dbp","female"])
    cov = cov.query("aim3_common").reset_index(drop=True)
    ids = authority.clean_ids(cohort)
    require(np.array_equal(ids,authority.clean_ids(cov)),"Authorized baseline features fail ID alignment")
    y = cohort[["M1","R1"]].to_numpy()
    N,m,r,k = COHORTS[ds]
    require(len(cov)==N and np.isin(y,[0,1]).all() and tuple(y.sum(axis=0))==(m,r)
            and (N+9)//10==k,"External cohort or event counts mismatch")
    for field in ["age","sbp","dbp"]:
        ver = cov[field].dropna().to_numpy(dtype=float)
        require(len(ver)>0 and np.isfinite(ver).all(),f"Invalid observed baseline field {field}")
    require(cov.female.dropna().isin([0,1]).all(),"Native sex coding incompatible with original BASE")
    x = cov[["age","sbp","dbp"]].assign(sex=np.select([cov.female.eq(0),cov.female.eq(1)],
                                                   ["MALE","FEMALE"],default="UNOBSERVED"))
    prediction_path = authority.prediction_source(ds,"common_pair",original,corrected,sources)
    f = pd.read_parquet(prediction_path,columns=["id","M1","R1","BASE_M","BASE_R"])
    require(np.array_equal(ids,authority.clean_ids(f)) and np.array_equal(y,f[["M1","R1"]]),
            "Historical prediction ID or paired outcome mismatch")
    frozen = f[["BASE_M","BASE_R"]].to_numpy()
    require(np.isfinite(frozen).all() and ((0<=frozen)&(frozen<=1)).all(),"Historical BASE probabilities invalid")
    try:
        design = authority.design_groups(ds,cohort)
        unavailable = ""
    except (ValueError,KeyError) as e:
        design,unavailable = None,str(e)
    roles = {"ELSA":["cluster","household"],"HRS":["cluster","stratum","psu"]}[ds]
    dframe = cohort[["id",*[c for c in roles if c in cohort]]].copy()
    return x,ids,y.astype(int),frozen,perf,design,unavailable,dframe


def reconcile(ds,data,pack,opt02):
    x,ids,y,frozen,perf,groups,unavailable,_ = data
    pred = core.pair_prob(pack,x)
    error = float(np.max(np.abs(pred-frozen)))
    require(error<=1e-10,"Rebuilt individual B0 probabilities differ from historical probabilities")
    ref = perf.query("dataset==@ds and domain=='EXTERNAL_FULL_COMMON_PAIR' and block=='BASE'")
    out = []
    for t,target in enumerate(TARGETS):
        m = core.marginal_metrics(y[:,t],pred[:,t])
        scores = ref.loc[ref.target.eq(target)]
        require(len(scores)==6 and scores.N.eq(len(ids)).all() and scores.events.eq(y[:,t].sum()).all(),
                "Historical full BASE performance denominators do not match")
        max_perf_error = max(abs(m["AP" if row.metric=="AUPRC" else row.metric]-row.value)
                             for row in scores.itertuples())
        require(max_perf_error<=1e-10,"Historical full-precision B0 performance mismatch")
        k = COHORTS[ds][-1]
        current = ranked(pred[:,t],ids,k)
        historical = ranked(frozen[:,t],ids,k)
        require(np.array_equal(current,historical),"Historical B0 ordered top-list does not match")
        counts = y[current].sum(axis=0)
        compare = opt02.query("cohort==@ds and predictor_set=='BASE' and evaluation_subset=='common_pair' and strategy==@target_map",
                              local_dict={"ds":ds,"target_map":"A" if t==0 else "B"})
        require(len(compare)==1 and compare.selected_n.item()==k
                and np.array_equal(compare[["M_captured_n","R_captured_n"]].iloc[0],counts),"OPT02 A/B list capture mismatch")
        out.append(dict(target=target,AUROC=float(m["AUROC"]),capacity=k,
                        all_six_metric_max_abs_error=float(max_perf_error),M_in_list=int(counts[0]),R_in_list=int(counts[1]),
                        exact_ordered_historical_list=True))
    return dict(status="ready",probability_max_abs_error=error,top_list_qc=out,
                predictor_missing={c:int(x[c].isna().sum()) for c in ("age","sbp","dbp")},
                sex_unobserved=int(x.sex.eq("UNOBSERVED").sum()),
                n=len(ids),events=y.sum(axis=0).tolist(),joint_00_01_10_11=np.bincount(y@[2,1],minlength=4).tolist(),
                design_clusters=sum(map(len,groups)) if groups else None,
                design_strata=len(groups) if groups else None,design_unavailable_reason=unavailable)


def feasibility(gate):
    out = """# OPT05 数据可行性与历史 B0 核查

三个队列使用原配对纳排和基线时间。年龄、性别来自原基线波次；收缩压和舒张压来自基线原血压标签构建的测量均值。CHARLS 年龄按 2013 年与原出生年之差，ELSA 年龄及性别来自 Wave 4 原映射，HRS 使用 2014 年 OA019 年龄与 OX060_R 性别。原输入列与标签均受哈希约束。外部输入映射到原 BASE 四变量并保留缺失。历史 B0 的逐人预测核查也检验了编码、尺度及预处理的兼容性。观察期采用名义波次，基线采访与生理测量日期并未假定完全相同。

| 队列 | N | M 事件 | R 事件 | 00 | 10 | 01 | 11 | 原抽样单位 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
"""
    c = gate["CHARLS"]
    a,b,d,e = c["joint_00_01_10_11"]
    out += f"| CHARLS | {c['n']} | {c['events'][0]} | {c['events'][1]} | {a} | {d} | {b} | {e} | {c['clusters']} 个社区 |\n"
    for name,q in gate["external"].items():
        if q["status"]!="ready":
            out += f"| {name} | 暂停 | — | — | — | — | — | — | {q['reason']} |\n"
            continue
        a,b,d,e = q["joint_00_01_10_11"]
        design = (f"{q['design_clusters']} 个基线家庭" if name=="ELSA" else
                  f"{q['design_strata']} 层中的 {q['design_clusters']} 个 PSU")
        if q["design_unavailable_reason"]:
            design = "设计不可评价，保留点估计"
        out += f"| {name} | {q['n']} | {q['events'][0]} | {q['events'][1]} | {a} | {d} | {b} | {e} | {design} |\n"
    out += """
HRS 使用当前 CORR01 v1.1 权威登记的修正配对队列、预测及性能记录。已逐人核对一人一行、原始 ID 行序、结局一致性、两个目标的二元完整性和原冻结分母。CHARLS 社区及原两次五折已经核对，ELSA 设计沿用基线家庭，HRS 沿用原 STRATUM/SECU 层内 PSU 设计。

| 队列 | 逐人概率最大绝对差 | M AUROC | R AUROC | M 目标名单 M/R 捕获 | R 目标名单 M/R 捕获 |
|---|---:|---:|---:|---:|---:|
"""
    for ds,q in gate["external"].items():
        if q["status"]!="ready":
            continue
        m,r = q["top_list_qc"]
        out += f"| {ds} | {q['probability_max_abs_error']:.3g} | {m['AUROC']:.15f} | {r['AUROC']:.15f} | {m['M_in_list']}/{m['R_in_list']} | {r['M_in_list']}/{r['R_in_list']} |\n"
    out += "\nB0 从完整冻结 CHARLS 按原 C=1 流程拟合。若上表有结果，则该人群与历史逐人预测、完整精度性能及原排序名单一致。原 OPT02 的 A/B 名单捕获人数逐项一致。\n\n"
    for ds,q in gate["external"].items():
        if q["status"]=="ready":
            miss=q["predictor_missing"]
            out += f"- {ds} BASE 缺失人数。年龄 {miss['age']}、SBP {miss['sbp']}、DBP {miss['dbp']}，性别未观测 {q['sex_unobserved']}。\n"
    out += "\n各源文件 SHA-256 及逐目标核查记录见 [历史 B0 核查记录](OPT05_BASELINE_QC.json)。\n"
    return out


def baseline(out,d):
    require(not (out/"OPT05_BASELINE_QC.json").exists(),"Existing OPT05 baseline QC")
    identity = json.loads((d/"B0_development_identity.json").read_text())
    require(identity["model_sha256"]==sha(d/"CHARLS_B0.joblib"),"Baseline development checkpoint mismatch")
    pack = joblib.load(d/"CHARLS_B0.joblib")
    x,_,_,groups,y,s,folds,sources = charls()
    require(sources==identity["sources"],"Baseline development inputs changed")
    from opt05_models import validate_development_folds
    validate_development_folds(groups,s,folds)
    reference_path = OPT02/"OPT02_STRATEGY_COMPARISON.csv"
    ref = pd.read_csv(reference_path)
    externa = {}
    used = {}
    for ds in COHORTS:
        try:
            externa[ds] = reconcile(ds,external_input(ds,used),pack,ref)
        except (ValueError, KeyError, OSError) as e:
            externa[ds] = dict(status="blocked",reason=str(e))
    gate = dict(CHARLS=dict(n=len(x),events=y.sum(axis=0).tolist(),clusters=len(set(groups)),
                           joint_00_01_10_11=np.bincount(s).tolist()),external=externa,
                b0_model_sha256=identity["model_sha256"],CHARLS_source_sha256=sources,
                external_source_sha256=used,OPT02_aggregate_reference_sha256=sha(reference_path))
    write_json(out/"OPT05_BASELINE_QC.json",gate)
    (out/"OPT05_DATA_FEASIBILITY.md").write_text(feasibility(gate),encoding="utf-8")
    print({ds:z["status"] for ds,z in externa.items()},flush=True)
    require(any(z["status"]=="ready" for z in externa.values()),"Both external historical B0 checks blocked")


def independent(p):
    m,r = p.T
    return np.column_stack([(1-m)*(1-r),(1-m)*r,m*(1-r),m*r])


def joint_losses(truth,q):
    return np.array([-np.log(np.maximum(q[np.arange(len(truth)),truth],1e-15)).mean(),
                     np.square(q-np.eye(4)[truth]).sum(axis=1).mean()])


def binary_small(y,p):
    n=int(y.sum())
    if n>=20 and len(y)-n>=20:
        return dict(core.marginal_metrics(y,p),calibration_status="evaluated_descriptively")
    q=np.clip(p,1e-9,1-1e-9)
    return dict(AUROC=roc_auc_score(y,q) if 0<n<len(y) else np.nan,
                AP=average_precision_score(y,q) if 0<n<len(y) else np.nan,
                Brier=float(np.mean((q-y)**2)),log_loss=float(-np.log(np.where(y,q,1-q)).mean()),
                calibration_intercept=np.nan,calibration_slope=np.nan,mean_predicted_risk=q.mean(),
                observed_event_proportion=y.mean(),calibration_status="not_estimated_small_class")


def point(ds,ids,y,p,q):
    n=len(y)
    k=(n+9)//10
    st=y@[2,1]
    meta=dict(cohort=ds,predictor_set="BASE",evaluation_n=n,capacity=k,M_events=int(y[:,0].sum()),R_events=int(y[:,1].sum()))
    perf,capture,joint,cal = [],[],[],[]
    selected = [[ranked(p[m,:,t],ids,k) for t in range(2)] for m in range(len(MODELS))]
    capture_counts=np.empty((len(MODELS),2),int)
    point_perf=np.empty((len(MODELS),2,4))
    metric_values={}
    for m,model in enumerate(MODELS):
        for t,target in enumerate(TARGETS):
            obs=y[:,t]
            scores=core.marginal_metrics(obs,p[m,:,t])
            metric_values[model,target]=scores
            perf.append(dict(meta,model=model,target=target,target_events=int(obs.sum()),**scores))
            ix=selected[m][t]
            c=int(obs[ix].sum())
            capture_counts[m,t]=c
            recall=100*c/obs.sum()
            point_perf[m,t]=[scores["log_loss"],scores["Brier"],scores["AUROC"],recall]
            row=dict(meta,model=model,target=target,target_events=int(obs.sum()),selected_n=k,
                     captured_events=c,recall_pct=recall,precision_pct=100*c/k,events_per_100_selected=100*c/k,
                     **{f"selected_joint_{s}_n":int(v) for s,v in zip(STATES,np.bincount(st[ix],minlength=4))})
            for j,ref in enumerate(("B0","B1")):
                orig=selected[j][t]
                add=np.setdiff1d(ix,orig,assume_unique=True)
                rem=np.setdiff1d(orig,ix,assume_unique=True)
                overlap=k-len(add)
                require(len(add)==len(rem) and c-obs[orig].sum()==obs[add].sum()-obs[rem].sum(),
                        "List replacement accounting failed")
                row.update({f"overlap_{ref}_n":overlap,f"overlap_{ref}_pct":100*overlap/k,
                            f"jaccard_{ref}":overlap/(2*k-overlap),f"added_{ref}_n":len(add),f"removed_{ref}_n":len(rem),
                            f"added_{ref}_target_events":int(obs[add].sum()),f"removed_{ref}_target_events":int(obs[rem].sum()),
                            **{f"added_{ref}_joint_{s}_n":int(v) for s,v in zip(STATES,np.bincount(st[add],minlength=4))},
                            **{f"removed_{ref}_joint_{s}_n":int(v) for s,v in zip(STATES,np.bincount(st[rem],minlength=4))}})
            capture.append(row)
    pjoint=np.stack([q,independent(p[1]),independent(p[0])])
    require(np.max(np.abs(pjoint.sum(axis=-1)-1))<=1e-12,"Joint probabilities violate simplex")
    jvalues=np.empty((len(JOINT_MODELS),2))
    actual=np.bincount(st,minlength=4)
    for i,model in enumerate(JOINT_MODELS):
        pp=pjoint[i]
        jvalues[i]=joint_losses(st,pp)
        joint.append(dict(meta,model=model,component="four_state",joint_log_loss=jvalues[i,0],
                          multiclass_brier=jvalues[i,1],joint_positive_events=int(actual[3]),
                          any_positive_events=int(n-actual[0])))
        for lab,obs,v in [("joint_positive",(st==3).astype(int),pp[:,3]),
                          ("any_positive",(st!=0).astype(int),1-pp[:,0])]:
            joint.append(dict(meta,model=model,component=lab,events=int(obs.sum()),**binary_small(obs,v)))
        for t,label in enumerate(STATES):
            expected=pp[:,t].sum()
            cal.append(dict(meta,model=model,state=label,observed_events=int(actual[t]),
                            observed_proportion=actual[t]/n,mean_predicted_probability=pp[:,t].mean(),
                            expected_events=expected,observed_minus_expected_events=actual[t]-expected,
                            observed_minus_expected_pp=100*(actual[t]-expected)/n,
                            observed_expected_ratio=actual[t]/expected if expected else np.nan))
    return dict(meta=meta,perf=perf,capture=capture,joint=joint,cal=cal,lists=np.array(selected),
                capture_counts=capture_counts,performance=point_perf,metrics=metric_values,joint_values=jvalues,
                pjoint=pjoint)


MARGINAL_BOOT_METRICS = ("log_loss","Brier","AUROC","recall_pct")
JOINT_BOOT_METRICS = ("joint_log_loss","multiclass_brier")


def bootstrap(ds,ids,y,p,pjoint,groups,reason,expected):
    pos = np.arange(len(y))
    pp = np.moveaxis(p,0,1)
    pp_clip = np.clip(pp,1e-9,1-1e-9)
    loss = -np.log(np.where(y[:,None,:],pp_clip,1-pp_clip))
    bs = (pp_clip-y[:,None,:])**2
    truth = y@[2,1]
    joint_log = -np.log(np.maximum(pjoint[:,pos,truth],1e-15)).T
    joint_bs = ((pjoint-np.eye(4)[truth])**2).sum(axis=-1).T
    stream = [SEED,2,list(COHORTS).index(ds)]
    rng = np.random.default_rng(np.random.SeedSequence(stream))
    m = np.full((BOOT if groups else 0,len(MODELS),2,len(MARGINAL_BOOT_METRICS)),np.nan)
    joint = np.full((len(m),len(JOINT_MODELS),len(JOINT_BOOT_METRICS)),np.nan)
    draw_stats = np.empty((len(m),4),dtype=int)

    def measured(ix):
        k=(len(ix)+9)//10
        obs=y[ix]
        totals=obs.sum(axis=0)
        draws=pp[ix]
        probability_ranks=rankdata(pp_clip[ix],axis=0,method="average")
        numerator=(obs[:,None,:]*probability_ranks).sum(axis=0)-totals*(totals+1)/2
        denom=totals*(len(ix)-totals)
        roc=np.divide(numerator,denom,out=np.full((len(MODELS),2),np.nan),where=denom>0)
        capture=np.full((len(MODELS),2),np.nan)
        for model in range(len(MODELS)):
            for t in range(2):
                if totals[t]:
                    take=ranked(draws[:,model,t],ids[ix],k,ix)
                    capture[model,t]=100*obs[take,t].sum()/totals[t]
        mvalues=np.stack((loss[ix].mean(axis=0),bs[ix].mean(axis=0),roc,capture),axis=-1)
        jvalues=np.column_stack((joint_log[ix].mean(axis=0),joint_bs[ix].mean(axis=0)))
        return mvalues,jvalues,np.array([len(ix),k,*totals])

    # This part checks the alternate rank-based AUROC and the draw statistic
    # implementation against point metrics before the actual cluster resampling.
    a,b,_=measured(pos)
    require(np.max(np.abs(a-expected["performance"]))<=1e-11
            and np.max(np.abs(b-expected["joint_values"]))<=1e-11,"Bootstrap/point metric mismatch")
    for i in range(len(m)):
        ix=authority.draw(groups,rng)
        m[i],joint[i],draw_stats[i]=measured(ix)
    rec = dict(expected["meta"],resampling_unit="baseline_household" if ds=="ELSA" else "PSU_within_stratum",
               clusters=sum(map(len,groups)) if groups else None,strata=len(groups) if groups else None,
               requested=BOOT,attempted=len(m),design_unavailable_reason=reason,seed_entropy="/".join(map(str,stream)),
               zero_M=int((draw_stats[:,2]==0).sum()),zero_R=int((draw_stats[:,3]==0).sum()),
               no_M_nonevents=int((draw_stats[:,0]==draw_stats[:,2]).sum()),
               no_R_nonevents=int((draw_stats[:,0]==draw_stats[:,3]).sum()))
    if len(m):
        for label,v in zip(("n","capacity","M_events","R_events"),draw_stats.T):
            rec[f"resample_{label}_min"]=int(min(v))
            rec[f"resample_{label}_max"]=int(max(v))
    return m,joint,draw_stats,rec


def compare_results(data, draws, joint_draws, boot_meta):
    meta = data["meta"]
    rows, summaries = [],[]
    cap = data["capture"]
    cap_lookup = {(r["model"],r["target"]):r for r in cap}

    def add(meta_row, metric, a, b, draw=None):
        delta = a-b
        row = dict(meta_row,metric=metric,model_estimate=a,reference_estimate=b,difference=delta)
        if metric in {"log_loss","joint_log_loss"}:
            row["relative_log_loss_change_pct"]=100*delta/b
        if metric=="joint_log_loss":
            row["joint_log_loss_relative_improvement_pct"]=-100*delta/b
        if draw is not None:
            v = draw[np.isfinite(draw)]
            status = ("conditional_percentile_95" if len(v) else
                      "not_estimable_no_valid_observation" if boot_meta["attempted"] else "not_estimable_design")
            lo,hi = np.percentile(v,[2.5,97.5],method="linear") if len(v) else [np.nan,np.nan]
            row.update(conditional_ci95_low=lo,conditional_ci95_high=hi,bootstrap_valid=len(v),
                       bootstrap_invalid=boot_meta["attempted"]-len(v),bootstrap_ci_status=status)
            summaries.append(dict(boot_meta,model=meta_row["model"],reference_model=meta_row["reference_model"],
                                  target=meta_row["target"],metric=metric,valid=len(v),
                                  invalid=boot_meta["attempted"]-len(v),ci_status=status,
                                  invalid_reason=("no_events_or_no_nonevents" if len(v)<boot_meta["attempted"] else
                                                  boot_meta["design_unavailable_reason"])))
        rows.append(row)

    for model,ref in CONTRASTS:
        i,j=MODELS.index(model),MODELS.index(ref)
        for t,target in enumerate(TARGETS):
            a=data["metrics"][model,target]
            b=data["metrics"][ref,target]
            fields=dict(meta,model=model,reference_model=ref,target=target,analysis="marginal_or_capture",
                        target_events=meta[f"{target}_events"])
            for name in a:
                delta_draws=(draws[:,i,t,MARGINAL_BOOT_METRICS.index(name)]-draws[:,j,t,MARGINAL_BOOT_METRICS.index(name)]
                             if name in MARGINAL_BOOT_METRICS else None)
                add(fields,name,a[name],b[name],delta_draws)
            for name in ("captured_events","recall_pct","precision_pct"):
                delta_draws=draws[:,i,t,3]-draws[:,j,t,3] if name=="recall_pct" else None
                add(fields,name,cap_lookup[model,target][name],cap_lookup[ref,target][name],delta_draws)
    for j,ref in enumerate(JOINT_REFERENCES,1):
        for t,name in enumerate(JOINT_BOOT_METRICS):
            add(dict(meta,model="M2",reference_model=ref,target="four_state",analysis="joint"),
                name,data["joint_values"][0,t],data["joint_values"][j,t],joint_draws[:,0,t]-joint_draws[:,j,t])
    return rows,summaries


def evaluated(out,d):
    gate=json.loads((out/"OPT05_BASELINE_QC.json").read_text())
    dev=json.loads((out/"OPT05_DEVELOPMENT_RECORD.json").read_text())
    require(dev["status"]=="CHARLS_MODELS_FROZEN" and dev["baseline_qc_sha256"]==sha(out/"OPT05_BASELINE_QC.json"),
            "Model freeze or historical gate identity mismatch")
    model_file=d/"CHARLS_frozen_OPT05_models.joblib"
    require(sha(model_file)==dev["assets"][model_file.name],"Frozen CHARLS model digest mismatch")
    pack=joblib.load(model_file)
    require(pack["parameters"]==dev["selected"],"Loaded final parameters differ from CHARLS lock")
    used={}
    errors={}
    checks={}
    tables={name:[] for name in ["EXTERNAL_PREDICTION_PERFORMANCE","EXTERNAL_PAIRED_COMPARISONS",
                                "EXTERNAL_FIXED_CAPACITY_CAPTURE","EXTERNAL_JOINT_OUTCOME_PERFORMANCE",
                                "EXTERNAL_JOINT_CALIBRATION","BOOTSTRAP_SUMMARY"]}
    archives={}
    for ds in COHORTS:
        if gate["external"][ds]["status"]!="ready":
            errors[ds]=gate["external"][ds]["reason"]
            continue
        try:
            sources={}
            x,ids,y,frozen,_,groups,reason,design=external_input(ds,sources)
            require(all(gate["external_source_sha256"].get(k)==v for k,v in sources.items()),
                    "External input digest differs from B0 reconciliation")
            used.update(sources)
            p,q,member,err=predict(pack,x)
            require(np.max(np.abs(p[0]-frozen))<=1e-10,"Final applied B0 no longer reproduces historical probabilities")
            if pack["parameters"]["kappa"]==0:
                require(np.array_equal(p[1],p[2]),"Zero-coupling score equivalence failed")
            result=point(ds,ids,y,p,q)
            draws,jdraws,diag,bmeta=bootstrap(ds,ids,y,p,result["pjoint"],groups,reason,result)
            contrasts,summary=compare_results(result,draws,jdraws,bmeta)
        except (ValueError,KeyError,OSError) as error:
            errors[ds]=str(error)
            continue
        design.assign(row=np.arange(len(ids)),M1=y[:,0],R1=y[:,1]).to_parquet(d/f"{ds}_evaluation_key.parquet",index=False)
        np.savez_compressed(d/f"{ds}_external_predictions.npz",models=np.array(MODELS),targets=np.array(TARGETS),
                            joint_models=np.array(JOINT_MODELS),states=np.array(STATES),probability=p,
                            joint_probabilities=result["pjoint"],bag_learner_probability=member,
                            selected_rows=result["lists"])
        np.savez_compressed(d/f"{ds}_paired_cluster_bootstrap.npz",models=np.array(MODELS),targets=np.array(TARGETS),
                            joint_models=np.array(JOINT_MODELS),marginal_metrics=np.array(MARGINAL_BOOT_METRICS),
                            joint_metrics=np.array(JOINT_BOOT_METRICS),replicate=np.arange(1,len(diag)+1),
                            draw_stats_n_k_M_R=diag,marginal=draws,joint=jdraws)
        for name,key in [("EXTERNAL_PREDICTION_PERFORMANCE","perf"),("EXTERNAL_FIXED_CAPACITY_CAPTURE","capture"),
                         ("EXTERNAL_JOINT_OUTCOME_PERFORMANCE","joint"),("EXTERNAL_JOINT_CALIBRATION","cal")]:
            tables[name].extend(result[key])
        tables["EXTERNAL_PAIRED_COMPARISONS"].extend(contrasts)
        tables["BOOTSTRAP_SUMMARY"].extend(summary)
        for f in [d/f"{ds}_evaluation_key.parquet",d/f"{ds}_external_predictions.npz",
                  d/f"{ds}_paired_cluster_bootstrap.npz"]:
            f.chmod(0o600)
            archives[f.name]=sha(f)
        checks[ds]=dict(inference="frozen CHARLS model conditional evaluation",bootstrap=bmeta,
                        external_gamma0_max_abs_error=err)
        print(f"{ds} five frozen methods evaluated. Bootstrap draws: {len(diag)}",flush=True)
    hashes={}
    for name,data in tables.items():
        if data:
            path=out/f"OPT05_{name}.csv"
            pd.DataFrame(data).to_csv(path,index=False,float_format="%.16g")
            hashes[path.name]=sha(path)
    write_json(out/"OPT05_RUN_RECORD.json",dict(status="EVALUATION_COMPLETE" if not errors else
               "PARTIAL_EVALUATION" if checks else "EVALUATION_BLOCKED",
               development_record_sha256=sha(out/"OPT05_DEVELOPMENT_RECORD.json"),
               evaluation_code_sha256=sha(Path(__file__)),
               inherited_opt02_resampling_code_sha256=sha(OPT02/"opt02.py"),
               source_sha256=used,model_sha256=sha(model_file),evaluated=checks,blocked=errors,
               bootstrap_archive_axes={"marginal":["replicate","model","target","metric"],
                                       "joint":["replicate","joint model","metric"]},
               restricted_asset_sha256=archives,aggregate_sha256=hashes))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["baseline-qc","evaluate"])
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    out=args.output_dir
    d=protected(out)
    os.umask(0o077)
    with threadpool_limits(1):
        if args.action=="baseline-qc":
            baseline(out,d)
        else:
            require(not (out/"OPT05_RUN_RECORD.json").exists(),"Existing external evaluation record found")
            evaluated(out,d)


if __name__=="__main__":
    main()
