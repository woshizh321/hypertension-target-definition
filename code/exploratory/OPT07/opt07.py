"""Evaluate purpose-aligned fixed-capacity selection using archived scores only.

Main comparisons use the original fixed A reference. CHARLS D averages the
two repeat-specific products. D_avg_margin_product is sensitivity only.
The original largest-remainder fold capacity and tie rule are preserved.
"""
import argparse
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

CODE_HERE = Path(__file__).resolve().parent
import sys as _runtime_sys
_runtime_sys.path.insert(0, str(CODE_HERE.parent))
from private_workspace import workspace

HERE = workspace() / "PHASEIII" / CODE_HERE.name
ROOT=HERE.parents[1]
OPT01,OPT02,OPT03,OPT05,OPT06B=(HERE.parent/x for x in ("OPT01","OPT02","OPT03","OPT05","OPT06B"))
sys.dont_write_bytecode=True
sys.path.insert(0, str(CODE_HERE.parent / "OPT05"))
from opt05_external import authority,external_input
from opt05_models import core
from opt03_evaluate import validation_partition

STATES=("00","01","10","11")
N_EXPECTED={"CHARLS":(4512,189,524,78),"ELSA":(1595,97,338,45),"HRS":(1276,151,161,35)}
CAPACITY={"CHARLS":531,"ELSA":208,"HRS":163}
ORDER=("A","B","C","D","E","F")
SENSITIVITY="D_avg_margin_product"
LABELS=dict(A="original_M_risk",B="original_R_risk",C="equal_weight_rank_fusion",
            D="independence_gap_risk",E="multinomial_state_10",F="fixed_margin_state_10",
            D_avg_margin_product="independence_gap_risk_product_of_average_margins")
COMPARISONS=(("D","A"),("E","A"),("F","A"),("F","D"),("E","F"),
             ("C","A"),("B","A"),(SENSITIVITY,"A"),(SENSITIVITY,"D"))
PRIMARY={("D","A"),("E","A"),("F","A"),("F","D")}
BOOT=2000
FALLBACK_SEED=2026112707


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def require(condition,message):
    if not condition:
        raise ValueError(message)


def checked_asset(stage,record,name):
    file=stage/"restricted"/name
    key="restricted_assets" if stage==OPT03 else "restricted_asset_sha256"
    require(sha(file)==record[key][name],f"Archived {name} SHA-256 mismatch")
    return file


def outcomes(cohort,y):
    require(np.isin(y,[0,1]).all(),f"{cohort} endpoint is not binary and complete")
    value=np.bincount(y.astype(int) @ [2,1],minlength=4)
    require(tuple(value)==N_EXPECTED[cohort] and len(y)==sum(N_EXPECTED[cohort])
            and (len(y)+9)//10 == CAPACITY[cohort],f"{cohort} original paired outcome counts mismatch")
    return value


def legal_prob(p,margin=None):
    require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),"Probability values invalid or incomplete")
    if p.ndim==2 and p.shape[1]==4:
        require(np.max(np.abs(p.sum(axis=1)-1))<1e-12,"Joint probabilities do not sum to 1")
        if margin is not None:
            require(np.max(np.abs(core.margins(p)-margin))<1e-12,"Archived joint margins do not match B0")


def identity(frame,ids,y):
    require(len(frame)==len(ids) and np.array_equal(frame.row,np.arange(len(ids)))
            and np.array_equal(frame.id.astype(str),ids) and np.array_equal(frame[["M1","R1"]],y),
            "Stored participant/outcome/row alignment failed")


def build_internal(scope,inputs,sources,issues):
    ids,y,outer,saved,lock03,lock06=inputs
    archival=checked_asset(OPT03,lock03,"outer_and_repeat_predictions.parquet")
    data=pd.read_parquet(archival)
    average=pd.read_parquet(checked_asset(OPT03,lock03,"average_predictions.parquet"))
    margin={}
    for r in (1,2):
        f=data.query("block==@scope and model=='B0' and repeat==@r").sort_values("row")
        identity(f,ids,y)
        require(np.array_equal(f.fold,outer[r-1]),"B0 original outer folds differ")
        margin[r]=f[["p_M","p_R"]].to_numpy()
        legal_prob(margin[r])
    f=average.query("block==@scope and model=='B0'").sort_values("row")
    identity(f,ids,y)
    margin[0]=f[["p_M","p_R"]].to_numpy()
    require(np.array_equal(margin[0],np.mean([margin[1],margin[2]],axis=0))
            and np.array_equal(margin[0],saved[[f"{scope}_M",f"{scope}_R"]]),
            "B0 averaged margins do not match repeats and Phase I")
    view={r:dict(A=margin[r][:,0],B=margin[r][:,1],
                 D=margin[r][:,0]*(1-margin[r][:,1])) for r in (1,2)}
    view[0]=dict(A=margin[0][:,0],B=margin[0][:,1],D=.5*(view[1]["D"]+view[2]["D"]),
                 D_avg_margin_product=margin[0][:,0]*(1-margin[0][:,1]))
    joint_e={}
    try:
        jf=pd.read_parquet(checked_asset(OPT03,lock03,"multinomial_joint_predictions.parquet"))
        for r in (0,1,2):
            f=jf.query("block==@scope and repeat==@r").sort_values("row")
            identity(f,ids,y)
            if r:
                require(np.array_equal(f.fold,outer[r-1]),"M2 source outer folds are different")
            p=f[[f"p{s}" for s in STATES]].to_numpy()
            legal_prob(p)
            joint_e[r]=p
        require(np.array_equal(joint_e[0],.5*(joint_e[1]+joint_e[2])),"Stored M2 OOF joint average differs")
        for r in (0,1,2):
            view[r]["E"]=joint_e[r][:,2]
    except (ValueError,KeyError,OSError) as e:
        joint_e={}
        issues[f"CHARLS/{scope}/E"]=str(e)
    try:
        require(lock06["opt03_run_sha256"]==sha(OPT03/"OPT03_RUN_RECORD.json")
                and lock06["source_checks"][f"CHARLS/{scope}"]["status"]=="complete",
                "J2 is not linked to the verified OPT03 outer folds")
        path=checked_asset(OPT06B,lock06,f"CHARLS_{scope}_actual_joint_predictions.npz")
        with np.load(path) as z:
            require(np.array_equal(z["id"],ids) and np.array_equal(z["M1"],y[:,0])
                    and np.array_equal(z["R1"],y[:,1]) and np.array_equal(z["states"],STATES)
                    and np.array_equal(z["original_outer_fold"],outer),"Archived J2 cohort/fold identity mismatch")
            for r in (0,1,2):
                require(np.array_equal(z["B0_original_margin"][r],margin[r])
                        and np.array_equal(z[f"J0_repeat_{r}"][:,2],view[r]["D"]),"D and F frozen basis disagrees")
                if joint_e:
                    require(np.array_equal(z[f"J1_repeat_{r}"],joint_e[r]),"OPT06B and OPT03 M2 arrays differ")
                q=z[f"J2_repeat_{r}"]
                legal_prob(q,margin[r])
                require(np.max(np.abs(q[:,2]-(margin[r][:,0]-q[:,3])))<1e-12,"J2 state 10 mismatch")
            require(np.array_equal(z["J2_repeat_0"],.5*(z["J2_repeat_1"]+z["J2_repeat_2"])),
                    "J2 joint average differs from repeats")
            for r in (0,1,2):
                view[r]["F"]=z[f"J2_repeat_{r}"][:,2]
        sources[f"CHARLS/{scope}/joint_archive_sha256"]=sha(path)
    except (ValueError,KeyError,OSError) as e:
        issues[f"CHARLS/{scope}/F"]=str(e)
    return view


def build_external(cohort,lock05,lock06,issues,sources):
    verified={}
    _,ids,y,b0,_,groups,reason,design=external_input(cohort,verified)
    mask=outcomes(cohort,y)
    require(all(lock05["source_sha256"].get(key)==v for key,v in verified.items()),
            "Historical external B0 or native source SHA-256 differs from OPT05 authority")
    sources[cohort+"_external_files"]=verified
    view=dict(A=b0[:,0],B=b0[:,1],D=b0[:,0]*(1-b0[:,1]))
    j1=None
    try:
        key=pd.read_parquet(checked_asset(OPT05,lock05,f"{cohort}_evaluation_key.parquet")).sort_values("row")
        identity(key,ids,y)
        require(all(np.array_equal(key[c].astype(str),design[c].astype(str)) for c in design.columns),
                "OPT05 native grouping differs")
        path=checked_asset(OPT05,lock05,f"{cohort}_external_predictions.npz")
        with np.load(path) as z:
            require(np.array_equal(z["targets"],["M","R"]) and np.array_equal(z["states"],STATES)
                    and np.array_equal(z["probability"][list(z["models"]).index("B0")],b0),
                    "External archived score axes or B0 mismatch")
            j1=z["joint_probabilities"][list(z["joint_models"]).index("M2")]
            legal_prob(j1,z["probability"][list(z["models"]).index("M2")])
        view["E"]=j1[:,2]
        sources[f"{cohort}/opt05_prediction_sha256"]=sha(path)
    except (ValueError,KeyError,OSError) as e:
        j1=None
        issues[f"{cohort}/BASE/E"]=str(e)
    try:
        require(lock06["opt05_run_sha256"]==sha(OPT05/"OPT05_RUN_RECORD.json")
                and lock06["source_checks"][f"{cohort}/BASE"]["status"]=="complete",
                "J2 external freeze identities do not match OPT05")
        path=checked_asset(OPT06B,lock06,f"{cohort}_actual_joint_predictions.npz")
        with np.load(path) as z:
            require(np.array_equal(z["id"],ids) and np.array_equal(z["M1"],y[:,0])
                    and np.array_equal(z["R1"],y[:,1]) and np.array_equal(z["states"],STATES)
                    and np.array_equal(z["B0_original_margin"],b0)
                    and np.array_equal(z["J0"][:,2],view["D"]),"External J2/draw diagonal identity mismatch")
            if j1 is not None:
                require(np.array_equal(z["J1"],j1),"Joint E prediction assets disagree")
            legal_prob(z["J2"],b0)
            require(np.max(np.abs(z["J2"][:,2]-(b0[:,0]-z["J2"][:,3])))<1e-12,"J2 state 10 mismatch")
            view["F"]=z["J2"][:,2]
        sources[f"{cohort}/opt06b_prediction_sha256"]=sha(path)
    except (ValueError,KeyError,OSError) as e:
        issues[f"{cohort}/BASE/F"]=str(e)
    return dict(cohort=cohort,predictor_set="BASE",ids=ids,y=y,states=mask,views={0:view},
                groups=groups,group_problem=reason,folds=None)


def load_assets():
    lock03=json.loads((OPT03/"OPT03_RUN_RECORD.json").read_text())
    lock05=json.loads((OPT05/"OPT05_RUN_RECORD.json").read_text())
    lock06=json.loads((OPT06B/"OPT06B_RUN_RECORD.json").read_text())
    issues={}
    sources={}
    scopes=[]
    try:
        require(lock03["status"]=="FIT_AND_EVALUATION_COMPLETE","OPT03 original held-out evaluation incomplete")
        _,_,ids,groups,y,_,outer,saved,phase1=core.original_assets()
        require(phase1==lock03["source_sha256"],"Phase I authoritative source differs from OPT03")
        key=pd.read_parquet(checked_asset(OPT03,lock03,"cohort_key.parquet")).sort_values("row")
        identity(key,ids,y)
        require(np.array_equal(key.community.astype(str),groups)
                and np.array_equal(key[["fold_repeat_1","fold_repeat_2"]].to_numpy().T,outer+1),
                "Stored OPT03 community and outer repeat-fold IDs differ")
        for r in range(2):
            require(all(not set(groups[outer[r]==f]) & set(groups[outer[r]!=f]) for f in range(5)),
                    "Original outer community split is invalid")
        m=outcomes("CHARLS",y)
        sources["PhaseI_CHARLS_files"]=phase1
        for block in ("FULL","BASE"):
            try:
                views=build_internal(block,(ids,y,outer+1,saved,lock03,lock06),sources,issues)
                scopes.append(dict(cohort="CHARLS",predictor_set=block,ids=ids,y=y,states=m,
                                   views=views,groups=len(set(groups)),folds=outer+1,group_problem=""))
            except (ValueError,KeyError,OSError) as e:
                issues[f"CHARLS/{block}"]=str(e)
    except (ValueError,KeyError,OSError) as e:
        issues["CHARLS"]=str(e)
    for cohort in ("ELSA","HRS"):
        try:
            scopes.append(build_external(cohort,lock05,lock06,issues,sources))
        except (ValueError,KeyError,OSError) as e:
            issues[f"{cohort}/BASE"]=str(e)
    return scopes,sources,issues,lock05,lock06


def scoring(view):
    numerical=np.column_stack((view["A"],view["B"]))
    ranks=rankdata(numerical,axis=0,method="average")/len(numerical)
    fusion=.5*ranks[:,0]+.5*ranks[:,1]
    score=dict(view,C=fusion)
    return {key:score[key] for key in (*ORDER,SENSITIVITY) if key in score}


def selected(score,ids,k,original):
    return np.lexsort((np.arange(len(ids)),original,ids,-score))[:k]


def make_lists(ids,view,parts):
    """Construct lists from frozen scores only; parts are held-out rows and quotas."""
    lists={}
    for local,k in parts:
        computed=scoring({m:v[local] for m,v in view.items()})
        for m,score in computed.items():
            lists.setdefault(m,[]).append(local[selected(score,ids[local],int(k),local)])
    return {m:np.concatenate(ix) for m,ix in lists.items()}


def construct(scopes):
    prepared=[]
    for s in scopes:
        view=s["views"]
        ids=s["ids"]
        n=len(ids)
        k=(n+9)//10
        notes={}
        lists=make_lists(ids,view[0],[(np.arange(n),k)])
        notes["mean_OOF" if s["cohort"]=="CHARLS" else "external_frozen",0]=lists
        quotas=[]
        if s["cohort"]=="CHARLS":
            for r in (1,2):
                part=validation_partition(s["folds"],r-1)
                require(sum(k for _,k in part)==CAPACITY["CHARLS"],"Fold capacity total mismatch")
                notes["within_fold_repeat",r]=make_lists(ids,view[r],part)
                quotas.append([dict(fold=j+1,n=len(ix),k=int(cap)) for j,(ix,cap) in enumerate(part)])
        for l in notes.values():
            require(all(len(np.unique(ix))==k for ix in l.values()),"Fixed capacity not achieved")
        prepared.append((s,notes,quotas))
    return prepared


def outcomes_and_capture(meta,y,lists):
    joint=y@[2,1]
    total=np.bincount(joint,minlength=4)
    k=meta["capacity"]
    comp,joint_table,replace=[],[],[]
    original=lists["A"]
    a_events=int((joint[original]==2).sum())
    require(a_events>0,"A reference gap events equals zero")
    for label,ix in lists.items():
        local=np.bincount(joint[ix],minlength=4)
        n=int(local[2])
        plus=np.setdiff1d(ix,original)
        minus=np.setdiff1d(original,ix)
        counts=[np.bincount(joint[z],minlength=4) for z in (plus,minus)]
        require(len(plus)==len(minus) and n-a_events==counts[0][2]-counts[1][2],"Outcome replacement mismatch")
        overlap=k-len(plus)
        comp.append(dict(meta,strategy=label,strategy_label=LABELS[label],gap_captured=n,
                         recall_gap_pct=100*n/total[2],precision_gap_pct=100*n/k,gap_events_per_100_selected=100*n/k,
                         gap_event_delta_vs_A=n-a_events,recall_gap_pp_delta_vs_A=100*(n-a_events)/total[2],
                         relative_gap_capture_delta_vs_A_pct=100*(n-a_events)/a_events,
                         M_captured=int(local[2]+local[3]),R_captured=int(local[1]+local[3]),
                         M_recall_pct=100*(local[2]+local[3])/(total[2]+total[3]),
                         R_recall_pct=100*(local[1]+local[3])/(total[1]+total[3]),
                         M_pos_R_pos_captured=int(local[3]),replacements_vs_A=len(plus),overlap_vs_A_n=overlap,
                         overlap_vs_A_pct=100*overlap/k,jaccard_vs_A=overlap/(2*k-overlap)))
        for t,state in enumerate(STATES):
            joint_table.append(dict(meta,strategy=label,state=state,population_state_n=int(total[t]),
                                    selected_state_n=int(local[t]),selected_state_pct=100*local[t]/k,
                                    state_capture_pct=100*local[t]/total[t]))
            replace.append(dict(meta,strategy=label,reference="A",state=state,added_n=int(counts[0][t]),
                                removed_n=int(counts[1][t]),net_state_change=int(counts[0][t]-counts[1][t]),
                                total_replacements=len(plus),overlap_n=overlap,jaccard=overlap/(2*k-overlap)))
    return comp,joint_table,replace


def score_performance(meta,y,view):
    gap=((y@[2,1])==2).astype(int)
    rows=[]
    for name,score in scoring(view).items():
        if name in {"A","B","C"}:
            metrics=dict(AUROC=roc_auc_score(gap,score),AP=average_precision_score(gap,score),
                         observed_gap_proportion=gap.mean())
        else:
            metrics=core.marginal_metrics(gap,score)
            metrics["observed_gap_proportion"]=metrics.pop("observed_event_proportion")
        rows.append(dict(meta,strategy=name,score_semantics="gap_probability" if name not in {"A","B","C"}
                         else "gap_ranking_only",**metrics))
    return rows


def weights_from_history(s,lock05,lock06):
    ds=s["cohort"]
    y=s["y"]
    groups=s["groups"]
    require(groups is not None, f"No verified cluster design: {s['group_problem']}")
    unavailable=""
    try:
        path=checked_asset(OPT06B,lock06,f"{ds}_OPT05_paired_resampling.npz")
        require(lock06["opt05_run_sha256"]==sha(OPT05/"OPT05_RUN_RECORD.json"),"OPT06B archive not aligned to OPT05")
        with np.load(path) as z:
            w=z["multiplicity_by_cohort_row"].copy()
            diag=z["draw_stats"]
            rep=z["replicate"]
        require(w.shape==(BOOT,len(y)) and w.dtype.kind in "ui"
                and np.array_equal(rep,np.arange(1,BOOT+1)),"Archive bootstrap multiplicity shape or draw IDs invalid")
        n=w.sum(axis=1)
        require(np.array_equal(diag,np.column_stack((n,(n+9)//10,w@y))),"Archived multiplicities fail original n/k/M/R checks")
        entropy=lock06["source_checks"][f"{ds}/BASE"]["seed_entropy"]
        rng=np.random.default_rng(np.random.SeedSequence(entropy))
        for j in range(BOOT):
            ix=authority.draw(groups,rng)
            require(np.array_equal(np.bincount(ix,minlength=len(y)),w[j]),"Archived cluster-draw reconstruction failed")
        return w,dict(source="OPT06B_exact_multiplicities_reverified",source_sha256=sha(path),
                      entropy=entropy,verified_cluster_draws=BOOT)
    except (ValueError,KeyError,OSError) as e:
        unavailable=str(e)
    # If a protected historical archive cannot be reused, retain the frozen
    # source-cluster design and a pre-fixed OPT07 seed for that cohort.
    entropy=[FALLBACK_SEED,0 if ds=="ELSA" else 1]
    rng=np.random.default_rng(np.random.SeedSequence(entropy))
    w=np.stack([np.bincount(authority.draw(groups,rng),minlength=len(y)) for _ in range(BOOT)])
    return w,dict(source="frozen_cluster_design_new_seed",historical_archive_limitation=unavailable,
                  entropy=entropy,verified_cluster_draws=BOOT)


def bootstrap(s,w):
    y=s["y"]
    gap=(y@[2,1])==2
    ids=s["ids"]
    view=s["views"][0]
    labels=list(scoring(view))
    boot=np.full((len(w),len(labels)),np.nan)
    diagnostics=np.empty((len(w),5),int)
    for b,weight in enumerate(w):
        ix=np.repeat(np.arange(len(y)),weight.astype(int))
        k=(len(ix)+9)//10
        obs=gap[ix]
        n=obs.sum()
        diagnostics[b]=(len(ix),k,*y[ix].sum(axis=0),n)
        if not n:
            continue
        score=scoring({m:v[ix] for m,v in view.items()})
        for j,name in enumerate(labels):
            lst=selected(score[name],ids[ix],k,ix)
            boot[b,j]=100*obs[lst].sum()/n
    return labels,boot,diagnostics


def pairwise(meta,rows,draw=None):
    table={q["strategy"]:q for q in rows}
    ans=[]
    for a,b in COMPARISONS:
        if a not in table or b not in table:
            continue
        n,m=table[a]["gap_captured"],table[b]["gap_captured"]
        delta=100*(n-m)/meta["gap_events"]
        role="primary_comparison" if (a,b) in PRIMARY else (
            "sensitivity" if SENSITIVITY in (a,b) else "auxiliary_comparison")
        row=dict(meta,strategy=a,reference=b,analysis_role=role,
                 strategy_gap_events=n,reference_gap_events=m,gap_capture_n_difference=n-m,
                 recall_gap_pp_difference=delta,relative_gap_capture_change_pct=100*(n-m)/m if m else np.nan)
        if draw is not None and (a,b) in PRIMARY:
            labels,values,_=draw
            v=values[:,labels.index(a)]-values[:,labels.index(b)]
            x=v[np.isfinite(v)]
            lo,hi=np.percentile(x,[2.5,97.5],method="linear") if len(x) else [np.nan,np.nan]
            row.update(conditional_ci95_low_pp=lo,conditional_ci95_high_pp=hi,
                       bootstrap_valid=len(x),bootstrap_invalid=len(v)-len(x),
                       bootstrap_invalid_reason="zero_gap_events" if len(v)>len(x) else "")
        ans.append(row)
    return ans


def meta_for(s,view,repeat,fold=0,index=None,k=None):
    y=s["y"] if index is None else s["y"][index]
    n=len(y)
    horizon=2 if s["cohort"]=="CHARLS" else 4
    return dict(cohort=s["cohort"],predictor_set=s["predictor_set"],
                view=view,repeat=repeat,fold=fold,n=n,capacity=(n+9)//10 if k is None else int(k),
                horizon_approx_years=horizon,gap_events=int(((y@[2,1])==2).sum()),
                M_events=int(y[:,0].sum()),R_events=int(y[:,1].sum()))


def dataset_key(s):
    return f"{s['cohort']}/{s['predictor_set']}"


def design_units(s):
    groups=s["groups"]
    if s["cohort"]=="CHARLS":
        return str(groups)+" 个原始社区"
    if groups is None:
        return "原始抽样单位不可复核"
    if s["cohort"]=="ELSA":
        return str(len(groups[0]))+" 个基线家庭"
    return f"{len(groups)} 层、{sum(map(len,groups))} 个层内 PSU"


def write_feasibility(out,scopes,issues):
    lines=["# OPT07 数据及预测资产可行性", "",
           "使用 Phase I 基线 M−/R− 共同队列。下表计数均从逐人二元随访记录交叉得到。",
           "", "| 队列 / 变量集 | N | 00 | 01 | 10 | 11 | M 事件 | R 事件 | 容量 | 原始抽样或分折单位 | 可用策略 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for s in scopes:
        zero,r,g,b=s["states"]
        values=(dataset_key(s),len(s["ids"]),zero,r,g,b,g+b,r+b,CAPACITY[s["cohort"]],design_units(s),
                ", ".join(j for j in ORDER if j in scoring(s["views"][0])))
        lines.append("| "+" | ".join(map(str,values))+" |")
    lines.extend(["", "状态 `10` 表示未来测量定义的血压升高且未报告专业人员识别。",
                  "",
                  "- CHARLS 的受试者、基线入组、配对结局、原始社区和两次外折从 Phase I 核验。留出折与该折训练数据的社区无交叉。B0 平均 OOF 与 Phase I 一致。逐重复 M2 来自 OPT03 外层留出预测，J2 来自 OPT06B 已归档的相同留出折。",
                  "- ELSA 采用原始 Waves 4–6 冻结样本。HRS 采用 2014–2018 CORR01 正式修正版。外部 B0、M2 和 J2 的受试者行序、配对结局和状态概率与各自冻结来源核对。",
                  "- 对四状态概率核对范围、完整性和逐行总和，并校验 J2 保持 B0 边际、归档 J0 与 OPT07 主 D 一致。可用策略在同一受试者集合上评价。",
                  "- OPT01、OPT02 提供固定秩融合和确定性名单排序规则。OPT03 提供 CHARLS 原始外折容量分配规则。STAB01 的结果用于背景，未纳入名单或估计。",
                  "- `OPT07_RUN_RECORD.json` 记录冻结输入哈希、容量分配和外部重采样核验。"])
    lines.extend(["", "## 可用性限制", ""])
    lines.extend([f"- `{k}`：{v}" for k,v in issues.items()] if issues else ["四个评价范围的 A–F 资产均核对通过。"])
    (out/"OPT07_DATA_FEASIBILITY.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def save_local(path,s,notes):
    payload=dict(id=s["ids"].astype(str),M1=s["y"][:,0],R1=s["y"][:,1])
    if s["folds"] is not None:
        payload["original_outer_fold"]=s["folds"]
    for r,view in s["views"].items():
        if r:
            fusion=np.empty(len(s["ids"]))
            for ix,_ in validation_partition(s["folds"],r-1):
                fusion[ix]=scoring({m:v[ix] for m,v in view.items()})["C"]
            scores=dict(view,C=fusion)
        else:
            scores=scoring(view)
        payload.update({f"score_repeat_{r}_{name}":v for name,v in scores.items()})
    for (view,r),lists in notes.items():
        payload.update({f"selected_rows_{view}_{r}_{strategy}":ix for strategy,ix in lists.items()})
    np.savez_compressed(path,**payload)
    path.chmod(0o600)


def compare_original_capture(s,notes,files):
    reference=files[s["predictor_set"]]
    if s["predictor_set"]=="BASE":
        reference=reference.loc[reference.cohort.eq(s["cohort"]) & reference.evaluation_subset.eq("common_pair")
                                & reference.predictor_set.eq("BASE")]
    prefixes=("M_neg_R_neg","M_neg_R_pos","M_pos_R_neg","M_pos_R_pos")
    suffix="_n" if s["predictor_set"]=="FULL" else "_selected_n"
    j=s["y"]@[2,1]
    results=[]
    for m in "ABC":
        ix=notes["mean_OOF" if s["folds"] is not None else "external_frozen",0][m]
        cols=[x+suffix for x in prefixes]
        prior=reference.loc[reference.strategy.eq(m),cols].to_numpy()
        require(prior.shape==(1,4) and np.array_equal(prior[0],np.bincount(j[ix],minlength=4)),
                f"Historical A/B/C joint-state count mismatch for {dataset_key(s)}/{m}")
        results.append(m)
    v=s["views"][0]
    ids=s["ids"]
    id_order=np.argsort(np.argsort(ids,kind="stable"),kind="stable")
    index=np.arange(len(ids))
    old=authority.select_lists(np.column_stack([v["A"],v["B"]]),id_order,index,index)
    view="mean_OOF" if s["folds"] is not None else "external_frozen"
    require(all(np.array_equal(x,notes[view,0][m]) for x,m in zip(old,"ABC")),
            f"Original A/B/C list identity failed for {dataset_key(s)}")
    return results


def evaluate(prepared,out,private,lock05,lock06,issues):
    tables={name:[] for name in ("STRATEGY_COMPARISON","PAIRED_CAPTURE_DIFFERENCES","JOINT_STATE_CAPTURE",
                                 "GAP_RISK_PERFORMANCE","SELECTION_REPLACEMENT")}
    checks,draw_checks,quotas,restricted={},{},{},{}
    baseline={"FULL":pd.read_csv(OPT01/"OPT01_JOINT_OUTCOME_CAPTURE.csv"),
              "BASE":pd.read_csv(OPT02/"OPT02_JOINT_OUTCOME_CAPTURE.csv")}
    for s,notes,fold_caps in prepared:
        ds=s["cohort"]
        key=dataset_key(s)
        filename=key.replace("/","_")+"_frozen_scores_and_lists.npz"
        save_local(private/filename,s,notes)
        restricted[filename]=sha(private/filename)
        checks[key]=dict(N=len(s["ids"]),joint_population_counts=dict(zip(STATES,map(int,s["states"]))),
                         ordered_ABC_lists_reconciled=compare_original_capture(s,notes,baseline),
                         original_design=design_units(s))
        if fold_caps:
            quotas[key]=fold_caps
        draw=None
        if ds!="CHARLS":
            try:
                w,detail=weights_from_history(s,lock05,lock06)
                draw=bootstrap(s,w)
            except (ValueError,KeyError,OSError) as e:
                issues[key+"/bootstrap"]=str(e)
            if draw is not None:
                names,values,stats=draw
                filename=ds+"_paired_bootstrap.npz"
                np.savez_compressed(private/filename,replicate=np.arange(1,len(w)+1),strategies=np.array(names),
                                    recall_gap_pct=values,draw_stats=stats,
                                    draw_stat_fields=["n","k","M_events","R_events","gap_events"])
                (private/filename).chmod(0o600)
                restricted[filename]=sha(private/filename)
                draw_checks[key]=dict(detail,valid=int(np.isfinite(values[:,0]).sum()),
                                      zero_gap=int((stats[:,4]==0).sum()),
                                      min_draw_n=int(stats[:,0].min()),max_draw_n=int(stats[:,0].max()),
                                      min_draw_K=int(stats[:,1].min()),max_draw_K=int(stats[:,1].max()),
                                      min_draw_gap=int(stats[:,4].min()),max_draw_gap=int(stats[:,4].max()))
        for (view,r),lists in notes.items():
            meta=meta_for(s,view,r)
            comp,joint,replace=outcomes_and_capture(meta,s["y"],lists)
            tables["STRATEGY_COMPARISON"].extend(comp)
            tables["JOINT_STATE_CAPTURE"].extend(joint)
            tables["SELECTION_REPLACEMENT"].extend(replace)
            tables["PAIRED_CAPTURE_DIFFERENCES"].extend(pairwise(meta,comp,draw))
            if r==0:
                tables["GAP_RISK_PERFORMANCE"].extend(score_performance(meta,s["y"],s["views"][0]))
            else:
                # Evaluate frozen probabilities within each held-out fold. The
                # report keeps the two repeat-level capture estimates separate.
                for f,(ix,k) in enumerate(validation_partition(s["folds"],r-1),1):
                    fold_view={m:v[ix] for m,v in s["views"][r].items()}
                    fields=meta_for(s,"held_out_fold",r,f,ix,k)
                    tables["GAP_RISK_PERFORMANCE"].extend(score_performance(fields,s["y"][ix],fold_view))
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(out/f"OPT07_{name}.csv",index=False)
    return tables,checks,draw_checks,quotas,restricted


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True,help="Write analysis outputs to this directory")
    out=parser.parse_args().output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    private=out/"restricted"
    private.mkdir(mode=0o700,exist_ok=True)
    private.chmod(0o700)
    start=datetime.now().astimezone()
    hashes={str(path.relative_to(ROOT)):sha(path) for path in (
        HERE / "opt07.py", OPT01/"OPT01_JOINT_OUTCOME_CAPTURE.csv",OPT02/"OPT02_JOINT_OUTCOME_CAPTURE.csv",
        OPT02/"opt02.py", OPT03/"OPT03_RUN_RECORD.json",OPT03/"opt03_fit.py",OPT03/"opt03_evaluate.py",
        OPT05/"OPT05_RUN_RECORD.json",OPT05/"opt05_external.py",OPT05/"opt05_models.py",
        OPT06B/"OPT06B_RUN_RECORD.json",ROOT/"PHASEII/STAB01/RESULTS/STAB01_SCIENTIFIC_SUMMARY.md")}
    with threadpool_limits(limits=1):
        scopes,sources,issues,lock05,lock06=load_assets()
        write_feasibility(out,scopes,issues)
        prepared=construct(scopes)
        tables,checks,draws,quotas,restricted=evaluate(prepared,out,private,lock05,lock06,issues)
    aggregate={f"OPT07_{name}.csv":sha(out/f"OPT07_{name}.csv") for name in tables}
    record=dict(status="PARTIAL_ASSET_OR_DESIGN_LIMIT" if issues else "COMPLETE",role="EXECUTOR",
                evidence_stage="EXPLORE",started_at=start.isoformat(),finished_at=datetime.now().astimezone().isoformat(),
                prediction_model_fits=0,prediction_model_parameter_updates=0,source_sha256=sources,
                code_and_authority_sha256=hashes,restricted_sha256=restricted,aggregate_sha256=aggregate,
                cohort_checks=checks,external_paired_bootstrap=draws,charls_fold_quotas_by_repeat=quotas,
                issues=issues,bootstrap_requested=BOOT,selected_capacity="ceil(N/10)",
                interval="Paired external 2.5th and 97.5th percentiles with linear interpolation",
                calibration="Diagnostic-only logistic intercept with offset and free-intercept slope; frozen scores unchanged",
                tie_break="Descending score, native string ID, original row, then resample-copy position",
                python=sys.version,platform=platform.platform(),packages={p:version(p) for p in (
                    "numpy","pandas","scipy","scikit-learn","statsmodels","pyarrow","threadpoolctl")})
    (out/"OPT07_RUN_RECORD.json").write_text(json.dumps(record,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(dict(status=record["status"],scopes=list(checks),issues=issues,
                          output_rows={name:len(rows) for name,rows in tables.items()}),ensure_ascii=False))


if __name__=="__main__":
    main()
