"""Decision quality of the frozen OPT04 CHARLS FULL refit lists.

No model fits or new draws. Two fixed Monte Carlo reference/evaluation splits,
three reference systems, inclusive OPT04 rank band and original 25 disjoint
refit pairs. Conditional MCSEs quantify draw noise, not patient uncertainty.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

CODE_HERE = Path(__file__).resolve().parent
import sys as _runtime_sys
_runtime_sys.path.insert(0, str(CODE_HERE.parent))
from private_workspace import workspace

HERE = workspace() / "PHASEIII" / CODE_HERE.name
ROOT = HERE.parents[1]
OPT03, OPT04, OPT06A, OPT07B = (HERE.parent / s for s in ('OPT03','OPT04','OPT06A','OPT07B'))
STAB = ROOT / 'PHASEII/STAB01/RESULTS'
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE_HERE.parent / "OPT03"))
import opt03_fit as original

MODELS = ('B0','B1','M1','M2','M3')
TARGETS = ('M','R')
REPS = np.arange(1,51)
K, N = 531, 5303
DIRECTIONS = {'forward':(REPS[:25], REPS[25:]), 'reverse':(REPS[25:], REPS[:25])}
SYSTEMS = ('model_specific','B0_common','B1_common_sensitivity')
COMPARISONS = (('B1','B0'),('M1','B1'),('M2','B1'),('M3','B1'),('M1','B0'),('M2','B0'),('M3','B0'))
OVERLAP_EXPECTED = {'B0':(86.546,75.134),'B1':(87.548,75.955),'M1':(87.834,78.825),
                    'M2':(86.900,75.292),'M3':(87.427,75.691)}
DISTANCE_WINDOWS = (0.1,0.5,1.0)
TOL = 1e-10


def require(p, message):
    if not p:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def source(path,digest,record):
    h=sha(path)
    require(h==digest,f'Frozen input digest mismatch: {path.name}')
    record[str(path.relative_to(ROOT))]=h
    return path


def load_json(path):
    return json.loads(path.read_text())


def checked_csv(stage,name,lock,record):
    path=stage/name
    return pd.read_csv(source(path,lock['aggregate_sha256'][name],record))


def check_draws(path,history,folds,groups):
    hist={(z['replicate'],z['repeat']+1,z['fold']+1):z for z in load_json(history)}
    require(len(hist)==2000,'STAB01 draw keys incomplete')
    rows=[json.loads(r) for r in path.read_text().splitlines()]
    expected=[(int(b),r,f) for b in REPS for r in (1,2) for f in range(1,6)]
    require([(r['perturbation'],r['repeat'],r['fold']) for r in rows]==expected,'OPT04 500 train-draw keys or order differ')
    group_counts=Counter(groups)
    allowed={(r,f):set(groups[folds[r-1]!=f]) for r in (1,2) for f in range(1,6)}
    for key,row in zip(expected,rows,strict=True):
        b,r,f=key
        sampled=row['ordered_community_draw']
        digest=hashlib.sha256('\n'.join(sampled).encode()).hexdigest()
        h=hist[key]
        require(digest==row['draw_hash']==h['draw_hash'] and h['spawn_key']==[b-1]
                and set(sampled)<=allowed[r,f] and len(sampled)==h['groups']==len(allowed[r,f])
                and sum(group_counts[g] for g in sampled)==row['sampled_rows']==h['sample_rows'],
                f'OPT04 training draw mismatches STAB01 at {key}')
    return len(rows)


def top_mask(score,ids):
    mask=np.zeros(N,dtype=bool)
    mask[original.top(score,np.arange(N),ids,K)]=True
    return mask


def validated_inputs():
    provenance={}; issues={}; ready={}; qc={}
    lock03=load_json(OPT03/'OPT03_RUN_RECORD.json')
    lock04=load_json(OPT04/'OPT04_RUN_RECORD.json')
    for path in (OPT03/'OPT03_RUN_RECORD.json',OPT04/'OPT04_RUN_RECORD.json',
                 OPT06A/'OPT06A_SCIENTIFIC_REPORT.md',OPT07B/'OPT07B_SCIENTIFIC_REPORT.md',STAB/'STAB01_SCIENTIFIC_SUMMARY.md'):
        provenance[str(path.relative_to(ROOT))]=sha(path)
    require(lock03['status']==lock04['status']=='FIT_AND_EVALUATION_COMPLETE','Prior model or evaluation authority incomplete')
    source(OPT03/'opt03_fit.py',lock03['fit_script_sha256'],provenance)
    d4=OPT04/'restricted'; d3=OPT03/'restricted'
    qc04=load_json(source(OPT04/'OPT04_REFERENCE_QC.json',lock04['reference_qc_sha256'],provenance))
    require(qc04['opt03_run_sha256']==sha(OPT03/'OPT03_RUN_RECORD.json'),'OPT04 OPT03 reference identity differs')
    _,_,ids,communities,y,state,old_folds,saved,phase1=original.original_assets()
    require(phase1==lock03['source_sha256']==qc04['phase1_sha256'],'Phase I freeze differs')
    require((len(ids),len(set(ids)))==(N,N) and tuple(y.sum(axis=0))==(602,267)
            and tuple(np.bincount(state))==(4512,189,524,78),'Outcome or person grain changed')
    folds=old_folds+1
    for stage,digest in ((d3,lock03['restricted_assets']['cohort_key.parquet']),
                         (d4,lock04['assets']['cohort_key.parquet'])):
        cohort=pd.read_parquet(source(stage/'cohort_key.parquet',digest,provenance)).sort_values('row')
        require(np.array_equal(cohort.row,np.arange(N)) and np.array_equal(ids,cohort.id.astype(str))
                and np.array_equal(cohort.community.astype(str),communities)
                and np.array_equal(y,cohort[['M1','R1']])
                and np.array_equal(folds,cohort[['fold_repeat_1','fold_repeat_2']].to_numpy().T), 'Cohort identities disagree')
    qc['verified_training_draws']=check_draws(
        source(d4/'outer_training_draws.jsonl',lock04['assets']['outer_training_draws.jsonl'],provenance),
        source(STAB/'restricted/draw_log.json',lock04['verified_STAB01_draw_log_sha256'],provenance),folds,communities)
    averages=pd.read_parquet(source(d3/'average_predictions.parquet',lock03['restricted_assets']['average_predictions.parquet'],provenance))
    stability=checked_csv(OPT04,'OPT04_LIST_STABILITY.csv',lock04,provenance)
    performance=checked_csv(OPT04,'OPT04_PERTURBATION_PERFORMANCE.csv',lock04,provenance)
    archive=source(d4/'selection_and_average_probabilities.npz',lock04['analysis_archive_sha256'],provenance)
    archive_ref=source(d4/'reference_predictions.npz',lock04['assets']['reference_predictions.npz'],provenance)
    with np.load(archive) as a:
        require(tuple(a['model'])==MODELS and tuple(a['target'])==TARGETS
                and np.array_equal(a['perturbation'],REPS),'OPT04 perturbation/model/target axes differ')
        p=a['mean_OOF_probability']; masks=a['selection']; reference_masks=a['reference_selection']; complete=a['complete']
    require(p.shape==masks.shape==(5,50,N,2) and reference_masks.shape==(5,N,2)
            and complete.shape==(5,50) and masks.dtype==reference_masks.dtype==np.bool_, 'OPT04 archive dimensions differ')
    cross_check=np.ones((5,2),dtype=bool)
    expected_order=[(r,f) for r in (1,2) for f in range(1,6)]
    qc['verified_repeat_probability_batches']=0
    for b in REPS:
        name=f'perturbation_{b:02d}.npz'
        path=d4/'batches'/name
        try:
            with np.load(source(path,lock04['batches'][name],provenance)) as a:
                raw=a['probability']
                require(a['perturbation'].item()==b and np.array_equal(a['outer_fold_order'],expected_order)
                        and raw.shape==(5,2,N,2) and np.array_equal(a['complete'],complete[:,b-1]), 'OPT04 batch lineage or axes differ')
                good=(np.isfinite(raw)&(raw>=0)&(raw<=1)).all(axis=(1,2))
                same=(raw.mean(axis=1)==p[:,b-1]).all(axis=1)
                cross_check &= good & same
                qc['verified_repeat_probability_batches']+=1
        except (KeyError,OSError,ValueError) as e:
            issues[f'raw_batch_crosscheck/{b}']=str(e)
    with np.load(archive_ref) as ref:
        for mi,model in enumerate(MODELS):
            for ti,target in enumerate(TARGETS):
                try:
                    require(cross_check[mi,ti] and complete[mi].all() and lock04['complete_by_model'][model]==50,
                            'Incomplete OPT04 draws or repeat-probability discrepancy')
                    q=p[mi,:,:,ti]; ss=masks[mi,:,:,ti]; base=ref[model][:,ti]; baseline=reference_masks[mi,:,ti]
                    require(np.isfinite(q).all() and np.isfinite(base).all() and ((0<=q)&(q<=1)).all()
                            and ((0<=base)&(base<=1)).all() and (ss.sum(axis=1)==K).all() and baseline.sum()==K,
                            'Missing probability, invalid value, or list size mismatch')
                    a=averages.query('block=="FULL" and model==@model').sort_values('row')
                    require(np.array_equal(a.row,np.arange(N)) and np.array_equal(a.id.astype(str),ids)
                            and np.array_equal(a[['M1','R1']],y) and np.array_equal(a['p_'+target],base), 'OPT03 FULL reference row/score mismatch')
                    if model=='B0':
                        require(np.array_equal(base,saved['FULL_'+target]),'Phase I B0 reference risk mismatch')
                    require(np.array_equal(top_mask(base,ids),baseline) and all(np.array_equal(top_mask(v,ids),w) for v,w in zip(q,ss,strict=True)),
                            'A frozen list does not match the original deterministic score sort')
                    obs=y[:,ti]
                    capture=ss@obs
                    check=performance.loc[performance.reference_model.isna()].query(
                        'model==@model and target==@target and metric=="captured_events" and record_type=="perturbation"').sort_values('index')
                    require(np.array_equal(check['index'],REPS) and np.array_equal(check.value,capture)
                            and obs[baseline].sum()==qc04['model_reference_checks'][model]['captures'][target], 'Observed capture baseline or perturbation mismatch')
                    overlap=(ss[::2]&ss[1::2]).sum(axis=1)
                    og=stability.query('model==@model and target==@target and metric=="independent_overlap"')
                    pairrows=og.query('record_type=="refit_pair"').sort_values('index')
                    pct=100*overlap.mean()/K
                    require(np.array_equal(pairrows.perturbation_a,REPS[::2]) and np.array_equal(pairrows.perturbation_b,REPS[1::2])
                            and np.array_equal(pairrows.intersection_n,overlap) and abs(og.query('record_type=="summary"')['mean'].item()-pct)<TOL
                            and round(pct,3)==OVERLAP_EXPECTED[model][ti], 'Original OPT04 list overlap mismatch')
                    ready[model,target]=dict(p=q,lists=ss,y=obs,baseline=baseline,baseline_capture=int(obs[baseline].sum()),
                                             capture=capture,pair_overlap_pct=pct)
                except (ValueError,KeyError,OSError) as e:
                    issues[f'{model}/{target}']=str(e)
    qc.update(cohort_n=N,communities=len(set(communities)),events=dict(zip(TARGETS,map(int,y.sum(axis=0)))),
              verified_model_target_cells=len(ready),verified_refit_lists=50*len(ready),
              verified_OPT04_pair_intersections=25*len(ready),verified_OPT04_original_lists=len(ready),
              original_overlap_pct={f'{m}/{t}':a['pair_overlap_pct'] for (m,t),a in ready.items()})
    return ids,ready,issues,qc,provenance,phase1


def distribution(x,mcse=False):
    x=np.asarray(x,dtype=float)
    x=x[np.isfinite(x)]
    n=len(x)
    if not n:
        return dict(n=0)
    p05,p25,median,p75,p95=np.quantile(x,[.05,.25,.5,.75,.95],method='linear')
    sd=x.std(ddof=1) if n>1 else np.nan
    return dict(n=n,mean=x.mean(),median=median,sd=sd,p05=p05,p25=p25,p75=p75,p95=p95,iqr=p75-p25,
                minimum=x.min(),maximum=x.max(),mcse_mean=sd/np.sqrt(n) if mcse else np.nan)


def summarize(meta,data,columns,mcse=False):
    return [dict(meta,record_type='summary',metric=col,**distribution([d[col] for d in data],mcse)) for col in columns]


def relationship(meta,data,x,y):
    a,b=(np.asarray([row[c] for row in data],dtype=float) for c in (x,y))
    good=np.isfinite(a)&np.isfinite(b)
    rho=spearmanr(a[good],b[good]).statistic if good.sum()>1 and np.ptp(a[good]) and np.ptp(b[good]) else np.nan
    return dict(meta,record_type='spearman',variable_x=x,variable_y=y,n=int(good.sum()),spearman_rho=rho)


def point_fields(model,target,asset):
    return dict(model=model,target=target,predictor_set='FULL',evaluation_n=N,capacity=K,observed_event_denominator=int(asset['y'].sum()))


LOSS = ('expected_loss_n','relative_expected_loss_pct','expected_recall_loss_pp')
EXPECTED_METRICS = (*LOSS,'expected_selected_events','reference_overlap_pct','replacements_n','observed_capture_diff_n')


def distance_metrics(meta,distance,near,summary_type):
    output=dict(meta,record_type=summary_type,**distribution(distance),boundary_n=int(near.sum()),
                boundary_pct=100*near.mean() if len(near) else np.nan)
    for suffix,pp in zip(('0_1','0_5','1_0'),DISTANCE_WINDOWS,strict=True):
        in_window=distance<=pp
        output[f'within_{suffix}_risk_pp_n']=int(in_window.sum())
        output[f'within_{suffix}_risk_pp_pct']=100*in_window.mean() if len(distance) else np.nan
    return output


def compare_with_risk(meta,ids,asset,risk,ev_draws):
    opt=top_mask(risk,ids)
    cutoff=float(risk[opt].min())
    boundary_pctile=100*rankdata(risk,method='average')/N
    near=(boundary_pctile>=85)&(boundary_pctile<=95)
    opt_n=float(risk[opt].sum()); total=float(risk.sum())
    obs=asset['y']; cap_ref=int(obs[opt].sum())
    require(opt_n>0 and total>0,'No positive reference capture or total risk')
    results,replace,distance_rows=[],[],[]
    distances=defaultdict(list); band_membership=defaultdict(list)
    for b in ev_draws:
        mask=asset['lists'][b-1]
        rem=opt&~mask; add=mask&~opt
        n=int(rem.sum()); added=int(add.sum())
        obs_earlier=int(obs[rem].sum()); obs_later=int(obs[add].sum())
        selected_n=float(risk[mask].sum()); loss_n=opt_n-selected_n
        added_risk=float(risk[add].sum()); removed_risk=float(risk[rem].sum())
        require(n==added and abs(loss_n-(removed_risk-added_risk))<TOL and loss_n>=-TOL, 'Invalid expected loss or replacement identities')
        if loss_n<0:
            loss_n=0.
        rel=100*loss_n/opt_n; event_cap=int(asset['capture'][b-1]); net=event_cap-cap_ref
        require(net==obs_later-obs_earlier,'Observed capture contrast and replaced events differ')
        base=dict(meta,draw=int(b))
        results.append(dict(base,record_type='draw',expected_optimal_events=opt_n,reference_expected_events_total=total,
                            expected_selected_events=selected_n,expected_loss_n=loss_n,relative_expected_loss_pct=rel,
                            expected_recall_loss_pp=100*loss_n/total,relative_expected_loss_exceeds_1pct=bool(rel>1),
                            reference_overlap_pct=100*(K-n)/K,replacements_n=n,observed_reference_capture_n=cap_ref,
                            observed_selected_capture_n=event_cap,observed_capture_diff_n=net,abs_observed_capture_diff_n=abs(net)))
        replace.append(dict(base,reference_threshold_risk_pct=100*cutoff,replacements_n=n,removed_risk_sum=removed_risk,
                            added_risk_sum=added_risk,reconstructed_loss_n=removed_risk-added_risk,
                            removed_mean_risk_pct=100*removed_risk/n if n else np.nan,
                            added_mean_risk_pct=100*added_risk/n if n else np.nan,
                            mean_replacement_gap_risk_pp=100*loss_n/n if n else np.nan,
                            expected_loss_per_slot=loss_n/n if n else np.nan,removed_events_n=obs_earlier,
                            added_events_n=obs_later,net_observed_events_n=net,
                            removed_in_rank_band_n=int((rem&near).sum()),added_in_rank_band_n=int((add&near).sum())))
        for kind,side in (('removed',rem),('added',add)):
            dist=100*np.abs(risk[side]-cutoff)
            distances[kind].append(dist); band_membership[kind].append(near[side])
            distance_rows.append(distance_metrics(dict(base,side=kind),dist,near[side],'draw_distances'))
    for kind in distances:
        distance_rows.append(distance_metrics(dict(meta,side=kind),np.concatenate(distances[kind]),
                                              np.concatenate(band_membership[kind]),'pooled_replacement_occurrences'))
    for x,z in [('replacements_n','expected_loss_n'),('reference_overlap_pct','expected_loss_n'),
                ('reference_overlap_pct','observed_capture_diff_n'),('reference_overlap_pct','abs_observed_capture_diff_n')]:
        distance_rows.append(relationship(meta,results,x,z))
    return results,replace,distance_rows


def observed(meta,asset):
    n_event=meta['observed_event_denominator']
    masks=asset['lists']; obs=asset['y']; cap=asset['capture']
    rows=[]
    for b,c in zip(REPS,cap,strict=True):
        intersect=int((masks[b-1]&asset['baseline']).sum())
        rows.append(dict(meta,record_type='draw',draw=int(b),observed_captured_n=int(c),observed_recall_pct=100*c/n_event,
                         observed_precision_pct=100*c/K,original_OPT03_capture_n=asset['baseline_capture'],
                         observed_capture_diff_from_OPT03_n=int(c)-asset['baseline_capture'],original_OPT03_overlap_pct=100*intersect/K))
    pairs=[]
    for pair,(a,b) in enumerate(zip(REPS[::2],REPS[1::2],strict=True),1):
        ix=masks[a-1]; iy=masks[b-1]; both=ix&iy; ii=ix&~iy; jj=iy&~ix
        ca,cb=int(cap[a-1]),int(cap[b-1]); delta=ca-cb; event_a=int(obs[ii].sum()); event_b=int(obs[jj].sum()); shared=int(obs[both].sum())
        require(ii.sum()==jj.sum() and delta==event_a-event_b and shared+event_a==ca and shared+event_b==cb,
                'Frozen refit pair and event replacement decomposition mismatch')
        pairs.append(dict(meta,record_type='refit_pair',pair=int(pair),draw_a=int(a),draw_b=int(b),
                          intersection_n=int(both.sum()),refit_overlap_pct=100*both.sum()/K,refit_replacements_n=int(ii.sum()),
                          captured_a_n=ca,captured_b_n=cb,net_capture_diff_n=delta,absolute_capture_diff_n=abs(delta),
                          capture_diff_pp=100*delta/n_event,absolute_capture_diff_pp=100*abs(delta)/n_event,
                          shared_event_n=shared,only_a_events_n=event_a,only_b_events_n=event_b,replaced_event_identities_n=event_a+event_b,
                          event_identity_overlap_pct=100*shared/(shared+event_a+event_b) if shared+event_a+event_b else np.nan,
                          equal_count_different_event_identities=bool(delta==0 and event_a+event_b>0),
                          meets_2pp_reference=bool(100*abs(delta)>=2*n_event)))
    return rows,pairs


PAIR_METRICS = ('refit_overlap_pct','refit_replacements_n','net_capture_diff_n','absolute_capture_diff_n','absolute_capture_diff_pp',
                'only_a_events_n','only_b_events_n','replaced_event_identities_n','event_identity_overlap_pct',
                'equal_count_different_event_identities','meets_2pp_reference')
OBS_METRICS = ('observed_captured_n','observed_recall_pct','observed_precision_pct','original_OPT03_overlap_pct')


def paired_delta(meta,rows_a,rows_b,columns,index_name):
    detailed=[]
    for a,b in zip(rows_a,rows_b,strict=True):
        require(a[index_name]==b[index_name],'Paired perturbation IDs or pair IDs differ')
        row=dict(meta,record_type='paired_detail',**{index_name:a[index_name]})
        if index_name=='pair':
            require((a['draw_a'],a['draw_b'])==(b['draw_a'],b['draw_b']),'Matched pair children differ')
            row.update(draw_a=a['draw_a'],draw_b=a['draw_b'])
        for col in columns:
            row[col]=float(a[col])-float(b[col])
        detailed.append(row)
    out=list(detailed)
    for col in columns:
        x=np.array([v[col] for v in detailed])
        finite=np.isfinite(x)
        w=x[finite]
        zero=np.abs(w)<=TOL
        out.append(dict(meta,record_type='paired_summary',metric=col,**distribution(w,True),
                        lower_n=int(((w<0)&~zero).sum()),equal_n=int(zero.sum()),higher_n=int(((w>0)&~zero).sum())))
    return out


def point_core(meta, expected, rep, boundary, obs, pairs):
    losses={k:distribution([z[k] for z in expected],True) for k in LOSS}
    c=distribution([z['observed_captured_n'] for z in obs])
    recall=distribution([z['observed_recall_pct'] for z in obs])
    p=distribution([z['absolute_capture_diff_n'] for z in pairs],True)
    tail=distribution([z['absolute_capture_diff_pp'] for z in pairs])
    near={z['side']:z for z in boundary if z['record_type']=='pooled_replacement_occurrences'}
    return dict(meta,record_type='core_summary',draws_expected=len(expected),draws_observed=len(obs),pairs_observed=len(pairs),
                refit_overlap_pct=np.mean([z['refit_overlap_pct'] for z in pairs]),
                mean_reference_overlap_pct=np.mean([z['reference_overlap_pct'] for z in expected]),
                mean_reference_replacements_n=np.mean([z['replacements_n'] for z in expected]),
                **{f'{key}_{stat}':d[stat] for key,d in losses.items() for stat in ('mean','mcse_mean','maximum')},
                relative_loss_exceeds_1pct_n=int(sum(z['relative_expected_loss_exceeds_1pct'] for z in expected)),
                relative_loss_exceeds_1pct_pct=100*np.mean([z['relative_expected_loss_exceeds_1pct'] for z in expected]),
                mean_observed_capture_n=c['mean'],sd_observed_capture_n=c['sd'],sd_observed_recall_pp=recall['sd'],
                minimum_observed_capture_n=c['minimum'],mean_absolute_refit_capture_diff_n=p['mean'],
                mean_absolute_refit_capture_diff_pp=tail['mean'],p95_absolute_refit_capture_diff_pp=tail['p95'],
                max_absolute_refit_capture_diff_n=p['maximum'],max_absolute_refit_capture_diff_pp=tail['maximum'],
                pair_meets_2pp_n=int(sum(z['meets_2pp_reference'] for z in pairs)),
                pair_meets_2pp_pct=100*np.mean([z['meets_2pp_reference'] for z in pairs]),
                mean_replaced_event_identities_n=np.mean([z['replaced_event_identities_n'] for z in pairs]),
                equal_count_different_event_ids_n=int(sum(z['equal_count_different_event_identities'] for z in pairs)),
                mean_replacement_risk_gap_pp=distribution([z['mean_replacement_gap_risk_pp'] for z in rep]).get('mean',np.nan),
                added_rank_band_pct=near['added']['boundary_pct'],removed_rank_band_pct=near['removed']['boundary_pct'],
                added_within_half_risk_pp_pct=near['added']['within_0_5_risk_pp_pct'],
                removed_within_half_risk_pp_pct=near['removed']['within_0_5_risk_pp_pct'])


def locate_M1_pair_stabilization(meta,risk,evaluation,b1,m1):
    percentile=100*rankdata(risk,method='average')/N
    near=(percentile>=85)&(percentile<=95)
    ev=set(evaluation)
    rows=[]
    for pair,(a,b) in enumerate(zip(REPS[::2],REPS[1::2],strict=True),1):
        if a not in ev or b not in ev:
            continue
        i,j=a-1,b-1
        b1_flip=b1[i]^b1[j]; m1_flip=m1[i]^m1[j]
        resolved=b1_flip&~m1_flip; added=m1_flip&~b1_flip
        resolved_near=int((resolved&near).sum()); added_near=int((added&near).sum())
        net=int(resolved.sum())-int(added.sum()); net_near=resolved_near-added_near
        require(net==int(b1_flip.sum())-int(m1_flip.sum()),'M1 stability location decomposition differs')
        rows.append(dict(meta,record_type='M1_flip_location_pair',pair=pair,draw_a=int(a),draw_b=int(b),
                         resolved_flip_n=int(resolved.sum()),introduced_flip_n=int(added.sum()),
                         resolved_flip_rank_band_n=resolved_near,introduced_flip_rank_band_n=added_near,
                         resolved_to_both_selected_n=int((resolved&m1[i]&m1[j]).sum()),
                         resolved_to_both_unselected_n=int((resolved&~m1[i]&~m1[j]).sum()),
                         net_resolved_flip_n=net,net_resolved_flip_rank_band_n=net_near,
                         net_resolved_flip_outside_band_n=net-net_near))
    if rows:
        keys=('resolved_flip_n','introduced_flip_n','resolved_flip_rank_band_n','introduced_flip_rank_band_n',
              'resolved_to_both_selected_n','resolved_to_both_unselected_n','net_resolved_flip_n',
              'net_resolved_flip_rank_band_n','net_resolved_flip_outside_band_n')
        total={k:sum(z[k] for z in rows) for k in keys}
        resolved=total['resolved_flip_n']; added=total['introduced_flip_n']
        rows.append(dict(meta,record_type='M1_flip_location_summary',n=len(rows),**total,
                         resolved_rank_band_pct=100*total['resolved_flip_rank_band_n']/resolved if resolved else np.nan,
                         introduced_rank_band_pct=100*total['introduced_flip_rank_band_n']/added if added else np.nan))
    return rows


def analyze(ids,assets,issues):
    tables={s:[] for s in ('EXPECTED_CAPTURE_LOSS','COMMON_REFERENCE_COMPARISONS','REPLACEMENT_DECOMPOSITION',
                            'BOUNDARY_ANALYSIS','OBSERVED_CAPTURE_VARIABILITY','REFIT_PAIR_COMPARISONS','MECHANISM_SYNTHESIS')}
    ev_lookup={}; pair_lookup={}; obs_lookup={}
    for (model,target),asset in assets.items():
        fields=point_fields(model,target,asset)
        obs,pairs=observed(fields,asset)
        obs_lookup[model,target]=obs; pair_lookup[model,target]=pairs
        tables['OBSERVED_CAPTURE_VARIABILITY'].extend(obs+summarize(fields,obs,OBS_METRICS,True))
        tables['REFIT_PAIR_COMPARISONS'].extend(pairs+summarize(fields,pairs,PAIR_METRICS,True))
        for k in ('absolute_capture_diff_pp','net_capture_diff_n','replaced_event_identities_n'):
            tables['BOUNDARY_ANALYSIS'].append(relationship(dict(fields,comparison_scope='independent_refit_pairs'),pairs,'refit_overlap_pct',k))
    for direction,(construct,evaluate) in DIRECTIONS.items():
        risks={k:a['p'][construct-1].mean(axis=0) for k,a in assets.items()}
        for target in TARGETS:
            if ('M1',target) in assets and ('B1',target) in assets:
                for ref,system in [('B0','B0_common'),('B1','B1_common_sensitivity')]:
                    if (ref,target) not in risks:
                        continue
                    meta=dict(point_fields('M1',target,assets['M1',target]),comparison_model='B1',reference_model=ref,
                              reference_system=system,direction=direction,comparison_scope='pairs_wholly_in_evaluation_half')
                    tables['BOUNDARY_ANALYSIS'].extend(locate_M1_pair_stabilization(
                        meta,risks[ref,target],evaluate,assets['B1',target]['lists'],assets['M1',target]['lists']))
        for (model,target),asset in assets.items():
            for system in SYSTEMS:
                ref={'model_specific':model,'B0_common':'B0','B1_common_sensitivity':'B1'}[system]
                if (ref,target) not in risks:
                    issues[f'{direction}/{system}/{model}/{target}']='Reference probability branch unavailable'
                    continue
                fields=dict(point_fields(model,target,asset),direction=direction,reference_system=system,reference_model=ref,
                            reference_draw_first=int(construct[0]),reference_draw_last=int(construct[-1]),
                            evaluation_draw_first=int(evaluate[0]),evaluation_draw_last=int(evaluate[-1]))
                rows,rep,boundary=compare_with_risk(fields,ids,asset,risks[ref,target],evaluate)
                ev_lookup[direction,system,model,target]=rows
                rates=summarize(fields,rows,EXPECTED_METRICS+('relative_expected_loss_exceeds_1pct',),True)
                for row in rates:
                    if row['metric']=='relative_expected_loss_exceeds_1pct':
                        row.update(exceedance_n=int(sum(r['relative_expected_loss_exceeds_1pct'] for r in rows)),
                                   exceedance_pct=100*row['mean'])
                tables['EXPECTED_CAPTURE_LOSS'].extend(rows+rates)
                for row in rep:
                    row['record_type']='draw'
                cols=('replacements_n','removed_mean_risk_pct','added_mean_risk_pct','mean_replacement_gap_risk_pp',
                      'removed_events_n','added_events_n','net_observed_events_n')
                tables['REPLACEMENT_DECOMPOSITION'].extend(rep+summarize(fields,rep,cols,True))
                tables['BOUNDARY_ANALYSIS'].extend(boundary)
                tables['MECHANISM_SYNTHESIS'].append(point_core(fields,rows,rep,boundary,obs_lookup[model,target],pair_lookup[model,target]))
    for model,ref in COMPARISONS:
        for target in TARGETS:
            if (model,target) not in assets or (ref,target) not in assets:
                continue
            fields=dict(point_fields(model,target,assets[model,target]),comparison_model=ref,contrast='model_minus_comparator')
            a,b=(obs_lookup[x,target] for x in (model,ref))
            pair_a,pair_b=(pair_lookup[x,target] for x in (model,ref))
            common_obs=paired_delta(fields,a,b,('observed_captured_n','observed_recall_pct','observed_precision_pct'),'draw')
            tables['OBSERVED_CAPTURE_VARIABILITY'].extend(common_obs)
            pp=paired_delta(fields,pair_a,pair_b,('refit_overlap_pct','absolute_capture_diff_n','absolute_capture_diff_pp',
                                                 'replaced_event_identities_n','meets_2pp_reference'),'pair')
            tables['REFIT_PAIR_COMPARISONS'].extend(pp)
            for s in (common_obs,pp):
                for z in s:
                    if z['record_type']=='paired_summary':
                        tables['MECHANISM_SYNTHESIS'].append(dict(z,record_type='actual_full_draws_paired' if s is common_obs else 'actual_refit_pairs_paired'))
            aa,bb=([z['observed_captured_n'] for z in x] for x in (a,b))
            aa_rank,bb_rank=([z['observed_recall_pct'] for z in x] for x in (a,b))
            tables['MECHANISM_SYNTHESIS'].append(dict(fields,record_type='actual_dispersion_comparison',n=len(aa),
                    sd_observed_capture_n=np.std(aa,ddof=1)-np.std(bb,ddof=1),
                    sd_observed_recall_pp=np.std(aa_rank,ddof=1)-np.std(bb_rank,ddof=1),
                    minimum_observed_capture_n=min(aa)-min(bb),
                    max_absolute_refit_capture_diff_n=max(z['absolute_capture_diff_n'] for z in pair_a)-max(z['absolute_capture_diff_n'] for z in pair_b),
                    max_absolute_refit_capture_diff_pp=max(z['absolute_capture_diff_pp'] for z in pair_a)-max(z['absolute_capture_diff_pp'] for z in pair_b)))
            for direction in DIRECTIONS:
                for system in SYSTEMS:
                    u=ev_lookup.get((direction,system,model,target)); v=ev_lookup.get((direction,system,ref,target))
                    if u is None or v is None:
                        continue
                    info=dict(fields,direction=direction,reference_system=system,
                              reference_model=u[0]['reference_model'],comparator_reference_model=v[0]['reference_model'])
                    s=paired_delta(info,u,v,(*LOSS,'reference_overlap_pct','replacements_n','relative_expected_loss_exceeds_1pct',
                                             'observed_selected_capture_n'),'draw')
                    if system!='model_specific':
                        tables['COMMON_REFERENCE_COMPARISONS'].extend(s)
                    for z in s:
                        if z['record_type']=='paired_summary':
                            tables['MECHANISM_SYNTHESIS'].append(dict(z,record_type='expected_paired'))
    return tables


def main(out):
    started=datetime.now().astimezone()
    out.mkdir(parents=True,exist_ok=True)
    ids,assets,issues,qc,sources,phase1=validated_inputs()
    tables=analyze(ids,assets,issues)
    hashes={}
    for name,rows in tables.items():
        path=out/f'OPT08_{name}.csv'
        pd.DataFrame(rows).to_csv(path,index=False)
        hashes[path.name]=sha(path)
    record=dict(status='COMPLETE' if not issues else 'PARTIAL_ASSET_OR_METHOD_LIMIT',role='EXECUTOR',evidence='CANDIDATE_EXPLORATORY',
                created_at=started.isoformat(),finished_at=datetime.now().astimezone().isoformat(),
                prediction_model_fits=0,additional_training_draws=0,additional_patient_resamples=0,
                original_study='CHARLS FULL common-pair OOF, two original community-grouped five-fold repeats',
                capacity=K,outcomes_counts={'00':4512,'01':189,'10':524,'11':78},
                directions={n:dict(reference=ref.tolist(),evaluation=ev.tolist()) for n,(ref,ev) in DIRECTIONS.items()},
                reference_systems=SYSTEMS,boundary_rank_percentile_inclusive=[85,95],
                boundary_risk_distance_windows_pp=DISTANCE_WINDOWS,loss_roundoff_tolerance_events=TOL,
                expected_relative_loss_threshold_pct_strictly_greater_than=1,observed_pair_absolute_recall_threshold_pp_at_least=2,
                observed_integer_event_thresholds={'M':13,'R':6},paired_draws=list(map(list,zip(REPS[::2].tolist(),REPS[1::2].tolist()))),
                mcse='Sample SD divided by sqrt(evaluation draws or disjoint refit pairs); paired comparisons use within-draw/pair differences',
                empirical_quantiles='Linear interpolation; all scales are conditional on the fixed cohort and draw mechanism',
                summaries='Boundary pooled summaries count replacement occurrences; M1 flip localization uses only the 12 original '
                          'pairs wholly within each evaluation half to keep both lists out of its reference half',
                original_source_sha256=phase1,frozen_input_sha256=sources,verified=qc,issues=issues,
                aggregate_sha256=hashes,script_sha256=sha(__file__),python=platform.python_version(),platform=platform.platform(),
                packages={s:version(s) for s in ('numpy','pandas','scipy','pyarrow','scikit-learn','statsmodels')})
    (out/'OPT08_RUN_RECORD.json').write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=record['status'],issues=issues,result_rows={k:len(v) for k,v in tables.items()}),ensure_ascii=False))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,default=HERE)
    main(cli.parse_args().output.resolve())
