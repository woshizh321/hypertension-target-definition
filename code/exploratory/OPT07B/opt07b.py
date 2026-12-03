"""OPT07B fixed ridge and frozen comparators, with no hyperparameter search.

Run from any directory with python3 /.../OPT07B/opt07b.py. All ranking and
bootstrap rules are fixed here before fitting. The recognition-boundary band
is ceil(0.025*n) positions on either side of the A cutoff in each list's pool.
Ranking and selection functions consume scores and native IDs, not outcomes.
"""
import argparse
from datetime import datetime
from importlib.metadata import version
import json
import platform
from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

CODE_HERE = Path(__file__).resolve().parent
import sys as _runtime_sys
_runtime_sys.path.insert(0, str(CODE_HERE.parent))
from private_workspace import workspace

HERE = workspace() / "PHASEIII" / CODE_HERE.name
OPT07 = HERE.parent / 'OPT07'
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE_HERE.parent / "OPT07"))
import opt07 as old

core, sha, require = old.core, old.sha, old.require
STATES = old.STATES
LABELS = dict(old.LABELS, G='direct_gap_ridge')
REFERENCES = ('A','D','E','F','C')
MAIN_METRICS = {'A': ('recall_gap_pct','AUROC','AP'),
                **{m: ('recall_gap_pct','Brier','log_loss') for m in ('D','E','F')}}
SCORE_TOL = 1e-12
RAW_PROB_EPS = 1e-9


def read_json(path):
    return json.loads(path.read_text())


def check_file(path, digest):
    require(sha(path)==digest, f'Frozen file digest mismatch: {path.name}')
    return path


def protected_archive(stage, record, name):
    return check_file(stage/'restricted'/name, record['restricted_sha256'][name])


def save_npz(path, **fields):
    np.savez_compressed(path, **fields)
    path.chmod(0o600)


def validate_parameter_identity(g, b0=None):
    model = g.named_steps['model']
    require(model.C==1 and model.penalty=='l2' and model.solver=='lbfgs'
            and model.tol==1e-4 and model.max_iter==3000 and model.random_state==20261002
            and model.class_weight is None and model.fit_intercept, 'Original ridge specification changed')
    if b0 is not None:
        require(model.get_params()==b0.named_steps['model'].get_params(), 'Model arguments differ from frozen B0')


def fit_gap(template, block, x, y, info):
    require(np.isin(y,[0,1]).all() and 0<y.sum()<len(y), 'Invalid binary training target')
    model = template(block)
    validate_parameter_identity(model)
    with warnings.catch_warnings(record=True) as caught:
        warnings.filterwarnings('ignore',category=FutureWarning)
        warnings.simplefilter('always',category=ConvergenceWarning)
        model.fit(x,y)
    step=model.named_steps['model']
    require(np.array_equal(step.classes_,[0,1]) and max(step.n_iter_)<3000
            and not any(issubclass(w.category,ConvergenceWarning) for w in caught),
            f'G did not converge or class ordering changed: {info}')
    return model,dict(info,n_train=len(y),gap_train_events=int(y.sum()),iterations=int(max(step.n_iter_)),converged=True)


def feature_coefficients(model):
    names=['INTERCEPT',*model.named_steps['preprocess'].get_feature_names_out()]
    step=model.named_steps['model']
    return names,np.r_[step.intercept_[0],step.coef_[0]]


def external_feature_data(ds, old_record, early05):
    verified={}
    x,ids,y,b0,_,groups,reason,_=old.external_input(ds,verified)
    require(groups is not None,f'No verified external design: {reason}')
    require(verified==old_record['source_sha256'][ds+'_external_files']
            and all(early05['source_sha256'].get(k)==v for k,v in verified.items()), 'Native external lineage differs')
    return x,ids,y,b0,groups


def load_cohort(ds,block,ids,y,old_record,early06):
    old.outcomes(ds,y)
    ident=ds+'_'+block
    saved=protected_archive(OPT07,old_record,ident+'_frozen_scores_and_lists.npz')
    with np.load(saved) as z:
        require(np.array_equal(z['id'],ids) and np.array_equal(z['M1'],y[:,0])
                and np.array_equal(z['R1'],y[:,1]) and len(np.unique(ids))==len(ids),
                f'OPT07 participant row identity changed: {ident}')
        folds=z['original_outer_fold'] if ds=='CHARLS' else None
        all_arrays={k:z[k] for k in z.files if k.startswith(('score_repeat_','selected_rows_'))}
    path=old.checked_asset(old.OPT06B,early06,f'{ident if ds=="CHARLS" else ds}_actual_joint_predictions.npz')
    joint={}
    with np.load(path) as z:
        require(np.array_equal(z['id'],ids) and np.array_equal(z['M1'],y[:,0])
                and np.array_equal(z['R1'],y[:,1]) and np.array_equal(z['states'],STATES),f'J2 native join failed: {ident}')
        if folds is not None:
            require(np.array_equal(z['original_outer_fold'],folds),'J2 and OPT07 fold identity differs')
        for r in ((0,1,2) if ds=='CHARLS' else (0,)):
            p=z[f'J2_repeat_{r}' if ds=='CHARLS' else 'J2']
            margin=z['B0_original_margin'][r] if ds=='CHARLS' else z['B0_original_margin']
            old.legal_prob(p,margin)
            require(np.array_equal(p[:,2],all_arrays[f'score_repeat_{r}_F'])
                    and np.array_equal(all_arrays[f'score_repeat_{r}_A'],margin[:,0]), 'J2/OPT07 score alignment failed')
            joint[r]=p[:,3]
    return dict(cohort=ds,block=block,ids=ids,y=y,folds=folds,old=all_arrays,p11=joint,
                input_sha256={str(saved.relative_to(old.ROOT)):sha(saved),str(path.relative_to(old.ROOT)):sha(path)})


def train(s, x, y_gap, communities, template, final_base):
    ids,outer,block=s['ids'],s['folds'],s['block']
    p=np.full((3,len(x)),np.nan)
    fits=[]
    fold_fits=[]
    for r in (1,2):
        hit=np.zeros(len(x),dtype=int)
        for f in range(1,6):
            te=np.flatnonzero(outer[r-1]==f)
            tr=np.flatnonzero(outer[r-1]!=f)
            require(len(te)>0 and not (set(communities[tr])&set(communities[te]))
                    and not (set(ids[tr])&set(ids[te])), 'Held-out person or community leakage')
            model,fit=fit_gap(template,block,x.iloc[tr],y_gap[tr],dict(block=block,repeat=r,fold=f,n_held_out=len(te),stage='outer'))
            p[r,te]=model.predict_proba(x.iloc[te])[:,1]
            hit[te]+=1
            fits.append(fit)
            fold_fits.append((r,f,te,model))
        require((hit==1).all(), 'Incomplete OOF coverage')
    p[0]=.5*(p[1]+p[2])
    old.legal_prob(p)
    final=None
    if final_base:
        final,fit=fit_gap(template,block,x,y_gap,dict(block=block,repeat=0,fold=0,n_held_out=0,stage='external_development'))
        fits.append(fit)
    return p,fold_fits,final,fits


def set_selection(cohort,ids,folds,frozen,p_g):
    n=len(ids)
    notes={}
    main_view='mean_OOF' if cohort=='CHARLS' else 'external_frozen'
    notes[main_view,0]=[(np.arange(n),(n+9)//10)]
    if folds is not None:
        for r in (1,2):
            notes['within_fold_repeat',r]=old.validation_partition(folds,r-1)
    for (view,r),parts in notes.items():
        require(sum(k for _,k in parts)==old.CAPACITY[cohort], 'Wrong frozen capacity')
        archived={m:frozen[f'selected_rows_{view}_{r}_{m}'] for m in old.ORDER}
        if view=='mean_OOF':
            archived[old.SENSITIVITY]=frozen[f'selected_rows_{view}_{r}_{old.SENSITIVITY}']
        scores={m:frozen[f'score_repeat_{r}_{m}'] for m in archived}
        scores['G']=p_g[r]
        lists={m:np.concatenate([ix[old.selected(score[ix],ids[ix],int(k),ix)] for ix,k in parts]) for m,score in scores.items()}
        require(all(np.array_equal(lists[k],m) for k,m in archived.items()), 'Frozen OPT07 ordered list mismatch')
        require(all(len(np.unique(z))==old.CAPACITY[cohort] for z in lists.values()), 'Invalid current ordered list size')
        notes[view,r]=dict(parts=parts,scores=scores,lists=lists)
    return notes


def recover_fold_coefficients(s,x,fold_fits):
    """Decode the frozen A logits in G's fold preprocessing coordinates.

    Linear algebra only, using no outcomes. Report uniquely identified A
    columns; constant or collinear held-out columns need not be recoverable.
    """
    rows=[]
    for r,f,ix,model in fold_fits:
        pre=model.named_steps['preprocess'].transform(x.iloc[ix])
        design=np.column_stack((np.ones(len(ix)),pre))
        score=s['old'][f'score_repeat_{r}_A'][ix]
        require(((score>0)&(score<1)).all(),'Archived logit unusable')
        z=logit(score)
        u,d,v=np.linalg.svd(design,full_matrices=False)
        rank=int((d>max(design.shape)*np.finfo(float).eps*d[0]).sum())
        a=v[:rank].T @ ((u[:,:rank].T @ z)/d[:rank])
        residual=float(np.max(np.abs(design@a-z)))
        require(residual<1e-10, 'Frozen A logits disagree with the G preprocessing coordinates')
        unique=np.linalg.norm(v[rank:],axis=0)<1e-10
        names,g=feature_coefficients(model)
        for j,name in enumerate(names):
            rows.append(dict(analysis='coefficient',cohort='CHARLS',predictor_set=s['block'],view='held_out_fold',
                             repeat=r,fold=f,n=len(ix),feature=name,coefficient_A=a[j] if unique[j] else np.nan,
                             coefficient_G=g[j],coefficient_G_minus_A=g[j]-a[j] if unique[j] else np.nan,
                             A_identifiable=bool(unique[j]),A_logit_max_abs_residual=residual,
                             coefficient_source='A_frozen_logit_identity_G_training_fold',design_rank=rank,
                             design_columns=design.shape[1]))
    return rows


def final_base_coefficients(x,final,record):
    manifest=pd.read_csv(core.PROD/'10_manifests/PROD01_OUTPUT_SHA256_MANIFEST.csv')
    hashes=manifest.set_index(manifest.columns[0]).sha256
    name='03_aim3/PROD01_CHARLS_FROZEN_MODELS.joblib'
    check_file(core.PROD/name,hashes[name])
    a=joblib.load(core.PROD/name)['BASE']['M']
    validate_parameter_identity(final,a)
    fingerprint='03_aim3/PROD01_AIM3_STANDARDIZED_COEFFICIENTS.csv'
    check_file(core.PROD/fingerprint,hashes[fingerprint])
    tab=pd.read_csv(core.PROD/fingerprint).query("block=='BASE' and target=='M'").set_index('feature')
    na,ca=feature_coefficients(a)
    ng,cg=feature_coefficients(final)
    require(na==ng and np.array_equal(a.named_steps['preprocess'].transform(x),final.named_steps['preprocess'].transform(x))
            and np.max(np.abs(tab.loc[na,'coefficient']-ca))<1e-12, 'A/G final preprocessing or model coefficients differ in lineage')
    record.update({n:hashes[n] for n in (name,fingerprint)})
    rows=[dict(analysis='coefficient',cohort='CHARLS',predictor_set='BASE',view='final_development',repeat=0,
               fold=0,n=len(x),feature=name,coefficient_A=coef_a,coefficient_G=coef_g,coefficient_G_minus_A=coef_g-coef_a,
               A_identifiable=True,coefficient_source='A_and_G_frozen_CHARLS_full_BASE_pipelines')
          for name,coef_a,coef_g in zip(na,ca,cg,strict=True)]
    return rows,a


def subset_metadata(s,view,r):
    n=len(s['ids'])
    y=s['y']
    return dict(cohort=s['cohort'],predictor_set=s['block'],view=view,repeat=r,fold=0,n=n,
                capacity=(n+9)//10,horizon_approx_years=2 if s['cohort']=='CHARLS' else 4,
                gap_events=int(((y@[2,1])==2).sum()),M_events=int(y[:,0].sum()),R_events=int(y[:,1].sum()))


def replacement(meta,state,lists):
    a,g=lists['A'],lists['G']
    strata={
        'shared':np.intersect1d(a,g,assume_unique=True),
        'A_only':np.setdiff1d(a,g,assume_unique=True),
        'G_only':np.setdiff1d(g,a,assume_unique=True),
    }
    rows=[]
    counts={key:np.bincount(state[ix],minlength=4) for key,ix in strata.items()}
    delta=counts['G_only']-counts['A_only']
    total_delta=np.bincount(state[g],minlength=4)-np.bincount(state[a],minlength=4)
    require(np.array_equal(delta,total_delta) and delta[2]==(delta[2]+delta[3])-delta[3],
            'Gap capture decomposition mismatch')
    for key,c in counts.items():
        rows.append(dict(meta,part=key,part_n=int(c.sum()),**{f'state_{t}_n':int(v) for t,v in zip(STATES,c)},
                         **{f'state_{t}_pct':100*v/c.sum() if c.sum() else np.nan for t,v in zip(STATES,c)},
                         M_n=int(c[2]+c[3]),R_n=int(c[1]+c[3]),gap_n=int(c[2]),both_positive_n=int(c[3])))
    rows.append(dict(meta,part='G_minus_A',part_n=0,**{f'state_{t}_n':int(v) for t,v in zip(STATES,delta)},
                     M_n=int(delta[2]+delta[3]),R_n=int(delta[1]+delta[3]),gap_n=int(delta[2]),both_positive_n=int(delta[3])))
    return rows,strata


def rank_relationship(meta,s,note,strata):
    a,g=note['scores']['A'],note['scores']['G']
    risk_a=np.empty(len(a)); risk_g=np.empty(len(a)); boundary=[]
    for ix,k in note['parts']:
        risk_a[ix]=rankdata(a[ix],method='average')/len(ix)
        risk_g[ix]=rankdata(g[ix],method='average')/len(ix)
        order=old.selected(a[ix],s['ids'][ix],len(ix),ix)
        h=(len(ix)+39)//40
        boundary.append(ix[order[max(0,k-h):min(len(ix),k+h)]])
    rank_gain=100*(risk_g-risk_a)
    p11=s['p11'][meta['repeat']]
    require((a>0).all() and (p11>=0).all() and ((p11-a)<=SCORE_TOL).all(), 'J2 conditional probability invalid')
    cond=p11/a
    regions={'all':np.arange(len(a)),'A_cutoff_band':np.concatenate(boundary),**strata}
    n_shared=len(strata['shared'])
    rows=[]
    for region,ix in regions.items():
        if not len(ix):
            continue
        a_rank,g_rank,gain,implied=risk_a[ix],risk_g[ix],rank_gain[ix],cond[ix]
        qq=np.quantile(implied,[0,.05,.25,.5,.75,.95,1])
        row=dict(meta,analysis='ranks_and_implied_recognition',region=region,region_n=len(ix),
                 spearman_G_vs_A=spearmanr(g_rank,a_rank).statistic,
                 spearman_implied_recognition_vs_A_rank=spearmanr(implied,a_rank).statistic,
                 spearman_implied_recognition_vs_rank_gain=spearmanr(implied,gain).statistic,
                 conditional_recognition_mean=float(implied.mean()),conditional_recognition_sd=float(implied.std(ddof=1)),
                 mean_A_priority_percentile=100*a_rank.mean(),mean_G_priority_percentile=100*g_rank.mean(),
                 mean_G_minus_A_priority_percentile=gain.mean(),
                 **{f'conditional_recognition_{key}':val for key,val in zip(['min','p05','p25','p50','p75','p95','max'],qq)})
        if region=='all':
            k=meta['capacity']
            row.update(top_k_overlap_n=n_shared,top_k_overlap_pct=100*n_shared/k,
                       top_k_jaccard=n_shared/(2*k-n_shared),top_k_replacements=k-n_shared)
        rows.append(row)
    return rows


def rank_binary_metrics(pos,neg):
    """Rank metrics from counts at each distinct score in ascending order."""
    cum_neg=neg.cumsum()
    auc=np.dot(pos,cum_neg-.5*neg)/(pos.sum()*neg.sum())
    true_pos=pos[::-1].cumsum()
    count=(pos+neg)[::-1].cumsum()
    precision=np.divide(true_pos,count,out=np.zeros(count.shape,dtype=float),where=count>0)
    ap=np.dot(precision,pos[::-1])/pos.sum()
    return auc,ap


def external_bootstrap_inputs(s,old_record,early05,early06):
    ds=s['cohort']
    # OPT07 saved paired results and retained a verified pointer to the exact
    # OPT06B participant multiplicities. Read and replay that same authority.
    file=protected_archive(OPT07,old_record,ds+'_paired_bootstrap.npz')
    historical=old_record['external_paired_bootstrap'][ds+'/BASE']
    w,verified=old.weights_from_history(s,early05,early06)
    require(verified['source']==historical['source']=='OPT06B_exact_multiplicities_reverified'
            and verified['source_sha256']==historical['source_sha256'] and verified['entropy']==historical['entropy'],
            'OPT07 exact paired bootstrap authority differs')
    with np.load(file) as data:
        require(np.array_equal(data['replicate'],np.arange(1,len(w)+1)), 'OPT07 replicate ID mismatch')
        history={k:data[k] for k in ('recall_gap_pct','draw_stats','strategies')}
    verified['OPT07_paired_archive_sha256']=sha(file)
    return w,history,verified


def bootstrap(s,note,w,history):
    ids,y=s['ids'],s['y']
    gap=(y@[2,1])==2
    score=note['scores']
    labels=list((*old.ORDER,'G'))
    keys=[(m,'recall_gap_pct') for m in labels]
    keys+=[(m,v) for m in ('A','G') for v in ('AUROC','AP')]
    keys+=[(m,v) for m in ('D','E','F','G') for v in ('Brier','log_loss')]
    index={key:j for j,key in enumerate(keys)}
    values=np.full((len(w),len(keys)),np.nan)
    loss_parts={}
    for m in ('D','E','F','G'):
        p=np.clip(score[m],RAW_PROB_EPS,1-RAW_PROB_EPS)
        loss_parts[m]=((p-gap)**2,-np.where(gap,np.log(p),np.log1p(-p)))
    ranking={m:np.unique(score[m],return_inverse=True)[1] for m in ('A','G')}
    stats=np.empty((len(w),5),dtype=int)
    max_old_error=0.
    sklearn_error=0.
    for b,weight in enumerate(w):
        ix=np.repeat(np.arange(len(ids)),weight.astype(int))
        k=(len(ix)+9)//10
        sample={m:v[ix] for m,v in score.items() if m!='C'}
        sample=old.scoring(sample) | {'G':sample['G']}
        lists={m:old.selected(sample[m],ids[ix],k,ix) for m in labels}
        n_gap=int(gap[ix].sum())
        stats[b]=len(ix),k,*y[ix].sum(axis=0),n_gap
        if n_gap:
            for m in labels:
                values[b,index[m,'recall_gap_pct']]=100*float(gap[ix[lists[m]]].sum())/n_gap
            max_old_error=max(max_old_error,float(np.max(np.abs(values[b,:6]-history['recall_gap_pct'][b]))))
        if 0<n_gap<len(ix):
            for m,inv in ranking.items():
                total=np.bincount(inv,weights=weight)
                pos=np.bincount(inv,weights=weight*gap)
                auc,ap=rank_binary_metrics(pos,total-pos)
                values[b,index[m,'AUROC']]=auc
                values[b,index[m,'AP']]=ap
                if b in {0,len(w)//2,len(w)-1}:
                    alt=[roc_auc_score(gap[ix],score[m][ix]),average_precision_score(gap[ix],score[m][ix])]
                    sklearn_error=max(sklearn_error,float(np.max(np.abs(np.array(alt)-[auc,ap]))))
        for m,(brier,logloss) in loss_parts.items():
            values[b,index[m,'Brier']]=np.dot(weight,brier)/len(ix)
            values[b,index[m,'log_loss']]=np.dot(weight,logloss)/len(ix)
    require(np.array_equal(stats,history['draw_stats']) and tuple(history['strategies'])==old.ORDER
            and max_old_error<SCORE_TOL and sklearn_error<SCORE_TOL,'Failed prior OPT07 or independent draw metric checks')
    info=dict(old_A_to_F_capture_max_abs_difference_pp=max_old_error,
              sklearn_rank_metric_check_max_abs_difference=sklearn_error,attempted=len(w),
              zero_gap=int((stats[:,4]==0).sum()),single_class_gap=int(((stats[:,4]==0)|(stats[:,4]==stats[:,0])).sum()),
              min_draw_n=int(stats[:,0].min()),max_draw_n=int(stats[:,0].max()))
    return keys,values,stats,info


def predictions(meta,y,score,strategy):
    gap=((y@[2,1])==2).astype(int)
    if strategy in ('A','B','C'):
        metrics=dict(AUROC=roc_auc_score(gap,score),AP=average_precision_score(gap,score))
    else:
        metrics=core.marginal_metrics(gap,score)
        metrics.pop('observed_event_proportion')
    return dict(meta,strategy=strategy,score_semantics='gap_rank_only' if strategy in ('A','B','C') else 'gap_probability',
                observed_gap_proportion=gap.mean(),**metrics)


def paired(meta,capture,perf,draw):
    c={z['strategy']:z for z in capture}
    p={z['strategy']:z for z in perf}
    result=[]
    for ref in REFERENCES:
        metrics=MAIN_METRICS.get(ref,('recall_gap_pct',))
        for metric in metrics:
            rows=c if metric=='recall_gap_pct' else p
            if 'G' not in rows or ref not in rows:
                continue
            row=dict(meta,strategy='G',reference=ref,comparison_role='primary' if ref=='A' and metric=='recall_gap_pct' else 'secondary',
                     metric=metric,units='percentage_points' if metric=='recall_gap_pct' else 'metric_units',
                     estimate_G=rows['G'][metric],estimate_reference=rows[ref][metric],
                     difference_G_minus_reference=rows['G'][metric]-rows[ref][metric])
            if metric=='recall_gap_pct':
                a,g=c[ref]['gap_captured'],c['G']['gap_captured']
                row.update(gap_events_G=g,gap_events_reference=a,gap_events_difference=g-a,
                           relative_gap_difference_pct=100*(g-a)/a if a else np.nan,
                           difference_G_minus_reference=100*(g-a)/meta['gap_events'])
            if draw is not None and ref in MAIN_METRICS:
                keys,values,_,_=draw
                v=values[:,keys.index(('G',metric))]-values[:,keys.index((ref,metric))]
                good=v[np.isfinite(v)]
                lo,hi=np.quantile(good,[.025,.975],method='linear') if len(good) else (np.nan,np.nan)
                row.update(conditional_ci95_low=lo,conditional_ci95_high=hi,bootstrap_valid=len(good),
                           bootstrap_invalid=len(v)-len(good))
            result.append(row)
    return result


def capture_row(meta,state,lists,strategy):
    ix=lists[strategy]
    base=lists['A']
    k=len(base)
    overlap=len(np.intersect1d(ix,base,assume_unique=True))
    counts=np.bincount(state[ix],minlength=4)
    g=int(counts[2]); m=g+int(counts[3]); r=int(counts[1]+counts[3])
    a_gap=int((state[base]==2).sum())
    return dict(meta,strategy=strategy,strategy_label=LABELS[strategy],gap_captured=g,
                recall_gap_pct=100*g/meta['gap_events'],precision_gap_pct=100*g/k,gap_events_per_100_selected=100*g/k,
                gap_event_delta_vs_A=g-a_gap,recall_gap_pp_delta_vs_A=100*(g-a_gap)/meta['gap_events'],
                relative_gap_capture_delta_vs_A_pct=100*(g-a_gap)/a_gap if a_gap else np.nan,
                M_captured=m,R_captured=r,M_recall_pct=100*m/meta['M_events'],R_recall_pct=100*r/meta['R_events'],
                M_pos_R_pos_captured=int(counts[3]),replacements_vs_A=k-overlap,overlap_vs_A_n=overlap,
                overlap_vs_A_pct=100*overlap/k,jaccard_vs_A=overlap/(2*k-overlap),
                **{f'state_{t}_captured':int(x) for t,x in zip(STATES,counts)})


def source_tables(record):
    result={}
    for nm in ('STRATEGY_COMPARISON','GAP_RISK_PERFORMANCE'):
        name=f'OPT07_{nm}.csv'
        result[nm]=pd.read_csv(check_file(OPT07/name,record['aggregate_sha256'][name]))
    return result


def select_history(frame,meta):
    return frame.loc[frame.cohort.eq(meta['cohort']) & frame.predictor_set.eq(meta['predictor_set'])
                     & frame.view.eq(meta['view']) & frame.repeat.eq(meta['repeat']) & frame.fold.eq(meta['fold'])]


def save_local(s,notes,private):
    prefix=f"{s['cohort']}_{s['block']}"
    path=private/f'{prefix}_G_predictions_and_lists.npz'
    payload=dict(id=s['ids'].astype(str),M1=s['y'][:,0],R1=s['y'][:,1],p_G=s['G'])
    if s['folds'] is not None:
        payload['original_outer_fold']=s['folds']
    for (view,r),note in notes.items():
        for m in ('A','G'):
            payload[f'selected_rows_{view}_{r}_{m}']=note['lists'][m]
    save_npz(path,**payload)
    return path


def evaluate(scopes, notes, histories, locks, private):
    old07,early05,early06=locks
    tables={name:[] for name in ('PREDICTION_PERFORMANCE','FIXED_CAPACITY_CAPTURE','PAIRED_COMPARISONS',
                                 'SELECTION_REPLACEMENT','MECHANISM_ANALYSIS')}
    draw_record,restricted={},{}
    for s,setups in zip(scopes,notes,strict=True):
        ds=s['cohort']; y=s['y']; state=y@[2,1]
        file=save_local(s,setups,private)
        restricted[file.name]=sha(file)
        draw=None
        if ds!='CHARLS':
            w,historical,source=external_bootstrap_inputs(s,old07,early05,early06)
            draw=bootstrap(s,setups['external_frozen',0],w,historical)
            keys,values,stats,qc=draw
            filename=f'{ds}_paired_gap_bootstrap.npz'
            save_npz(private/filename,replicate=np.arange(1,len(w)+1),strategies=[m for m,_ in keys],
                     metrics=[m for _,m in keys],values=values,draw_stats=stats,
                     draw_stat_fields=['n','capacity','M_events','R_events','gap_events'])
            restricted[filename]=sha(private/filename)
            draw_record[ds]=dict(source,**qc)
        for (view,r),note in setups.items():
            fields=subset_metadata(s,view,r)
            c=[capture_row(fields,state,note['lists'],m) for m in note['lists']]
            prior=select_history(histories['STRATEGY_COMPARISON'],fields).set_index('strategy')
            require(set(prior.index)==set(note['lists'])-{'G'}, 'Prior strategy output coverage differs')
            for row in c:
                m=row['strategy']
                if m!='G':
                    require(all(row[field]==prior.loc[m,field] for field in ('n','capacity','gap_events','gap_captured',
                                 'M_captured','R_captured','M_pos_R_pos_captured','overlap_vs_A_n')),
                            f'Prior frozen capture differed: {ds}/{s["block"]}/{view}/{r}/{m}')
            tables['FIXED_CAPACITY_CAPTURE'].extend(c)
            rep,strata=replacement(fields,state,note['lists'])
            tables['SELECTION_REPLACEMENT'].extend(rep)
            tables['MECHANISM_ANALYSIS'].extend(rank_relationship(fields,s,note,strata))
            if r==0:
                original=select_history(histories['GAP_RISK_PERFORMANCE'],fields)
                require(set(original.strategy)==set(note['scores'])-{'G'}, 'Missing frozen full point performance')
                p=original.to_dict('records')+[predictions(fields,y,note['scores']['G'],'G')]
                tables['PREDICTION_PERFORMANCE'].extend(p)
                tables['PAIRED_COMPARISONS'].extend(paired(fields,c,p,draw))
            else:
                tables['PAIRED_COMPARISONS'].extend(paired(fields,c,[],None))
                for fold,(ix,k) in enumerate(note['parts'],1):
                    fields_fold=dict(fields,view='held_out_fold',fold=fold,n=len(ix),capacity=int(k),
                                     gap_events=int((state[ix]==2).sum()),M_events=int(y[ix,0].sum()),R_events=int(y[ix,1].sum()))
                    original=select_history(histories['GAP_RISK_PERFORMANCE'],fields_fold)
                    require(set(original.strategy)==set(old.ORDER), 'Missing historical held-out performance')
                    tables['PREDICTION_PERFORMANCE'].extend(original.to_dict('records'))
                    tables['PREDICTION_PERFORMANCE'].append(predictions(fields_fold,y[ix],note['scores']['G'][ix],'G'))
    return tables,draw_record,restricted


def run(out):
    started=datetime.now().astimezone()
    private=out/'restricted'
    private.mkdir(parents=True,exist_ok=True,mode=0o700)
    private.chmod(0o700)
    paths=(OPT07/'OPT07_RUN_RECORD.json',old.OPT05/'OPT05_RUN_RECORD.json',old.OPT06B/'OPT06B_RUN_RECORD.json')
    locks=[read_json(path) for path in paths]
    record,early05,early06=locks
    require(record['status']=='COMPLETE' and not record['issues'] and record['bootstrap_requested']==2000,
            'OPT07 verified dependencies were incomplete')
    for path in (OPT07/'opt07.py',old.OPT03/'opt03_fit.py',old.OPT03/'opt03_evaluate.py',
                 old.OPT05/'opt05_external.py',old.OPT05/'opt05_models.py',old.OPT02/'opt02.py',*paths[1:]):
        check_file(path,record['code_and_authority_sha256'][str(path.relative_to(old.ROOT))])
    x,template,ids,communities,y,state,folds,phase_i,source=core.original_assets()
    require(source==record['source_sha256']['PhaseI_CHARLS_files'], 'CHARLS Phase I source differs from OPT07')
    internal=[load_cohort('CHARLS',b,ids,y,record,early06) for b in ('FULL','BASE')]
    for s in internal:
        require(np.array_equal(s['folds'],folds+1) and np.array_equal(s['old']['score_repeat_0_A'],phase_i[s['block']+'_M']),
                'OPT07 and Phase I CHARLS OOF/outer-fold identity differs')
    external=[]
    for ds in ('ELSA','HRS'):
        xe,ide,ye,b0,groups=external_feature_data(ds,record,early05)
        s=load_cohort(ds,'BASE',ide,ye,record,early06)
        require(np.array_equal(s['old']['score_repeat_0_A'],b0[:,0]), 'External B0 M prediction identity differs')
        s.update(x=xe,groups=groups,group_problem='')
        external.append(s)
    fits=[]
    coefficient_rows=[]
    base_final=None
    for s in internal:
        p,models,final,diagnostics=train(s,x,(state==2).astype(int),communities,template,s['block']=='BASE')
        s['G']=p
        s['fold_models']=models
        fits.extend(diagnostics)
        if final is not None:
            base_final=final
    require(base_final is not None and len(fits)==21, 'Frozen number of authorized fits differed')
    path=private/'CHARLS_final_BASE_G.joblib'
    joblib.dump(base_final,path,compress=3)
    path.chmod(0o600)
    for s in external:
        s['G']=base_final.predict_proba(s['x'])[:,1][None,:]
        old.legal_prob(s['G'])
    scopes=internal+external
    notes=[set_selection(s['cohort'],s['ids'],s['folds'],s['old'],s['G']) for s in scopes]
    # Evaluation begins after every cohort's point-estimate lists are fixed.
    for s in internal:
        coefficient_rows.extend(recover_fold_coefficients(s,x,s['fold_models']))
    final_rows,base_a=final_base_coefficients(x,base_final,source)
    coefficient_rows.extend(final_rows)
    for s in external:
        error=np.max(np.abs(base_a.predict_proba(s['x'])[:,1]-s['old']['score_repeat_0_A']))
        require(error<1e-10, f'{s["cohort"]} frozen A final BASE probability earlier than CORR01 or source mismatch')
    tables,bootstrap_record,restricted=evaluate(scopes,notes,source_tables(record),locks,private)
    tables['MECHANISM_ANALYSIS'].extend(coefficient_rows)
    restricted[path.name]=sha(path)
    out_hashes={}
    for name,rows in tables.items():
        path=out/f'OPT07B_{name}.csv'
        pd.DataFrame(rows).to_csv(path,index=False)
        out_hashes[path.name]=sha(path)
    result=dict(status='COMPLETE',role='EXECUTOR',evidence='CANDIDATE_EXPLORATORY',
                started_at=started.isoformat(),finished_at=datetime.now().astimezone().isoformat(),
                training_target='I(M1==1 and R1==0); the other three states are negatives',
                original_ridge=dict(C=1,L2=True,solver='lbfgs',tol=1e-4,max_iter=3000,random_state=20261002,
                                    class_weight=None,fit_intercept=True),
                fits=fits,comparison_model_refits=0,external_model_updates=0,
                coefficient_diagnostics='Decode frozen A fold logits in identical original G preprocessing coordinates without outcomes; '
                                        'use stored Phase I full-development BASE A coefficients for the final BASE model',
                recognition_boundary='On each side of A cutoff use ceil(0.025*local_n) list positions; no tuning',
                cohort_sizes_and_events={f"{s['cohort']}/{s['block']}":dict(n=len(s['ids']),
                    state_counts=dict(zip(STATES,map(int,np.bincount(s['y']@[2,1],minlength=4))))) for s in scopes},
                internal_scope='two frozen community-grouped five-fold repeats; OPT03 largest remainder 531 per repeat',
                interval='paired percentile 95%, linear interpolation, conditional on frozen models; no refits during bootstrap',
                bootstrap=bootstrap_record,restricted_sha256=restricted,aggregate_sha256=out_hashes,
                authority_sha256={str(p.relative_to(old.ROOT)):sha(p) for p in (*paths,OPT07/'opt07.py')},
                phase_i_source_sha256=source,previous_inputs={k:v for s in scopes for k,v in s['input_sha256'].items()},
                original_external_inputs={d:record['source_sha256'][d+'_external_files'] for d in ('ELSA','HRS')},
                original_aggregate_sha256={k:v for k,v in record['aggregate_sha256'].items() if k in (
                    'OPT07_STRATEGY_COMPARISON.csv','OPT07_GAP_RISK_PERFORMANCE.csv')},
                script_sha256=sha(__file__),python=platform.python_version(),platform=platform.platform(),
                packages={k:version(k) for k in ('numpy','pandas','scipy','scikit-learn','statsmodels','joblib','pyarrow','threadpoolctl')})
    (out/'OPT07B_RUN_RECORD.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=result['status'],fits=len(fits),rows={k:len(v) for k,v in tables.items()})))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE)
    config=parser.parse_args()
    with threadpool_limits(limits=1):
        run(config.output.resolve())
