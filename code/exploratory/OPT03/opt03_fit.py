"""Fit OPT03 on frozen CHARLS splits. All individual outputs stay in restricted/."""
import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

CODE_HERE = Path(__file__).resolve().parent
import sys as _runtime_sys
_runtime_sys.path.insert(0, str(CODE_HERE.parent))
from private_workspace import expected_sha256, workspace

HERE = workspace() / "PHASEIII" / CODE_HERE.name
PROD = HERE.parents[1] / "analysis/LABELBIAS_PROD01"
BLOCKS, MODELS, TARGETS = ("FULL", "BASE"), ("B0", "B1", "M1", "M2", "M3"), ("M", "R")
STATES = ("00", "01", "10", "11")
N, K, SEED, B = 5303, 531, 2026112703, 50
CS = np.array([.0001, .001, .01, .1, 1., 10., 100.])
KAPPAS = np.array([0., .1, 1., 10., 100.])
IDENTITY_TOL = 3e-6
FIT_LOG, HYPER, COEFS, FOLDS_QC = [], [], [], []
LOCKED = {
    "00_lock/PROD01_ANALYSIS_LOCK.json": expected_sha256(PROD / "00_lock/PROD01_ANALYSIS_LOCK.json"),
    "09_code/03_aim3_prediction.py": expected_sha256(PROD / "09_code/03_aim3_prediction.py"),
    "10_manifests/PROD01_OUTPUT_SHA256_MANIFEST.csv": expected_sha256(PROD / "10_manifests/PROD01_OUTPUT_SHA256_MANIFEST.csv"),
}
ANALYTIC = "08_analytic_inputs/BASELINE_LABEL_PREDICTORS_CHARLS.parquet"
SAVED = "03_aim3/PROD01_CHARLS_OOF_PREDICTIONS.parquet"
FOLDS = "03_aim3/PROD01_PAIRED_FOLD_ASSIGNMENTS.csv"
PERF = "03_aim3/PROD01_AIM3_INTERNAL_PERFORMANCE.csv"
RANKS = "03_aim3/PROD01_AIM3_RISK_RANK_COMPARISON.csv"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def original_assets():
    sources = {}
    for path, digest in LOCKED.items():
        check(sha(PROD / path) == digest, f"Source SHA-256 mismatch: {path}")
        sources[path] = digest
    manifest = pd.read_csv(PROD / "10_manifests/PROD01_OUTPUT_SHA256_MANIFEST.csv")
    hashes = manifest.set_index(manifest.columns[0]).sha256
    for path in [ANALYTIC, SAVED, FOLDS, PERF, RANKS]:
        digest = sha(PROD / path)
        check(digest == hashes[path], f"Source SHA-256 mismatch: {path}")
        sources[path] = digest
    code = (PROD / "09_code/03_aim3_prediction.py").read_text()
    funcs = [f for f in ast.parse(code).body
             if isinstance(f, ast.FunctionDef) and f.name in ("Xframe", "template")]
    check({f.name for f in funcs} == {"Xframe", "template"}, "Missing original preprocessor")
    env = dict(globals(), blocks={"BASE": [], "FULL": ["education", "access"]})
    exec(compile(ast.Module(body=funcs, type_ignores=[]), "Phase I verified functions", "exec"), env)
    cols = ["id", "cluster", "aim3_common", "M0", "R0", "M1", "R1",
            "age", "sbp", "dbp", "female", "education", "access"]
    cohort = pd.read_parquet(PROD / ANALYTIC, columns=cols).query("aim3_common").reset_index(drop=True)
    check(len(cohort) == N and cohort[["id", "cluster"]].notna().all().all()
          and cohort.id.is_unique and cohort[["M0", "R0"]].eq(0).all().all(),
          "Frozen cohort eligibility/ID mismatch")
    ids = cohort.id.astype(str).to_numpy()
    groups = cohort.cluster.astype(str).to_numpy()
    check(len(set(ids)) == N and all(x.strip() for x in ids) and all(x.strip() for x in groups),
          "Invalid native string ID or community")
    lock = json.loads((PROD / "00_lock/PROD01_ANALYSIS_LOCK.json").read_text())
    identity = next(x for x in lock["samples"] if (x["dataset"], x["aim"]) == ("CHARLS", "AIM3_COMMON"))
    check(hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
          == identity["ordered_native_key_sha256"], "Frozen cohort key hash mismatch")
    saved = pd.read_parquet(PROD / SAVED, columns=["id", "cluster", "M1", "R1",
                                                  *[f"{b}_{t}" for b in BLOCKS for t in TARGETS]])
    y = cohort[["M1", "R1"]].to_numpy()
    check(np.isin(y, [0, 1]).all() and np.array_equal(y, saved[["M1", "R1"]].to_numpy())
          and np.array_equal(ids, saved.id.astype(str)) and np.array_equal(groups, saved.cluster.astype(str)),
          "Frozen participant/probability outcome join mismatch")
    y = y.astype(int)
    state = y @ [2, 1]
    check(np.array_equal(np.bincount(state), [4512, 189, 524, 78]), "Joint endpoint mismatch")
    f = pd.read_csv(PROD / FOLDS, dtype={"id": str, "cluster": str})
    check(len(f) == 2*N and f.notna().all().all() and not f.duplicated(["id", "repeat"]).any()
          and set(f.repeat) == {0, 1} and set(f.fold) == set(range(5))
          and f.cluster.equals(f.id.map(pd.Series(groups, index=ids))), "Frozen fold identity mismatch")
    outer = np.stack([f[f.repeat.eq(r)].set_index("id").fold.reindex(ids).to_numpy(dtype=int) for r in range(2)])
    for repeat in range(2):
        check(set(outer[repeat]) == set(range(5)), "Invalid outer fold cells")
    return env["Xframe"](cohort), env["template"], ids, groups, y, state, outer, saved, sources


def partitions(groups, state, outer):
    for repeat in range(2):
        for fold in range(5):
            tr, te = np.flatnonzero(outer[repeat] != fold), np.flatnonzero(outer[repeat] == fold)
            check(not set(groups[tr]) & set(groups[te]), "Outer community leakage")
            seed = SEED + 5*repeat + fold
            splitter = StratifiedGroupKFold(4, shuffle=True, random_state=seed)
            inner = []
            for j, (it, iv) in enumerate(splitter.split(tr, state[tr], groups[tr])):
                it, iv = tr[it], tr[iv]
                check(not set(groups[it]) & set(groups[iv]) and not np.intersect1d(it, te).size
                      and not np.intersect1d(iv, te).size, "Inner community/outer leakage")
                check(set(state[it]) == set(range(4)), "Missing state in inner training")
                inner.append((it, iv))
                FOLDS_QC.append(dict(repeat=repeat, outer_fold=fold, inner_fold=j, seed=seed,
                                     train_n=len(it), validation_n=len(iv),
                                     train_communities=len(set(groups[it])),
                                     validation_communities=len(set(groups[iv])),
                                     **{f"validation_n_{s}": int(np.sum(state[iv] == k))
                                        for k, s in enumerate(STATES)}))
            check(np.array_equal(np.sort(np.concatenate([iv for _, iv in inner])), tr),
                  "Inner validation coverage mismatch")
            check(set(state[tr]) == set(range(4)), "Missing state in outer training")
            yield repeat, fold, tr, te, inner


def marginal_metrics(y, p):
    n = len(y)
    if len(np.unique(y)) < 2:
        return dict(AUROC=np.nan, AP=np.nan, Brier=float(np.mean((p-y)**2)), log_loss=np.nan,
                    calibration_intercept=np.nan, calibration_slope=np.nan,
                    mean_predicted_risk=float(np.mean(p)), observed_event_proportion=float(np.mean(y)))
    p = np.clip(p, 1e-9, 1-1e-9)
    lp = logit(p)
    cal_i = sm.GLM(y, np.ones((n, 1)), family=sm.families.Binomial(), offset=lp).fit(maxiter=60, tol=1e-8)
    cal_s = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit(maxiter=60, tol=1e-8)
    check(cal_i.converged and cal_s.converged, "Calibration regression did not converge")
    return dict(AUROC=roc_auc_score(y, p), AP=average_precision_score(y, p), Brier=brier_score_loss(y, p),
                log_loss=log_loss(y, p, labels=[0, 1]), calibration_intercept=cal_i.params[0],
                calibration_slope=cal_s.params[1], mean_predicted_risk=p.mean(), observed_event_proportion=y.mean())


def top(score, ix, ids, k):
    return ix[np.lexsort((ix, ids[ix], -score[ix]))[:k]]


def status_fit(est, x, y, meta):
    check(len(np.unique(y)) >= 2, f"Missing outcome class: {meta}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        est.fit(x, y)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught) and max(est.n_iter_) < 3000
    FIT_LOG.append(dict(meta, n_train=len(y), iterations=int(max(est.n_iter_)), converged=converged))
    check(converged, f"Unconverged fit: {meta}")
    return est


def binary(x, y, c, context):
    est = LogisticRegression(C=float(c), l1_ratio=0, solver="lbfgs", tol=1e-10, max_iter=3000,
                             random_state=20261002)
    return status_fit(est, x, y, dict(context, C=c))


def exact_b0(x, y, template, ids, parts, saved):
    out = np.zeros((2, 2, N, 2))
    qc = {}
    for bi, block in enumerate(BLOCKS):
        for r, f, tr, te, _ in parts:
            for t, target in enumerate(TARGETS):
                pipe = template(block)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    pipe.fit(x.iloc[tr], y[tr, t])
                iterations = int(max(pipe.named_steps["model"].n_iter_))
                ok = iterations < 3000 and not any(issubclass(w.category, ConvergenceWarning) for w in caught)
                FIT_LOG.append(dict(block=block, repeat=r, outer_fold=f, stage="outer", model="B0",
                                    target=target, C=1., iterations=iterations, converged=ok, n_train=len(tr)))
                check(ok, "B0 original ridge unconverged")
                out[bi, r, te, t] = pipe.predict_proba(x.iloc[te])[:, 1]
        ref = saved[[f"{block}_{t}" for t in TARGETS]].to_numpy()
        pred = out[bi].mean(axis=0)
        effect = np.max(np.abs(pred-ref), axis=0)
        check(np.isfinite(out[bi]).all() and max(effect) <= 1e-10, f"B0 OOF reproduction failed for {block}")
        ref_perf = pd.read_csv(PROD / PERF).query("dataset=='CHARLS' and block==@block")
        lists = []
        metric_error = 0.
        ix = np.arange(N)
        for t, target in enumerate(TARGETS):
            metrics = marginal_metrics(y[:, t], pred[:, t])
            for row in ref_perf.loc[ref_perf.target.eq(target)].itertuples():
                error = abs(row.value - metrics["AP" if row.metric == "AUPRC" else row.metric])
                metric_error = max(metric_error, error)
            selected = top(pred[:, t], ix, ids, K)
            check(np.array_equal(selected, top(ref[:, t], ix, ids, K)), f"B0 exact list mismatch {block} {target}")
            lists.append(selected)
        check(metric_error <= 1e-10, f"B0 frozen metrics mismatch {block}")
        rho = float(spearmanr(pred[:, 0], pred[:, 1]).statistic)
        shared = len(np.intersect1d(*lists))
        if block == "FULL":
            rr = pd.read_csv(PROD / RANKS).query("dataset=='CHARLS' and block=='FULL'")
            check(abs(rho-rr.loc[rr.metric.eq("Spearman"), "value"].item()) <= 1e-12
                  and shared == rr.loc[rr.metric.eq("overlap_N") & rr.fraction.eq("0.1"), "value"].item() == 354,
                  "B0 historical FULL cross-target rank/list mismatch")
        qc[block] = dict(max_abs_OOF_M=float(effect[0]), max_abs_OOF_R=float(effect[1]),
                         max_abs_metric_error=float(metric_error), spearman=rho, shared_n=shared,
                         exact_membership=True, valid_members_per_list=K)
    return out, qc


def theta(est):
    return np.r_[est.intercept_[0], est.coef_[0]]


def coupled(x, y, initial, lambdas, gamma, context):
    d = np.column_stack([np.ones(len(x)), x])
    n, q = d.shape
    lam = np.r_[0., np.ones(q-1)]
    ridge = np.kron(np.diag(lambdas), np.diag(lam))
    penalty = (ridge + gamma*np.kron([[1., -1.], [-1., 1.]], np.diag(lam))) / n
    beta = initial.ravel().copy()

    def objective(w):
        eta = d @ w.reshape(2, q).T
        actual_ll = np.logaddexp(0, eta) - y*eta
        return actual_ll.sum()/n + .5*w @ penalty @ w

    for iterations in range(81):
        eta = d @ beta.reshape(2, q).T
        p = expit(eta)
        grad = ((p-y).T @ d).ravel()/n + penalty @ beta
        resid = np.max(np.abs(grad))
        if resid <= 1e-10 or iterations == 80:
            break
        w = p*(1-p)
        hess = penalty.copy()
        for t in range(2):
            sl = slice(t*q, (t+1)*q)
            hess[sl, sl] += d.T @ (d*w[:, t, None])/n
        shift = np.linalg.solve(hess, grad)
        start = objective(beta)
        step = 1.
        while objective(beta-step*shift) > start - 1e-4*step*(grad @ shift) + 1e-15:
            step *= .5
            check(step >= 2**-24, f"Coupled Newton line search stalled: {context}")
        beta -= step*shift
    ok = bool(np.isfinite(beta).all() and resid <= 1e-10)
    FIT_LOG.append(dict(context, n_train=n, iterations=iterations, converged=ok,
                        gradient_max_abs=float(resid), gamma=float(gamma)))
    check(ok, f"Coupled fit did not converge: {context}")
    return beta.reshape(2, q)


def coupled_predict(x, beta):
    return expit(beta[:, 0] + x @ beta[:, 1:].T)


def pair_prob(models, x):
    return np.column_stack([m.predict_proba(x)[:, 1] for m in models])


def margins(p):
    return np.column_stack([p[:, 2]+p[:, 3], p[:, 1]+p[:, 3]])


def loss(y, pred):
    p = np.clip(pred, 1e-15, 1-1e-15)
    return (-y*np.log(p)-(1-y)*np.log1p(-p)).mean(axis=0)


def choice(averages):
    return int(np.flatnonzero(averages <= np.min(averages)+1e-10)[0])


def multinomial(x, s, c, context):
    check(set(s) == set(range(4)), f"Four-state training data incomplete: {context}")
    model = binary(x, s, c, context)
    check(np.array_equal(model.classes_, np.arange(4)), "Multinomial category order mismatch")
    return model


def tune(x, y, state, template, block, inner, context):
    b1_scores = np.empty((len(CS), 4, 2))
    m2_scores = np.empty_like(b1_scores)
    cache = []
    for j, (it, iv) in enumerate(inner):
        pre = template(block).named_steps["preprocess"]
        a, u = pre.fit_transform(x.iloc[it]), pre.transform(x.iloc[iv])
        stage = dict(context, stage="inner", inner_fold=j)
        bin_models = []
        for ci, c in enumerate(CS):
            pair = [binary(a, y[it, t], c, dict(stage, model="B1", target=name))
                    for t, name in enumerate(TARGETS)]
            bin_models.append(pair)
            b1_scores[ci, j] = loss(y[iv], pair_prob(pair, u))
            multi = multinomial(a, state[it], c, dict(stage, model="M2", target="joint"))
            m2_scores[ci, j] = loss(y[iv], margins(multi.predict_proba(u)))
        cache.append((a, u, it, iv, bin_models))

    idx = [choice(b1_scores[:, :, t].mean(axis=1)) for t in range(2)]
    cpair = CS[idx]
    lambdas = 1/cpair
    mci = choice(m2_scores.mean(axis=(1, 2)))
    m1_scores = np.empty((len(KAPPAS), 4, 2))
    ident = []
    for j, (a, u, it, iv, bin_models) in enumerate(cache):
        pair = [bin_models[ci][t] for t, ci in enumerate(idx)]
        start = np.stack([theta(m) for m in pair])
        independent = pair_prob(pair, u)
        for ki, kappa in enumerate(KAPPAS):
            gamma = kappa*np.sqrt(lambdas.prod())
            beta = coupled(a, y[it], start, lambdas, gamma,
                           dict(context, stage="inner", inner_fold=j, model="M1", target="both", kappa=kappa))
            probs = coupled_predict(u, beta)
            if kappa == 0:
                ident.append(float(np.max(np.abs(probs-independent))))
                check(ident[-1] <= IDENTITY_TOL, f"Inner gamma=0 mismatch: {context}")
                probs = independent
            m1_scores[ki, j] = loss(y[iv], probs)
    ki = choice(m1_scores.mean(axis=(1, 2)))
    for t, name in enumerate(TARGETS):
        for i, c in enumerate(CS):
            HYPER.append(dict(context, model="B1", target=name, parameter="C", candidate=c, selected=i == idx[t],
                              inner_log_loss=b1_scores[i, :, t].mean()))
    for model, grid, chosen, scores, par in [("M1", KAPPAS, ki, m1_scores, "kappa"),
                                               ("M2", CS, mci, m2_scores, "C")]:
        for i, param in enumerate(grid):
            HYPER.append(dict(context, model=model, target="both", parameter=par, candidate=param,
                              selected=i == chosen, inner_log_loss=scores[i].mean(),
                              inner_M_log_loss=scores[i, :, 0].mean(), inner_R_log_loss=scores[i, :, 1].mean()))
    return cpair, float(CS[mci]), float(KAPPAS[ki]), max(ident)


def sample_bags(parts, groups):
    draw_rows, indices = [], {}
    for r, f, tr, te, _ in parts:
        keys = np.unique(groups[tr])
        units = {key: tr[groups[tr] == key] for key in keys}
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, r, f]))
        for b in range(B):
            chosen = rng.choice(keys, size=len(keys), replace=True)
            ix = np.concatenate([units[key] for key in chosen])
            check(not np.intersect1d(ix, te).size, "Bag contains an outer validation participant")
            indices[r, f, b] = ix
            draw_rows.append(dict(repeat=r, fold=f, learner=b, sampled_rows=len(ix),
                                  n_drawn_communities=len(chosen), ordered_community_draw=chosen.tolist()))
    return indices, draw_rows


def fit_comparators(x, y, state, template, parts, bag_indices, base):
    result = np.full((2, 5, 2, N, 2), np.nan)
    joint = np.full((2, 2, N, 4), np.nan)
    bags = np.full((2, 2, B, N, 2), np.nan)
    result[:, 0] = base
    identities = []
    for bi, block in enumerate(BLOCKS):
        for r, f, tr, te, inner in parts:
            context = dict(block=block, repeat=r, outer_fold=f)
            cpair, cmulti, kappa, inner_err = tune(x, y, state, template, block, inner, context)
            lambdas = 1/cpair
            pre = template(block).named_steps["preprocess"]
            a, u = pre.fit_transform(x.iloc[tr]), pre.transform(x.iloc[te])
            outer = dict(context, stage="outer")
            pair = [binary(a, y[tr, t], cpair[t], dict(outer, model="B1", target=name))
                    for t, name in enumerate(TARGETS)]
            start = np.stack([theta(m) for m in pair])
            independent = pair_prob(pair, u)
            result[bi, 1, r, te] = independent
            zero = coupled(a, y[tr], start, lambdas, 0., dict(outer, model="M1_zero_check", target="both", kappa=0.))
            err = float(np.max(np.abs(coupled_predict(u, zero)-independent)))
            check(err <= IDENTITY_TOL, f"Outer gamma=0 mismatch {context}")
            gamma = kappa*np.sqrt(lambdas.prod())
            beta = (start if kappa == 0 else coupled(a, y[tr], start, lambdas, gamma,
                    dict(outer, model="M1", target="both", kappa=kappa)))
            if kappa == 0:
                FIT_LOG.append(dict(outer, model="M1", target="both", kappa=0., gamma=0.,
                                    n_train=len(tr), iterations=0, converged=True, reuses_B1=True))
            result[bi, 2, r, te] = independent if kappa == 0 else coupled_predict(u, beta)
            identities.append(dict(context, C_M=float(cpair[0]), C_R=float(cpair[1]), C_multinomial=cmulti,
                                   kappa=kappa, gamma=float(gamma), max_inner_gamma0_error=inner_err,
                                   max_outer_gamma0_error=err))
            names = ["intercept", *pre.get_feature_names_out()]
            for j, feature in enumerate(names):
                COEFS.append(dict(context, feature=feature, kappa=kappa,
                                  B1_M=start[0,j], B1_R=start[1,j], M1_M=beta[0,j], M1_R=beta[1,j],
                                  B1_M_minus_R=start[0,j]-start[1,j], M1_M_minus_R=beta[0,j]-beta[1,j],
                                  change_M=beta[0,j]-start[0,j], change_R=beta[1,j]-start[1,j],
                                  abs_B1_task_gap=abs(start[0,j]-start[1,j]), abs_M1_task_gap=abs(beta[0,j]-beta[1,j])))
            COEFS.append(dict(context, feature="slope_gap_L2", kappa=kappa,
                              abs_B1_task_gap=np.linalg.norm(start[0,1:]-start[1,1:]),
                              abs_M1_task_gap=np.linalg.norm(beta[0,1:]-beta[1,1:])))
            multi = multinomial(a, state[tr], cmulti, dict(outer, model="M2", target="joint"))
            prob = multi.predict_proba(u)
            check(np.max(np.abs(prob.sum(axis=1)-1)) < 1e-12, "Multinomial simplex failure")
            joint[bi, r, te] = prob
            result[bi, 3, r, te] = margins(prob)
            for b in range(B):
                idx = bag_indices[r, f, b]
                local = template(block).named_steps["preprocess"]
                features = local.fit_transform(x.iloc[idx])
                test = local.transform(x.iloc[te])
                pair = [binary(features, y[idx, t], cpair[t],
                               dict(context, stage="bag", learner=b, model="M3", target=name))
                        for t, name in enumerate(TARGETS)]
                bags[bi, r, b, te] = pair_prob(pair, test)
            result[bi, 4, r, te] = bags[bi, r].mean(axis=0)[te]
            for t, name in enumerate(TARGETS):
                HYPER.append(dict(context, model="B0", target=name, parameter="C", candidate=1., selected=True))
                HYPER.append(dict(context, model="M3", target=name, parameter="C_from_B1", candidate=cpair[t],
                                  selected=True, ensemble_size=B))
            print(f"{block} repeat {r+1} fold {f+1}/5 completed", flush=True)
    for arr in [result, joint, bags]:
        check(np.isfinite(arr).all() and np.all((arr >= 0.) & (arr <= 1.)), "Invalid OOF probabilities")
    check(np.max(np.abs(joint.sum(axis=-1)-1)) <= 1e-12, "Raw joint simplex failure")
    check(np.max(np.abs(result[:, 4]-bags.mean(axis=2))) <= 1e-14, "Bag averaging mismatch")
    return result, joint, bags, identities


def save_predictions(restricted, ids, groups, outer, y, p, joint, bags, parts, draws):
    people = pd.DataFrame(dict(row=np.arange(N), id=ids, community=groups, M1=y[:,0], R1=y[:,1],
                               fold_repeat_1=outer[0]+1, fold_repeat_2=outer[1]+1))
    people.to_parquet(restricted/"cohort_key.parquet", index=False)
    inner_rows = [pd.DataFrame(dict(row=iv, repeat=r+1, outer_fold=f+1, inner_fold=j+1))
                  for r, f, _, _, inner in parts for j, (_, iv) in enumerate(inner)]
    pd.concat(inner_rows).to_parquet(restricted/"inner_validation_assignments.parquet", index=False)
    portions, mean_portions, joint_portions = [], [], []
    for bi, block in enumerate(BLOCKS):
        for mi, model in enumerate(MODELS):
            for r in range(2):
                portions.append(people[["row","id","M1","R1"]].assign(
                    block=block, model=model, repeat=r+1, fold=outer[r]+1, p_M=p[bi,mi,r,:,0], p_R=p[bi,mi,r,:,1]))
            avg = p[bi,mi].mean(axis=0)
            mean_portions.append(people[["row","id","M1","R1"]].assign(
                block=block, model=model, p_M=avg[:,0], p_R=avg[:,1]))
        for r, q in enumerate([*joint[bi], joint[bi].mean(axis=0)]):
            label = r+1 if r < 2 else 0
            joint_portions.append(people[["row","id","M1","R1"]].assign(
                block=block, repeat=label, fold=outer[r]+1 if label else 0,
                **{f"p{s}":q[:,j] for j,s in enumerate(STATES)}))
    pd.concat(portions).to_parquet(restricted/"outer_and_repeat_predictions.parquet", index=False)
    pd.concat(mean_portions).to_parquet(restricted/"average_predictions.parquet", index=False)
    pd.concat(joint_portions).to_parquet(restricted/"multinomial_joint_predictions.parquet", index=False)
    np.savez_compressed(restricted/"bag_member_predictions.npz", probability=bags,
                        block=np.array(BLOCKS), repeat=np.arange(1,3), learner=np.arange(1,B+1),
                        target=np.array(TARGETS))
    (restricted/"bag_community_draws.jsonl").write_text(
        "".join(json.dumps(dict(x, repeat=x["repeat"]+1, fold=x["fold"]+1, learner=x["learner"]+1))
                +"\n" for x in draws))


def csv_indexed(records, target_path):
    frame = pd.DataFrame(records)
    for col in ["repeat", "outer_fold", "inner_fold", "learner"]:
        if col in frame:
            frame[col] = (frame[col]+1).astype("Int64")
    frame.to_csv(target_path, index=False, float_format="%.16g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    out = args.output_dir
    if not args.baseline_only:
        check(not (out/"OPT03_RUN_RECORD.json").exists(), "Completed run exists; choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    restricted = out/"restricted"
    restricted.mkdir(mode=0o700, exist_ok=True)
    restricted.chmod(0o700)
    os.umask(0o077)
    with threadpool_limits(1):
        x, template, ids, groups, y, state, outer, saved, sources = original_assets()
        parts = list(partitions(groups, state, outer))
        b0, qc = exact_b0(x, y, template, ids, parts, saved)
        write_json(out/"OPT03_BASELINE_QC.json", dict(n=N, events=y.sum(axis=0).tolist(),
                   joint_state_n=dict(zip(STATES, np.bincount(state).tolist())),
                   communities=len(set(groups)), b0=qc, source_sha256=sources))
        print("Frozen B0 reproduced for FULL and BASE", flush=True)
        if args.baseline_only:
            return
        indices, draws = sample_bags(parts, groups)
        try:
            p, joint, bags, identities = fit_comparators(x, y, state, template, parts, indices, b0)
        finally:
            csv_indexed(FIT_LOG, restricted/"fit_log.csv")
        save_predictions(restricted, ids, groups, outer, y, p, joint, bags, parts, draws)
        csv_indexed(HYPER, out/"OPT03_HYPERPARAMETERS.csv")
        csv_indexed(COEFS, out/"OPT03_TARGET_SPECIFICITY.csv")
        csv_indexed(identities, out/"OPT03_SELECTED_PARAMETERS_QC.csv")
        csv_indexed(FOLDS_QC, out/"OPT03_INNER_FOLD_COUNTS.csv")
        env = {name:importlib.metadata.version(name) for name in
               ("numpy","scipy","pandas","scikit-learn","statsmodels","pyarrow","threadpoolctl")}
        write_json(out/"OPT03_RUN_RECORD.json", dict(
            status="FIT_COMPLETE", source_sha256=sources, fit_script_sha256=sha(__file__),
            execution_spec_sha256=sha(HERE/"OPT03_EXECUTION_SPEC.md"),
            python=platform.python_version(), platform=platform.platform(), packages=env,
            fit_records=len(FIT_LOG), converged_fit_records=int(sum(x["converged"] for x in FIT_LOG)),
            seed=SEED, inner_seed="SEED + 5 * zero-based repeat + zero-based fold",
            bag_seed="PCG64 with SeedSequence([SEED, 1, 0-based repeat, 0-based fold])", bag_size=B,
            gamma0_identity_tolerance=IDENTITY_TOL, max_inner_gamma0_error=max(x["max_inner_gamma0_error"] for x in identities),
            max_outer_gamma0_error=max(x["max_outer_gamma0_error"] for x in identities),
            restricted_assets={f.name:sha(f) for f in sorted(restricted.iterdir()) if f.is_file()},
        ))


if __name__ == "__main__":
    main()
