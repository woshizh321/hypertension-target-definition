"""Evaluate fitted OPT03 predictions, writing aggregate numbers and figures only."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from opt03_fit import (B, BLOCKS, HERE, K, MODELS, N, STATES, TARGETS, check,
                       marginal_metrics, margins, sha, top)

REFERENCES = {"B0", "B1"}
PRIMARY_PAIRS = {("B1", "B0"), ("M1", "B1"), ("M2", "B1"), ("M3", "B1")}
BINS = np.array([0., .02, .05, .1, .2, .4, 1.])
COLORS = dict(B0="#626A70", B1="#22262B", M1="#126D99", M2="#A34B19", M3="#087860")
SYMBOLS = dict(B0="s", B1="o", M1="D", M2="^", M3="P")


def validation_partition(outer, repeat):
    counts = np.bincount(outer[repeat], minlength=5)[1:]
    integer, fraction = np.divmod(K*counts, len(outer[repeat]))
    order = np.lexsort((np.arange(5), -fraction))
    integer[order[:K-sum(integer)]] += 1
    check(sum(integer) == K, "Fold capacity allocation mismatch")
    return [(np.flatnonzero(outer[repeat] == f), k) for f, k in enumerate(integer, 1)]


def partitions_for_metrics(outer):
    all_rows = np.arange(N)
    yield dict(view="mean_OOF", repeat=0, fold=0), all_rows, 0
    for r in (1, 2):
        yield dict(view="repeat_OOF", repeat=r, fold=0), all_rows, r
        for f in range(1, 6):
            yield dict(view="held_out_fold", repeat=r, fold=f), np.flatnonzero(outer[r-1] == f), r


def partitions_for_capture(outer):
    yield dict(view="mean_OOF", repeat=0, fold=0), [(np.arange(N), K)], 0
    for r in (1, 2):
        parts = validation_partition(outer, r-1)
        yield dict(view="within_fold_repeat", repeat=r, fold=0), parts, r
        for f, unit in enumerate(parts, 1):
            yield dict(view="held_out_fold", repeat=r, fold=f), [unit], r


def paired_row(meta, model, ref, metric, value, reference, n, events, k=None):
    delta = value-reference
    return dict(meta, model=model, reference=ref, metric=metric,
                primary_comparison=(model, ref) in PRIMARY_PAIRS,
                n=n, events=events, selection_capacity=k, estimate=value, reference_estimate=reference,
                difference=delta, relative_difference_pct=100*delta/abs(reference) if reference else np.nan)


def calibration_bins(y, p, fields):
    inds = np.searchsorted(BINS[1:-1], p, side="right")
    for j, (lo, hi) in enumerate(zip(BINS[:-1], BINS[1:])):
        incl = inds == j
        n = incl.sum()
        yield dict(fields, bin_left=lo, bin_right=hi, n=n, events=y[incl].sum(),
                   mean_predicted=p[incl].mean() if n else np.nan,
                   observed_fraction=y[incl].mean() if n else np.nan)


def evaluate_margins(y, p, outer):
    perf, diffs, calibration = [], [], []
    for block in BLOCKS:
        for meta, ix, repeat in partitions_for_metrics(outer):
            for t, target in enumerate(TARGETS):
                truth = y[ix,t]
                metrics = {model:marginal_metrics(truth, p[block,model,repeat][ix,t]) for model in MODELS}
                fields = dict(meta, predictor_set=block, target=target)
                for model, m in metrics.items():
                    perf.append(dict(fields, model=model, n=len(ix), events=truth.sum(), **m))
                    if meta["view"] == "mean_OOF":
                        calibration.extend(calibration_bins(truth, p[block,model,repeat][ix,t],
                                                           dict(fields, model=model)))
                    for ref in sorted(REFERENCES-{model}):
                        diffs.extend(paired_row(fields, model, ref, key, value, metrics[ref][key],
                                                len(ix), truth.sum()) for key, value in m.items())
    return perf, diffs, calibration


def capture_metrics(p, y, ids, outer):
    state = y @ [2,1]
    capture, diffs = [], []
    for block in BLOCKS:
        for meta, parts, repeat in partitions_for_capture(outer):
            people = np.concatenate([ix for ix, _ in parts])
            k = int(sum(k for _, k in parts))
            for t, target in enumerate(TARGETS):
                events = int(y[people,t].sum())
                fields = dict(meta, predictor_set=block, target=target)
                picked = {m:np.concatenate([top(p[block,m,repeat][:,t], ix, ids, capacity)
                                            for ix, capacity in parts]) for m in MODELS}
                check(all(np.unique(ix).size == k for ix in picked.values()), "Duplicate selection or wrong capacity")
                captured = {m:int(y[ix,t].sum()) for m, ix in picked.items()}
                for model, ix in picked.items():
                    counts = np.bincount(state[ix], minlength=4)
                    n_captured = captured[model]
                    recall = 100*n_captured/events if events else np.nan
                    precision = 100*n_captured/k
                    row = dict(fields, model=model, n=len(people), target_events=events,
                               selection_capacity=k, captured_events=n_captured,
                               recall_pct=recall, precision_pct=precision, events_per_100_selected=precision,
                               **{f"selected_joint_{s}_n":v for s,v in zip(STATES,counts)})
                    for ref in sorted(REFERENCES):
                        added = np.setdiff1d(ix, picked[ref], assume_unique=True)
                        removed = np.setdiff1d(picked[ref], ix, assume_unique=True)
                        check(len(added) == len(removed), "Replacement count mismatch")
                        a, d = [np.bincount(state[z], minlength=4) for z in (added, removed)]
                        overlap = k-len(added)
                        row.update({f"overlap_{ref}_n":overlap, f"overlap_{ref}_pct":100*overlap/k,
                                    f"jaccard_{ref}":overlap/(2*k-overlap),
                                    f"replacement_{ref}_n":len(added),
                                    f"added_{ref}_target_events":int(y[added,t].sum()),
                                    f"removed_{ref}_target_events":int(y[removed,t].sum()),
                                    **{f"added_{ref}_joint_{s}_n":v for s,v in zip(STATES,a)},
                                    **{f"removed_{ref}_joint_{s}_n":v for s,v in zip(STATES,d)}})
                        check(n_captured-captured[ref] == y[added,t].sum()-y[removed,t].sum(),
                              "Replacements do not explain event difference")
                        if ref != model:
                            for key, value, rv in [("captured_events", n_captured, captured[ref]),
                                    ("recall_pct", recall, 100*captured[ref]/events if events else np.nan),
                                    ("precision_pct", precision, 100*captured[ref]/k)]:
                                diffs.append(paired_row(fields, model, ref, key, value, rv, len(people), events, k))
                    capture.append(row)
    return capture, diffs


def product_joint(p):
    m, r = p.T
    return np.column_stack([(1-m)*(1-r), (1-m)*r, m*(1-r), m*r])


def evaluate_joint(y, p, mult, outer):
    rows = []
    state = y @ [2,1]
    for block in BLOCKS:
        for meta, ix, repeat in partitions_for_metrics(outer):
            s = state[ix]
            onehot = np.eye(4)[s]
            fields = dict(meta, predictor_set=block, n=len(s))
            alternatives = {"B1_independence":product_joint(p[block,"B1",repeat][ix]),
                            "M2":mult[block,repeat][ix]}
            for model, q in alternatives.items():
                err = np.max(np.abs(q.sum(axis=1)-1))
                check(err < 1e-12 and (q >= 0).all() and (q <= 1).all(), "Invalid four-state probabilities")
                ll = -np.log(np.maximum(q[np.arange(len(s)),s], 1e-15)).mean()
                bs = np.sum((q-onehot)**2,axis=1).mean()
                for j,label in enumerate(STATES):
                    rows.append(dict(fields, model=model, endpoint=label, events=onehot[:,j].sum(),
                                     observed_event_proportion=onehot[:,j].mean(), mean_predicted_risk=q[:,j].mean(),
                                     joint_log_loss=ll, multiclass_brier=bs, max_probability_sum_error=err))
                outcomes = [("11_vs_other", s == 3, q[:,3]), ("any_positive", s != 0, 1.-q[:,0])]
                for endpoint, binary, probs in outcomes:
                    rows.append(dict(fields, model=model, endpoint=endpoint, events=binary.sum(),
                                     **marginal_metrics(binary.astype(int), probs)))
    return rows


def read_assets(out):
    restricted = out / "restricted"
    run = json.loads((out / "OPT03_RUN_RECORD.json").read_text())
    for name, h in run["restricted_assets"].items():
        check(sha(restricted/name) == h, f"Restricted asset mismatch: {name}")
    cohort = pd.read_parquet(restricted/"cohort_key.parquet")
    check(np.array_equal(cohort.row, np.arange(N)) and len(cohort.id.unique()) == N,
          "Result cohort does not match frozen row keys")
    y = cohort[["M1","R1"]].to_numpy()
    ids = cohort.id.astype(str).to_numpy()
    outer = cohort[["fold_repeat_1","fold_repeat_2"]].to_numpy().T
    data = pd.read_parquet(restricted/"outer_and_repeat_predictions.parquet")
    aggregate = pd.read_parquet(restricted/"average_predictions.parquet")
    four = pd.read_parquet(restricted/"multinomial_joint_predictions.parquet")
    check(len(data) == 2*5*2*N and len(aggregate) == 2*5*N and len(four) == 2*3*N,
          "Missing prediction rows")
    p, joint = {}, {}
    for block in BLOCKS:
        for model in MODELS:
            for r in (1,2):
                rows = data.loc[data.block.eq(block) & data.model.eq(model) & data.repeat.eq(r)].sort_values("row")
                check(np.array_equal(rows.row, np.arange(N)) and np.array_equal(rows[["M1","R1"]],y)
                      and np.array_equal(rows.id.astype(str),ids) and np.array_equal(rows.fold,outer[r-1]),
                      "OOF prediction alignment mismatch")
                p[block,model,r] = rows[["p_M","p_R"]].to_numpy()
            avg = aggregate.loc[aggregate.block.eq(block)&aggregate.model.eq(model)].sort_values("row")
            p[block,model,0] = avg[["p_M","p_R"]].to_numpy()
            check(np.array_equal(avg.row,np.arange(N)) and np.array_equal(avg[["M1","R1"]], y)
                  and np.array_equal(avg.id.astype(str), ids)
                  and np.array_equal(p[block,model,0], .5*(p[block,model,1]+p[block,model,2])),
                  "Reported averages differ from repeat predictions")
        for r in (0,1,2):
            q = four.loc[four.block.eq(block)&four.repeat.eq(r)].sort_values("row")
            check(np.array_equal(q.row, np.arange(N)) and np.array_equal(q[["M1","R1"]],y)
                  and np.array_equal(q.id.astype(str),ids)
                  and np.array_equal(q.fold,outer[r-1] if r else np.zeros(N)), "Joint prediction alignment mismatch")
            joint[block,r] = q[[f"p{s}" for s in STATES]].to_numpy()
            check(np.max(np.abs(p[block,"M2",r]-margins(joint[block,r]))) <= 1e-14, "M2 marginalization mismatch")
        check(np.array_equal(joint[block,0], .5*(joint[block,1]+joint[block,2])), "Joint average mismatch")
    with np.load(restricted/"bag_member_predictions.npz") as z:
        bag_mean = z["probability"].mean(axis=2)
        check(np.array_equal(z["block"],BLOCKS) and np.array_equal(z["target"],TARGETS)
              and np.array_equal(z["learner"],np.arange(1,B+1)) and np.array_equal(z["repeat"],[1,2]),
              "Bag archive axis mismatch")
        for b, block in enumerate(BLOCKS):
            for r in (1,2):
                check(np.array_equal(bag_mean[b,r-1],p[block,"M3",r]), "Bag learner replay mean mismatch")
    return y, ids, outer, p, joint


def save_df(out, name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(out/f"OPT03_{name}.csv", index=False, float_format="%.15g")
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    out = args.output_dir
    y, ids, outer, p, joint = read_assets(out)
    estimates, contrasts, bins = evaluate_margins(y,p,outer)
    counts, capture_diffs = capture_metrics(p,y,ids,outer)
    joint_perf = evaluate_joint(y,p,joint,outer)
    save_df(out,"PREDICTION_PERFORMANCE",estimates)
    diffs = save_df(out,"PAIRED_MODEL_COMPARISONS",contrasts+capture_diffs)
    cp = save_df(out,"FIXED_CAPACITY_CAPTURE",counts)
    bins = save_df(out,"CALIBRATION_BINS",bins)
    jp = save_df(out,"JOINT_OUTCOME_PERFORMANCE",joint_perf)
    if not args.tables_only:
        render(out,diffs,cp,bins,jp)


def render(out, diffs, cp, bins, jp):
    with tempfile.TemporaryDirectory(prefix="opt03-mpl-") as cache:
        os.environ.setdefault("MPLCONFIGDIR",cache)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from opt03_figures import figures
        coeffs = pd.read_csv(out/"OPT03_TARGET_SPECIFICITY.csv")
        params = pd.read_csv(out/"OPT03_SELECTED_PARAMETERS_QC.csv")
        figures(out,diffs,cp,bins,jp,coeffs,params,plt)
    path = out/"OPT03_RUN_RECORD.json"
    record = json.loads(path.read_text())
    record.update(evaluation_script_sha256=sha(__file__),
                  figure_script_sha256=sha(HERE/"opt03_figures.py"), matplotlib=matplotlib.__version__,
                  status="FIT_AND_EVALUATION_COMPLETE")
    path.write_text(json.dumps(record,indent=2,ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
