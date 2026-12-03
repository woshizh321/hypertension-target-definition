"""Vector and 300-dpi displays from aggregate OPT03 tables."""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from opt03_evaluate import COLORS, SYMBOLS
from opt03_fit import K, KAPPAS, MODELS, STATES


def save(out, plt, fig, i):
    for ext in ("pdf","png"):
        fig.savefig(out/f"Figure_OPT03-{i}.{ext}", dpi=300)
    plt.close(fig)


def figure1(out, diffs, bins, plt):
    d = diffs.query("view == 'mean_OOF' and predictor_set == 'FULL' and reference == 'B1'")
    b = bins.query("predictor_set == 'FULL'")
    fig, axs = plt.subplots(2,3,figsize=(11.7,6.4),layout="constrained")
    fig.suptitle("OPT03-1   Marginal prediction with FULL predictors", fontweight="bold")
    for i, target in enumerate(("M","R")):
        t = d.loc[d.target.eq(target)]
        for j, (metrics, labels, column, scale) in enumerate([
            (("log_loss","Brier"),("Log loss","Brier"),"relative_difference_pct",1),
            (("AUROC","AP"),("AUROC","AP"),"difference",100),
        ]):
            ax = axs[i,j]
            for k, model in enumerate(MODELS):
                v = [0. if model == "B1" else scale*t.loc[t.model.eq(model)&t.metric.eq(name),column].item()
                     for name in metrics]
                ax.scatter(v, np.arange(2)[::-1]+(.16-.08*k), color=COLORS[model],
                           marker=SYMBOLS[model], s=36, zorder=3)
            ax.axvline(0,color="#777777",lw=.8)
            ax.set(yticks=[1,0],yticklabels=labels,ylim=(-.39,1.39))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(axis="x",alpha=.25)
            ax.set_title(f"{target} · " + ("Prediction error" if j==0 else "Discrimination"),loc="left")
            ax.set_xlabel("Relative change vs B1 (%)" if j==0 else "Difference vs B1 (percentage points)")
        ax = axs[i,2]
        h = b.loc[b.target.eq(target)]
        lim = 100*max(h.observed_fraction.max(),h.mean_predicted.max())*1.05
        ax.plot([0,lim],[0,lim],ls="--",lw=.8,color="#555555")
        for model in MODELS:
            m = h.loc[h.model.eq(model)]
            ax.plot(100*m.mean_predicted,100*m.observed_fraction,lw=1.0,ms=4,
                    color=COLORS[model],marker=SYMBOLS[model])
        ax.set(xlim=(0,lim),ylim=(0,lim),xlabel="Mean predicted risk (%)",ylabel="Observed rate (%)")
        ax.set_title(f"{target} · Calibration by fixed bins",loc="left")
        ax.grid(alpha=.20)
        if i == 0:
            handles = [Line2D([],[],marker=SYMBOLS[m],markersize=5,color=COLORS[m],
                              linestyle="-",label=m) for m in MODELS]
            ax.legend(handles=handles,loc="upper left",frameon=False,ncol=2,fontsize=8)
    save(out,plt,fig,1)


def figure2(out, cp, plt):
    data = cp.query("predictor_set == 'FULL' and view != 'held_out_fold'")
    fig, axs = plt.subplots(2,3,figsize=(10.7,6.25),layout="constrained")
    fig.suptitle("OPT03-2   Events captured at fixed capacity with FULL predictors", fontweight="bold")
    for i, target in enumerate(("M","R")):
        panel_rows = data.loc[data.target.eq(target)]
        values = panel_rows.captured_events
        xmin, xmax = values.min()-2, values.max()+4
        for r, label in enumerate(["Mean OOF","Repeat 1 · within folds","Repeat 2 · within folds"]):
            ax = axs[i,r]
            block = panel_rows.loc[panel_rows.repeat.eq(r)].set_index("model").loc[list(MODELS)]
            n = block.captured_events.to_numpy()
            ax.axvline(block.loc["B1","captured_events"],color="#71777C",ls="--",lw=.85)
            for j, m in enumerate(MODELS):
                ax.plot(n[j],j,marker=SYMBOLS[m],color=COLORS[m],markersize=6)
                ax.annotate(str(n[j]),(n[j],j),xytext=(7,0),textcoords="offset points",
                            va="center",fontsize=9,color=COLORS[m])
            ax.set(yticks=np.arange(5),yticklabels=MODELS if r==0 else [],
                   xlim=(xmin,xmax),ylim=(4.55,-.58))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
            ax.grid(axis="x",alpha=.22)
            ax.set_title(f"{target} · {label}",loc="left")
            if i == 1:
                ax.set_xlabel("Captured events per 531 selected")
    save(out,plt,fig,2)


def figure3(out, coeffs, params, plt):
    fig = plt.figure(figsize=(10.9,6.2),layout="constrained")
    spec = fig.add_gridspec(2,2,height_ratios=(1,1.54),width_ratios=(1,1.03))
    fig.suptitle("OPT03-3   Selected coupling and target-specific coefficient changes",fontweight="bold")
    ax = fig.add_subplot(spec[0,0])
    ix = np.arange(len(KAPPAS))
    for delta, block, color, hatch in [(-.17,"FULL","#126D99",""),(.17,"BASE","#7E8790","//")]:
        n = params.loc[params.block.eq(block)].kappa.value_counts().reindex(KAPPAS,fill_value=0)
        bars = ax.bar(ix+delta,n,width=.34,color=color,edgecolor="#36424D",lw=.4,hatch=hatch,label=block)
        ax.bar_label(bars,fmt="%d",padding=2,fontsize=8)
    ax.set(xticks=ix,xticklabels=["0","0.1","1","10","100"],ylim=(0,7),ylabel="Outer fits")
    ax.set_xlabel("Selected κ")
    ax.set_title("A   Coupling selection across ten fits",loc="left")
    ax.legend(frameon=False,ncol=2)
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.22)
    ax = fig.add_subplot(spec[0,1])
    gap = coeffs.loc[coeffs.feature.eq("slope_gap_L2")]
    for i,(block, color) in enumerate([("FULL","#126D99"),("BASE","#7E8790")]):
        g = gap.loc[gap.block.eq(block)]
        positive = g.kappa.gt(0)
        x,y = g.abs_B1_task_gap,g.abs_M1_task_gap
        ax.scatter(x[positive],y[positive],color=color,edgecolor="white",lw=.55,alpha=.9,s=44,
                   marker=["o","s"][i],label=block)
        ax.scatter(x[~positive],y[~positive],facecolor="none",edgecolor=color,s=47,marker=["o","s"][i])
    lim = gap[["abs_B1_task_gap","abs_M1_task_gap"]].to_numpy().max()*1.13
    ax.plot([0,lim],[0,lim],ls="--",lw=.8,color="#777777")
    ax.set(xlim=(0,lim),ylim=(0,lim),xlabel="B1 M–R slope distance",ylabel="M1 M–R slope distance")
    ax.set_title("B   Overall task difference",loc="left")
    ax.legend(frameon=False,ncol=2,fontsize=8)
    ax.grid(alpha=.22)
    features = {
        "num__age":"Age (standardized)","num__sbp":"SBP (standardized)","num__dbp":"DBP (standardized)",
        "cat__education_HIGH":"Education · high",
        "cat__education_UNOBSERVED":"Education · unobserved",
        "cat__access_CONTACT":"Care contact · yes",
        "cat__access_UNOBSERVED":"Care contact · unobserved",
    }
    vals = coeffs.loc[coeffs.block.eq("FULL") & coeffs.feature.isin(features)]
    max_x = np.abs(vals[["change_M","change_R"]].to_numpy()).max()*1.18
    for j,target in enumerate(("M","R")):
        ax = fig.add_subplot(spec[1,j])
        ax.axvline(0,color="#777777",ls="--",lw=.8)
        for i, name in enumerate(features):
            v = vals.loc[vals.feature.eq(name),f"change_{target}"]
            ax.hlines(i,v.min(),v.max(),color="#64889D",lw=1.65)
            ax.plot(v.median(),i,"D",color="#126D99",ms=5)
        ax.set(yticks=np.arange(len(features)),yticklabels=list(features.values()) if j==0 else [],
               ylim=(len(features)-.4,-.65),xlim=(-max_x,max_x),
               xlabel="Coefficient change (M1 − B1)")
        ax.set_title(f"{'C' if j==0 else 'D'}   FULL · {target} coefficients",loc="left")
        ax.grid(axis="x",alpha=.24)
    save(out,plt,fig,3)


def figure4(out, jp, plt):
    fig, axs = plt.subplots(2,2,figsize=(10.4,6.3),height_ratios=(1.35,1),layout="constrained")
    fig.suptitle("OPT03-4   Joint-state predictions versus the B1 independence reference",fontweight="bold")
    joint = jp.query("view=='mean_OOF' and endpoint in @STATES")
    for j, block in enumerate(("FULL","BASE")):
        info = joint.loc[joint.predictor_set.eq(block)]
        ax = axs[0,j]
        xs = np.arange(4)
        for shift, model, color, hatch in [(-.17,"B1_independence","#747E88","//"),(.17,"M2","#A34B19","")]:
            rows = info.loc[info.model.eq(model)].set_index("endpoint").loc[list(STATES)]
            bias = 100*(rows.mean_predicted_risk-rows.observed_event_proportion)
            bars = ax.bar(xs+shift,bias,width=.33,color=color,label=model.replace("_"," "),
                          edgecolor="#383F45",lw=.35,hatch=hatch)
            for rect, v in zip(bars,bias):
                ax.annotate(f"{v:+.3f}",(rect.get_x()+rect.get_width()/2,v),xytext=(0,3 if v>=0 else -3),
                            textcoords="offset points",ha="center",va="bottom" if v>=0 else "top",fontsize=8)
        ax.axhline(0,color="#53575C",lw=.75)
        ax.set(xticks=xs,xticklabels=[f"{s}\n(n={n:,})" for s,n in zip(STATES,[4512,189,524,78])],
               ylim=(-.93,.93),ylabel="Predicted − observed (percentage points)")
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
        ax.set_title(f"{block} · Four observed states",loc="left")
        if j==0:
            ax.legend(frameon=False,fontsize=8,loc="upper center",ncol=2)
        ax = axs[1,j]
        q = info.loc[info.endpoint.eq("00")].set_index("model")
        rel = 100*(q.loc["M2",["joint_log_loss","multiclass_brier"]]
                   /q.loc["B1_independence",["joint_log_loss","multiclass_brier"]]-1)
        for i,v in enumerate(rel):
            ax.barh(i,v,height=.37,color="#A34B19")
            ax.annotate(f"{v:+.3f}%",(v,i),xytext=(-6,0),textcoords="offset points",
                        ha="right",va="center",fontsize=9)
        ax.axvline(0,color="#757B80",lw=.7)
        ax.set(yticks=[0,1],yticklabels=["Joint log loss","Multiclass Brier"],
               xlim=(-1.14,.08),ylim=(1.53,-.54),xlabel="M2 relative change vs B1 independence (%)")
        ax.set_title(f"{block} · Joint prediction error",loc="left")
        ax.grid(axis="x",alpha=.2)
        ax.set_axisbelow(True)
    save(out,plt,fig,4)


def figures(out, diffs, cp, bins, jp, coeffs, params, plt):
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":9.5,"pdf.fonttype":42,
                         "axes.spines.right":False,"axes.spines.top":False}):
        figure1(out,diffs,bins,plt)
        figure2(out,cp,plt)
        figure3(out,coeffs,params,plt)
        figure4(out,jp,plt)
