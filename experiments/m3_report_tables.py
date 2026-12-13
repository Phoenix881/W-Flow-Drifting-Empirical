"""Render compact academic tables from the seed-level M3 CSV files."""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev


def rows(directory, name, **filters):
    with (directory/(name+".csv")).open() as file:
        return pick(list(csv.DictReader(file)),**filters)


def pick(data, **filters):
    return [r for r in data if all(float(r[k])==v if isinstance(v,(int,float)) else r[k]==v
                                   for k,v in filters.items())]


def stat(data, key, *, percent=False, digits=3):
    vals = [float(r[key])*(100 if percent else 1) for r in data if r.get(key)]
    if not vals:
        return "—"
    m = f"{mean(vals):.{digits}f}"
    return m if len(vals)==1 else m+f" ± {stdev(vals):.{digits}f}"


def bounds(data, key, digits):
    v = [float(r[key]) for r in data]
    return f"{min(v):.{digits}f}–{max(v):.{digits}f}"


def render(folder, out):
    runs=rows(folder,"runs",phase="production")
    modes=rows(folder,"modes",phase="production")
    budget=rows(folder,"budgets",phase="production",pair_supported="True")
    noise=rows(folder,"nuisance",phase="production")
    interactions=rows(folder,"interaction")
    lines=["# Production measurements","",
           "Entries of the form mean ± SD use three independently trained generators. Each final run contributed 200,000 draws. Percentages for assigned and gate-accepted mass divide by all generated draws. Signed paired differences use W-Flow minus Drifting.",""]
    def heading(text,cols,description):
        lines.extend(["## "+text,"",description,"","| "+" | ".join(cols)+" |","| "+" | ".join(["---"]*len(cols))+" |"])
    def row(*values):
        lines.append("| "+" | ".join(str(x) for x in values)+" |")
    methods=(("wflow","W-Flow"),("drifting","Drifting"))
    mass=(.25,.05,.01,.001)
    heading("RQ1 · Minority probabilities",["Target %","Method","Mode 6 %","Mode 7 %","Combined %","Raw recovery","Absolute error (pp)"],
            "Recovery 1 matches the target. Absolute error is computed within each run before averaging.")
    for p in mass:
        for key,name in methods:
            base=dict(dimension=2,batch=64,target=p,method=key)
            group=pick(runs,**base)
            individual=[stat(pick(modes,**base,mode=str(k)),"mass",percent=True,digits=3) for k in (6,7)]
            row(f"{100*p:g}",name,*individual,stat(group,"raw_mass",percent=True),stat(group,"recovery"),
                stat(group,"absolute_error",percent=True))
    lines.append("")
    heading("RQ1 · Fidelity and coverage",["Target %","Method","Accepted minority %","Accepted recovery","Conditional recovery","Rejected %","Observed / 8","Half-target / 8","TV","Sliced W1"],
            "Accepted recovery divides accepted minority mass per all draws by its identically gated real estimate. Conditional recovery divides minority share among accepted draws by that share in the real reference.")
    for p in mass:
        for key,name in methods:
            g=pick(runs,dimension=2,batch=64,target=p,method=key)
            row(100*p,name,stat(g,"accepted_per_all",percent=True),stat(g,"gate_recovery"),
                stat(g,"conditional_recovery"),stat(g,"rejection",percent=True,digits=1),
                stat(g,"observed",digits=1),stat(g,"half_target",digits=1),stat(g,"tv"),stat(g,"sw1"))
    lines.append("")
    heading("RQ2 · The 1% ring across dimensions",["d","Method","Assigned recovery","Accepted recovery","Plane TV",
            "Full-space sliced W1","Real–real W1","Mean within-mode axis SD","Nuisance axis SD","Nuisance correlation RMS"],
            "The component axis SD is 0.35. Within-mode spreads include all nearest-center assignments and equally weight populated modes with at least two draws. Correlation uses the off-diagonal entries from 4,096 fixed draws. Other moments use 200,000 draws.")
    for dim in (2,8,32,128):
        for key,name in methods:
            f=dict(dimension=dim,batch=64,target=.01,method=key)
            g=pick(runs,**f)
            row(dim,name,*(stat(g,k) for k in ("recovery","gate_recovery","tv","sw1","control_sw1","within_sd","nuisance_sd")),
                stat(pick(noise,**f,source="generated"),"offdiag_corr_rms"))
    lines.append("")
    heading("RQ3 · Equal observations",["Target %","Method","B","Update","Real draws","Actual train s","TV","Sliced W1","Rejected %","Accepted recovery"],
            "B32's final checkpoint and B64's retained midpoint use identical evaluation counts and protocols.")
    for p in (.25,.01):
        for key,name in methods:
            for b in (32,64):
                g=pick(budget,target=p,method=key,batch=b,comparison="equal_observations")
                row(100*p,name,b,g[0]["step"],g[0]["real_observations"],stat(g,"training_seconds",digits=2),
                    stat(g,"tv"),stat(g,"sw1"),stat(g,"rejection",percent=True,digits=1),stat(g,"gate_recovery"))
    lines.append("")
    heading("RQ3 · Shared training seconds",["Cap (s)","Method","Selected updates (range)","Selected seconds (range)","TV","Sliced W1","Rejected %"],
            "Shown for 2D, B64 and 1%. Each run uses its latest 4,096-draw evaluation within the cap. Ranges are across the three seeds. Individual records for every supported pair are in budgets.csv.")
    for t in (1,2,3):
        for key,name in methods:
            g=pick(budget,dimension=2,batch=64,target=.01,method=key,comparison="training_seconds",budget=t)
            if g:
                row(t,name,bounds(g,"step",0),bounds(g,"training_seconds",3),
                    stat(g,"tv"),stat(g,"sw1"),stat(g,"rejection",percent=True,digits=1))
    lines.append("")
    heading("RQ3 and selected RQ5 · Equal updates",["Target %","Method","B","Real draws","Accepted recovery","Rejected %","TV","Step ms","Forward draws/s (millions)"],
            "All rows use 9,000 updates and the same final 200,000-draw protocol. Forward-only throughput measures one neural evaluation per sample in chunks of 1,024.")
    for p in (.25,.01):
        for key,name in methods:
            for b in (32,64):
                g=pick(runs,dimension=2,target=p,batch=b,method=key)
                throughput=[dict(rate=float(r["forward_samples_s"])/1e6) for r in g]
                row(100*p,name,b,g[0]["real_observations"],stat(g,"gate_recovery"),stat(g,"rejection",percent=True,digits=1),
                    stat(g,"tv"),stat(g,"step_ms",digits=2),stat(throughput,"rate",digits=2))
    lines.append("")
    heading("Selected RQ5 · Real minibatch visibility",["Target %","B","Mode 6 absent %","Mode 7 absent %","Theory individual %","Both absent %","Theory both %"],
            "Paired methods saw identical real batches. Each seed contributes once. Theoretical missing probabilities are (1 − m/2)^B and (1 − m)^B.")
    for p in (.25,.01):
        for b in (32,64):
            g=pick(runs,dimension=2,target=p,batch=b,method="wflow")
            row(100*p,b,stat(g,"missing_6",percent=True,digits=2),stat(g,"missing_7",percent=True,digits=2),
                f'{100*float(g[0]["expected_missing_one"]):.2f}',stat(g,"missing_both",percent=True,digits=3),
                f'{100*float(g[0]["expected_missing_both"]):.3f}')
    lines.append("")
    heading("Selected RQ5 · Batch-size contrasts",["Method","Metric","B32 − B64 at 25%","B32 − B64 at 1%","1% change minus 25% change"],
            "Differences are computed within each seed and method before taking means and SD. The contrast describes the two selected priors.")
    for key,name in methods:
        for metric in ("gate_recovery","rejection","tv"):
            g=pick(interactions,method=key,metric=metric)
            row(name,metric,*(stat(g,k) for k in ("balanced_B32_minus_B64","severe_B32_minus_B64","difference_of_changes")))
    lines.extend(["","[Per-run evidence](tables/runs.csv) · [Per-mode sampling intervals](tables/modes.csv) · [Paired seed differences](tables/paired.csv) · [Checkpoint selections](tables/budgets.csv)",""])
    out.write_text("\n".join(lines))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    render(args.data,args.out)
