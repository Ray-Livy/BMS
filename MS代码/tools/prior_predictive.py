"""All-sheet prior predictions on the calibrated case library."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import importlib
from pathlib import Path
from time import perf_counter
from types import ModuleType
import sys

import numpy as np

from src.case_data import discover, prepare_cases
from src.configuration import read_config
from src.figures import COLORS, plt, save_png
from src.io_utils import object_hash, table, write_json
from src.models import MODELS, PREDICT
from src.priors import prior_scheme, transform_for_case


@lru_cache
def load_old(path):
    pkg=ModuleType("recorded_v21")
    pkg.__path__=[str(path.resolve()/"src")]
    sys.modules[pkg.__name__]=pkg
    return importlib.import_module("recorded_v21.priors")


def calculate(model, data, theta, time):
    bands=[]
    bad=0
    for start in range(0,len(time),32):
        p=PREDICT[model](time[start:start+32],theta)
        bad+=int(np.count_nonzero(~np.isfinite(p)))
        bands.append(np.nanquantile(np.where(np.isfinite(p),p,np.nan),[.025,.25,.5,.75,.975],axis=0))
    return np.concatenate(bands,axis=1),bad/(len(theta)*len(time))


def evaluate(model,data,theta):
    t=np.unique(np.r_[np.linspace(0,data.t_last,42),data.t,data.t_last/3,2*data.t_last/3])
    quant,nonfinite=calculate(model,data,theta,t)
    tail=PREDICT[model](np.array([0.,data.t_last/3,2*data.t_last/3,data.t_last]),theta)
    end=tail[:,-1]
    actual=data.y[-1]
    q=quant[:, -1]
    observed=quant[:,np.searchsorted(t,data.t[1:])]
    result=dict(end_q025=q[0],end_median=q[2],end_q975=q[4],end_actual=actual,end_covered=bool(q[0]<=actual<=q[4]),
                end_within20=float(np.mean(abs(end-actual)<=.2*actual)) if actual>0 else None,
                median_ratio=float(q[2]/actual) if actual>0 else None,
                curve_cover=float(np.mean((data.y[1:]>=observed[0])&(data.y[1:]<=observed[4]))),
                nonfinite_fraction=nonfinite,tiny_end=float(np.mean((end>=0)&(end<=1e-12))),
                zero_end=float(np.mean(end==0)),large_end=float(np.mean(end>max(10.,100*actual))),
                accelerated=float(np.mean((tail[:,3]-tail[:,2])>1.2*tail[:,1])))
    result["end_exp_below_subnormal"] = (float(np.mean(theta[:,0]*(theta[:,2]-data.t_last)>745))
                                         if model=="HAY" else None)
    return result,t,quant


def draw(case,index,data,curves,output,draws):
    plt.rcParams["font.family"]=["DejaVu Sans","Microsoft YaHei","SimHei"]
    fig,axes=plt.subplots(2,3,figsize=(11,6.4),sharex=True,sharey=True,layout="constrained")
    for model,ax in zip(MODELS,axes.flat):
        t,b,paths=curves[model]
        color=COLORS[model]
        ax.set_title(model)
        ax.set_yscale("symlog",linthresh=max(1e-9,data.y[-1]*.015))
        ax.fill_between(t,b[0],b[4],color=color,alpha=.13,label="95%")
        ax.fill_between(t,b[1],b[3],color=color,alpha=.22,label="50%")
        ax.plot(t,paths.T,color=color,lw=.4,alpha=.14)
        ax.plot(t,b[2],color=color,lw=1.3,label="Median")
        ax.scatter(data.t,data.y,s=8,c="black",label="Observed",zorder=4)
    axes.flat[-1].axis("off")
    axes[0,0].legend(loc="best",fontsize=7)
    fig.supxlabel("Relative time (d)")
    fig.supylabel("Displacement (m), shared symlog scale")
    fig.suptitle(f"{index:03d}  {case}  ·  P0_CALIBRATED_V22  ·  {draws:,} draws")
    save_png(fig,output/f"{index:03d}.png",dpi=110)


def run_case(task):
    number,(name,data,audit),priors,old_path,images=task
    old=load_old(old_path) if old_path else None
    rows=[]
    curves={}
    for j,model in enumerate(MODELS):
        seed=220930000+number*5+j
        prior=transform_for_case(model,data,priors)
        u=np.random.default_rng(seed).random((25000,len(prior.specifications)))
        models=[(prior_scheme(priors),object_hash(priors),prior(u))]
        if old is not None:
            old_priors=old.default_priors()
            theta=old.CasePrior.build(model,data.t_last,old_priors)(u)
            if model=="PLS":
                theta[:,0]=-theta[:,1]*theta[:,0]*theta[:,2]**theta[:,1]
            models.append(("P0_V21",object_hash(old_priors),theta))
        for label,fingerprint,theta in models:
            stats,t,bands=evaluate(model,data,theta)
            rows.append(dict(case=name,number=number,model=model,scheme=label,prior_sha256=fingerprint,
                             seed=seed,draws=len(theta),input_sha256=audit["sha256"],units=audit["input_unit"],
                             direction=data.movement_direction,**stats))
            if label!="P0_V21":
                curves[model]=(t,bands,PREDICT[model](t,theta[:24]))
    draw(name,number,data,curves,images,25000)
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",default="examples_library")
    ap.add_argument("--jobs",type=int,default=6)
    ap.add_argument("--old-project",type=Path)
    ap.add_argument("--output",type=Path,default=Path("verification/prior_predictive"))
    args=ap.parse_args()
    begin=perf_counter()
    out=args.output
    images=out/"figures"
    images.mkdir(parents=True,exist_ok=True)
    cfg=read_config()
    cfg["paths"]["input_root"]=str(Path(args.input).resolve())
    cfg["paths"].update(xlsx_pattern="*.xlsx",sheet_names=None)
    files=discover(cfg["paths"])
    cases, failures=prepare_cases(cfg)
    write_json(out/"library.json",dict(workbooks=len(files),successful_workbooks=len(set(c[2]["workbook"] for c in cases)),
               valid=len(cases),failures=failures,zero_net=sum(c[1].movement_direction=="zero_net" for c in cases),
               flipped=sum(c[1].movement_direction=="negative_flipped" for c in cases)))
    print(len(files),"workbooks",len(cases),"valid",len(failures),"rejected",flush=True)
    rows=[]
    tasks = ((i,c[:3],cfg["priors"],args.old_project,images) for i,c in enumerate(cases,1))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for number, subset in enumerate(pool.map(run_case,tasks),1):
            rows.extend(subset)
            if number%10==0 or number==len(cases):
                table(out/"case_model_metrics.csv",rows)
                print(number,"/",len(cases),"seconds",round(perf_counter()-begin,2),flush=True)
    aggregate=[]
    for label in sorted(set(row["scheme"] for row in rows)):
        for model in MODELS:
            selected=[r for r in rows if (r["scheme"],r["model"])==(label,model)]
            if not selected: continue
            metrics={}
            for key in ("end_covered","end_within20","median_ratio","curve_cover","nonfinite_fraction","tiny_end","zero_end","large_end","accelerated"):
                values=[r[key] for r in selected if r[key] is not None]
                metrics[key]=float(np.median(values) if key=="median_ratio" else np.mean(values)) if values else None
            aggregate.append(dict(scheme=label,model=model,cases=len(selected),**metrics))
    table(out/"aggregate.csv",aggregate)
    write_json(out/"completed.json",dict(rows=len(rows),cases=len(cases),seconds=perf_counter()-begin))


if __name__=="__main__":
    main()
