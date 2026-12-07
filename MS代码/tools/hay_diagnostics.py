"""HAY time-profile and independent-population posterior diagnostics."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

from src.case_data import prepare_cases
from src.configuration import read_config
from src.figures import plt,save_png
from src.io_utils import read, table, write_json
from src.models import PREDICT
from src.priors import transform_for_case
from .ridge_reference import LinearRidge


def profiles(output, focus=None):
    cfg=read_config()
    tests=(("New_Vaal_P10","New Vaal露天煤矿边坡","P10"),("Allori","Allori","Sheet1"),("Dosan","Dosan","Sheet1"))
    for name,short,sheet in tests:
        if focus is not None and name!=focus:
            continue
        start=perf_counter()
        cfg["paths"].update(input_files=[f"examples/{short}_最终加速阶段.xlsx"],sheet_names=[sheet])
        cases,errors=prepare_cases(cfg)
        if errors: raise ValueError(errors)
        _,data,audit,_=cases[0]
        ridge=LinearRidge("HAY",data,cfg["priors"])
        q=np.linspace(0.,1.,272)
        grid=np.unique(np.r_[np.geomspace(max(1e-8,np.spacing(data.T_last_original)*8),499.999999,210),
                             np.linspace(1.,499.999999,140)])
        def at_lead(lead):
            ll=np.log(lead)
            def profile(qval):
                ss,reciprocal,_,_=ridge.regression(qval,ll)
                sigma=np.clip(np.sqrt(ss[0]/ridge.n),*ridge.sigma)
                z=-.5*ridge.n*np.log(2*np.pi)-ridge.n*np.log(sigma)-ss[0]/(2*sigma**2)
                return float(z),float(1/reciprocal[0]),float(sigma)
            initial=np.array([profile(x)[0] for x in q])
            peaks=np.flatnonzero((initial[1:-1]>=initial[:-2])&(initial[1:-1]>=initial[2:]))+1
            fit=[(int(np.argmax(initial)),float(q[np.argmax(initial)]),True)]
            for i in sorted(peaks,key=lambda j:initial[j],reverse=True)[:8]:
                opt=minimize_scalar(lambda x:-profile(x)[0],bounds=(q[i-1],q[i+1]),method="bounded",
                                    options={"xatol":1e-13})
                fit.append((int(i),float(opt.x),bool(opt.success)))
            _,best,ok=max(fit,key=lambda item:profile(item[1])[0])
            score,b,sigma=profile(best)
            phys=ridge.f.prior([best,.5,.5,.5])[0]
            return dict(lead_d=lead,profile_logL=score,a=phys,b=b,sigma=sigma,optimizer_ok=ok,
                             starts=len(fit)-1,converged=sum(r[2] for r in fit[1:]),
                             a_boundary=bool(best==0. or best==1.),
                             b_boundary=bool(np.isclose(b,.1,rtol=1e-8) or np.isclose(b,1000.,rtol=1e-8)),
                             sigma_boundary=bool(sigma==ridge.sigma[0] or sigma==ridge.sigma[1]))
        rows=[at_lead(t) for t in grid]
        peak_index=int(np.argmax([r["profile_logL"] for r in rows]))
        if 0<peak_index<len(grid)-1:
            lo,hi=grid[peak_index-1],grid[peak_index+1]
            extra=np.unique(np.r_[np.geomspace(lo,hi,45),grid])
            known={r["lead_d"]:r for r in rows}
            rows=[known[t] if t in known else at_lead(t) for t in extra]
            grid=extra
        peak=max(rows,key=lambda r:r["profile_logL"])
        for r in rows: r["delta_logL"]=r["profile_logL"]-peak["profile_logL"]
        supported=[r["lead_d"] for r in rows if r["delta_logL"]>=-2]
        table(output/f"{name}_profile.csv",rows)
        write_json(output/f"{name}_profile.json",dict(file_sha=audit["sha256"],peak=peak,
                   plateau_span=[min(supported),max(supported)],count=len(rows),seconds=perf_counter()-start,
                   converged=sum(r["converged"] for r in rows),starts=sum(r["starts"] for r in rows)))
        fig,axes=plt.subplots(2,1,figsize=(7,5.4),sharex=True,layout="constrained")
        axes[0].set(xscale="log",ylabel="Profile logL minus maximum",title=f"{name} · HAY")
        axes[0].plot(grid,[r["delta_logL"] for r in rows],color="#0b6070")
        axes[0].axhline(-2,color="#954526",ls="--",lw=.8)
        axes[1].plot(grid,[r["b"] for r in rows],color="#694689")
        axes[1].set(xscale="log",yscale="log",ylabel="Profile b (1/m)",xlabel="Lead time (d)")
        save_png(fig,output/f"{name}_profile.png")
        print(name,peak,"nearly maximal span",min(supported),max(supported),flush=True)


def posterior(root,output):
    for archive in sorted(root.glob("**/run_metadata.json")):
        meta=read(archive)
        if meta["status"]!="ALL_MODELS_PASSED" or meta["case_name"] not in {
            "New Vaal露天煤矿边坡_P10","Dosan","Allori"}: continue
        run=archive.parent
        model_dir=run/"models/HAY"
        with np.load(model_dir/"weighted_posterior.npz",allow_pickle=False) as f:
            theta=f["samples"]
            group=f["replicate_id"]
        a,b,tf,sigma=theta.T
        lead=tf-read(run/"data_audit.json")["t_last"]
        coord={"log(a)":np.log(a),"log(b)":np.log(b),"Lead time (d)":lead}
        key=f"{meta['case_name']}_{meta['sampler_config']['seed_base']}"
        derived=np.column_stack((a*tf,a*lead,-a*tf-np.log(b)))
        corr={}
        combos=(("log(a)","log(b)"),("log(b)","Lead time (d)"),("log(a)","Lead time (d)"))
        fig,axx=plt.subplots(2,3,figsize=(10,6),layout="constrained")
        for chain in np.unique(group):
            rows=np.flatnonzero(group==chain)
            for j,(label,x) in enumerate(coord.items()):
                axx[0,j].hist(x[rows],bins=48,density=True,histtype="step",label=f"Group {chain}")
                axx[0,j].set_xlabel(label)
            for j,(x,y) in enumerate(combos):
                sel=rows[::25]
                axx[1,j].scatter(coord[x][sel],coord[y][sel],s=2,alpha=.12)
                axx[1,j].set(xlabel=x,ylabel=y)
        axx[0,0].legend(fontsize=6)
        fig.suptitle(f"HAY parameter dependence · seed {meta['sampler_config']['seed_base']}")
        save_png(fig,output/f"{key}.png")
        for x,y in combos:
            corr[f"{x} vs {y}"]=dict(pooled=float(spearmanr(coord[x],coord[y]).statistic),
                groups=[float(spearmanr(coord[x][group==k],coord[y][group==k]).statistic) for k in np.unique(group)])
        import csv
        with (run/"prior_boundary_diagnostics.csv").open(encoding="utf-8-sig",newline="") as f:
            boundaries=[r for r in csv.DictReader(f) if r["model"]=="HAY"]
        write_json(output/f"{key}.json",dict(case=meta["case_name"],seed=meta["sampler_config"]["seed_base"],
          spearman=corr,lead_upper_mass_495d=float(np.mean(lead>=495.)),boundaries=boundaries,
          combinations={k:dict(mean=float(np.mean(col)),median=float(np.median(col)),q025=float(np.quantile(col,.025)),
                               q975=float(np.quantile(col,.975))) for k,col in zip(("a_tf","a_delta","logC"),derived.T)}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("verification/hay"))
    p.add_argument("--posterior-root",type=Path)
    p.add_argument("--focus-case",choices=("New_Vaal_P10","Allori","Dosan"))
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.posterior_root:
        posterior(args.posterior_root,args.output)
    else:
        profiles(args.output,args.focus_case)


if __name__=="__main__":
    main()
