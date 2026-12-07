"""Validate this release's output and optionally compare external S2 archives."""
import argparse
import json
from pathlib import Path
import numpy as np

from src.io_utils import digest, read, require
from src.priors import MODELS
from src.pymc_backend.smc_settings import DEFAULT_SMC, METHOD
from tools.verify_ms_smc import verify

CASES = {"new_vaal": "New_Vaal_P10", "Dosan": "Dosan", "Brienz": "Brienz_R725",
         "Cadia": "Cadia", "Allori": "Allori"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--s2-root", type=Path)
    args = parser.parse_args()
    keys = ("draws", "chains", "cores", "threshold", "correlation_threshold", "seed_base", "blas_cores")
    results = []
    for folder, case in CASES.items():
        paths = [p for p in (args.output_root/folder).rglob("run_metadata.json")
                 if not any(k=="resume_history" or "checkpoint_" in k for k in p.parts)]
        path, = paths
        run = path.parent
        details = verify(run)
        meta = read(path)
        require(meta["status"]=="ALL_MODELS_PASSED" and meta["posterior_sampler_method"]==METHOD,
                f"Wrong production identity in {run}")
        cfg = meta["sampler_config"]
        require(all(cfg[key] == DEFAULT_SMC[key] for key in keys), "Production settings differ")
        row = dict(case=case,details=details,seconds=read(run/"sampling_timing.json")["smc_seconds"],models={})
        for model in MODELS:
            target = run/"models"/model/"smc_runs"/"anchor"/"attempt_01"
            receipt = read(target/"target.json")
            require((receipt["draws"], receipt["chains"]) == (cfg["draws"], cfg["chains"]),
                    "Realized budget differs")
            result = dict(logZ=receipt["logZ"],warnings=receipt["warnings"])
            if args.s2_root:
                old = args.s2_root/case/"S2"/"930000"/model
                ref = read(old/"target.json")
                require((ref["identity"]["draws"], ref["identity"]["chains"]) ==
                        (receipt["draws"], receipt["chains"]), "Prior S2 experiment has a different SMC budget")
                require(ref["status"]=="COMPLETE" and ref["identity"]["observation_sha256"]==meta["observation_sha256"]
                        and ref["identity"]["seed_exact"]==[str(s) for s in receipt["seed_block"]],
                        "Prior S2 experiment has a different data or seed identity")
                require(digest(old/"particles.npz")==ref["particle_sha256"],"S2 artifact digest differs")
                with np.load(target/"particles.npz") as a,np.load(old/"particles.npz") as b:
                    result["exact_particles"] = all(np.array_equal(a[k],b[k]) for k in ("unit","physical"))
                paired = list(zip(receipt["replicates"],ref["replicates"],strict=True))
                result["exact_stages"] = all(all(r[k]==s[k] for k in ("beta_history","acceptance_history"))
                                             for r,s in paired)
                result["max_chain_logZ_error"] = max(abs(r["log_marginal_likelihood"]-s["log_marginal_likelihood"])
                                                     for r,s in paired)
                result["logZ_difference"] = receipt["logZ"]-ref["logZ"]
                require(result["exact_particles"] and result["exact_stages"]
                        and result["max_chain_logZ_error"]<=1e-12 and abs(result["logZ_difference"])<=1e-12,
                        f"S2 regression mismatch for {case}/{model}: {result}")
            row["models"][model]=result
        results.append(row)
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
