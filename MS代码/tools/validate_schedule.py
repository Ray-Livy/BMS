"""T6 actual interruption/recovery and fixed-seed serial/parallel comparison."""
import argparse
from multiprocessing import freeze_support
from pathlib import Path
from unittest.mock import patch

from run_xlsx import prepare_cases, production_settings
import numpy as np

from src.configuration import SMOKE
from src.io_utils import digest, read, require, write_json
from src.priors import MODELS
from src.pymc_backend.smc import run_smc_target
from src.workflow import run_case
from tools.verify_ms_smc import verify


class TestInterruption(RuntimeError):
    pass


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    root=args.output.resolve()
    fixture=Path(__file__).resolve().parents[1]/"tests"/"fixtures"
    source=next(fixture.glob("*A.xlsx"))
    cfg=production_settings(SMOKE)
    serial=dict(cfg,paths=dict(cfg["paths"],input_root=str(fixture),output_root=str(root/"serial")))
    parallel=dict(cfg,paths=dict(cfg["paths"],input_root=str(fixture),output_root=str(root/"parallel")),
                  performance=dict(cfg["performance"],smc_max_parallel_targets=2),
                  smc_sampling=dict(cfg["smc_sampling"],cores=2))
    case=prepare_cases(fixture,[source],None,"workbook_stem",serial)[0]
    a=root/"serial"/case[0]/"run_interrupted"
    b=root/"parallel"/case[0]/"run_parallel"

    def interrupt_third(*args):
        if args[0]=="PLS":
            raise TestInterruption("Artificial interruption after two real targets")
        return run_smc_target(*args)

    try:
        with patch("src.pymc_backend.smc.run_smc_target",side_effect=interrupt_third):
            run_case(a,case,serial)
    except TestInterruption:
        pass
    else:
        raise AssertionError("Expected interruption")
    require(read(a/"run_metadata.json")["status"]=="SMC_EXECUTION_FAILED",
            "The interrupted run was not marked failed")
    preserved={}
    for model in ("LOG","MLOG"):
        p=a/"models"/model/"smc_runs"/"anchor"/"attempt_01"/"target.json"
        preserved[p]=(digest(p),p.stat().st_mtime_ns)
    resumed=run_case(a,case,serial,resume=True)
    require(all((digest(p),p.stat().st_mtime_ns)==saved for p,saved in preserved.items()),
            "Resume recalculated a completed target")
    ran=run_case(b,case,parallel)
    receipts={}
    for model in MODELS:
        ar=read(a/"models"/model/"run.json")["targets"]["anchor"]
        br=read(b/"models"/model/"run.json")["targets"]["anchor"]
        np.testing.assert_allclose([ar["logZ"]],[br["logZ"]],rtol=1e-10,atol=1e-8)
        with np.load(a/"models"/model/"weighted_posterior.npz") as p, np.load(
                b/"models"/model/"weighted_posterior.npz") as q:
            error=float(np.max(abs(q["samples"]-p["samples"])))
            np.testing.assert_allclose(p["samples"],q["samples"],rtol=1e-9,atol=1e-10)
        receipts[model]={"logZ_abs_diff":abs(ar["logZ"]-br["logZ"]),"max_particle_abs_diff":error}
    result=dict(serial_seconds=resumed["smc_seconds"],parallel_seconds=ran["smc_seconds"],
                resumed_existing_targets=2,comparisons=receipts,validated=[verify(a),verify(b)])
    write_json(root/"comparison.json",result)
    print(result,flush=True)


if __name__=="__main__":
    freeze_support()
    main()
