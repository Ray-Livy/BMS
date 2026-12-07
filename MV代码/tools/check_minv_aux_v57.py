"""Low-budget NUTS and QMC integration checks for the two MINV case inputs."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.case_data import load_cases
from src.conditional_evidence import PRODUCTION_QMC, run_model_qmc
from src.configuration import read_config
from src.io_utils import object_hash
from src.posterior_artifacts import load_failure_time_draws
from src.priors import MODELS
from src.pymc_backend.nuts import run_model
from src.pymc_backend.settings import METHOD, PACKAGE, VERSION, validate_sampling
from src.workflow import source_hashes


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    priors = read_config()["priors"]
    cfg = dict(method=METHOD, package=PACKAGE, version=VERSION, chains=4, cores=1,
               draws=80, tune=80, target_accept=.9, max_treedepth=8,
               seeds=dict(zip(MODELS, range(930001, 930006))))
    validate_sampling(cfg)
    settings = dict(mode="SMOKE", priors=priors, posterior_sampling=cfg,
                    qmc_evidence=dict(PRODUCTION_QMC, initial_power=13, max_power=16, replicates=4))
    for case in ("Abbotsford", "卧龙寺滑坡"):
        workbook = ROOT / "examples" / "Other" / f"{case}_最终加速阶段.xlsx"
        (_, data, audit, _), = load_cases([workbook], priors=priors)
        identity = dict(workbook_sha256=audit["sha256"], prior_sha256=object_hash(priors),
                        source_hashes=source_hashes())
        qmc = run_model_qmc("MINV", output / case / "qmc", settings, data, identity, False)
        print(case, "QMC", qmc["status"], qmc["logZ_conditional"], flush=True)
        if not qmc["numerically_valid"]:
            raise RuntimeError(qmc)
        folder = output / case / "nuts"
        nuts = run_model("MINV", folder, settings, data, identity)
        print(case, "NUTS", nuts["status"], flush=True)
        if "posterior_file" not in nuts:
            raise RuntimeError(nuts.get("error", nuts))
        times, _ = load_failure_time_draws(folder, "MINV")
        if len(times) != cfg["draws"] * cfg["chains"] or not nuts["stability"]["minv_tf_tail_ess"]:
            raise RuntimeError("Incomplete NUTS failure-time diagnostics")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]).resolve()))

