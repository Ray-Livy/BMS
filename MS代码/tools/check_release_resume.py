"""Prove full production resume reuses receipts and rejects legacy identity."""
import argparse
from pathlib import Path
from shutil import copytree, copy2
import subprocess
import sys

from src.io_utils import read, write_json, digest, require

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    run=args.run.resolve()
    root=run.parent.parent
    metadata=read(run/"run_metadata.json")
    cli=[sys.executable,"-B","run_xlsx.py","--xlsx",metadata["workbook"],"--sheets",
         metadata["worksheet"],"--output-root",str(root),"--resume"]
    protected=subprocess.run([*cli,str(run)],capture_output=True,text=True,encoding="utf8")
    require(protected.returncode!=0 and "Completed run is protected" in protected.stderr,
            "Completed production directory was not protected")
    legacy=run.parent/"run_checkpoint_legacy_fixture"
    legacy.mkdir()
    for f in ("config_used.json","config_used.yaml"):
        copy2(run/f,legacy/f)
    old=dict(metadata,status="SMC_RUNNING",posterior_sampler_method="pymc_native_smc_anchor_conditional_ms_v1",
             inference_scheme="anchor_conditional_pymc_smc_ms_v1",evidence_schema_version="ms_anchor_smc_v1")
    write_json(legacy/"run_metadata.json",old)
    rejected=subprocess.run([*cli,str(legacy)],capture_output=True,text=True,encoding="utf8")
    require(rejected.returncode!=0 and "Resume refused: SMC provenance" in rejected.stderr,
            "Legacy IMH identity was not rejected")
    require(read(legacy/"run_metadata.json")==old,"Legacy receipt was rewritten")
    resumed=run.parent/"run_checkpoint_resume_fixture"
    copytree(run,resumed)
    write_json(resumed/"run_metadata.json",dict(metadata,status="SMC_RUNNING"))
    checks={p.relative_to(resumed):digest(p) for p in resumed.rglob("target.json")}
    require(len(checks)==5,"Missing saved targets")
    proc=subprocess.run([*cli,str(resumed)],capture_output=True,text=True,encoding="utf8")
    require(proc.returncode==0,proc.stderr+proc.stdout)
    require(read(resumed/"run_metadata.json")["status"]=="ALL_MODELS_PASSED","Resume did not finalize")
    require(all(digest(resumed/p)==sha for p,sha in checks.items()),"A saved target was resampled")
    require("SMC attempt" not in proc.stdout,"Unexpected target execution during resume")
    print("PASS protected finished case, rejected IMH provenance, reused all five target receipts")

if __name__=="__main__":
    main()
