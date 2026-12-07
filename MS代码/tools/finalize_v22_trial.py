"""Finalize the two V2.2 New Vaal trials after the derived-B archive check was fixed."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

from src.evidence import FORMAL_CASE_STATUS, published_evidence_verified
from src.io_utils import digest, read, require, write_json
from src.priors import MODELS
from src.report import publish
from src.time_definition import series_from_observations
from src.workflow import _progress, protect_checkpoint_directory, record, source_hashes, write_hashes
from .compare_calibration import load_run, rows
from .verify_ms_smc import verify


def finalize(output):
    output=output.resolve()
    with protect_checkpoint_directory(output):
        meta_path=output/"run_metadata.json"
        meta=read(meta_path)
        if meta["status"]==FORMAL_CASE_STATUS:
            return verify(output)
        cfg=read(output/"config_used.json")
        audit=read(output/"data_audit.json")
        checked=source_hashes()
        sampled=meta["source_hashes"]
        diff={key for key in checked if sampled[key]!=checked[key]}
        require(meta["status"]=="SMC_RUNNING" and meta["case_name"].endswith("_P10")
                and checked.keys()==sampled.keys() and diff=={"src/evidence.py"},
                "Only the pre-fix V2.2 New Vaal publication may be finalized here")
        data_in=rows(output/"observations.csv")
        data=series_from_observations(data_in,audit)
        runs={m:read(output/"models"/m/"run.json") for m in MODELS}
        receipt_paths=[(output/"models"/m/"smc_runs"/"anchor"/"attempt_01"/name)
                       for m in MODELS for name in ("target.json","particles.npz")]
        prior_hashes={f:digest(f) for f in receipt_paths}
        write_json(output/"publication_before_fix.json",meta)
        rebuilt=publish(output,data,audit,runs,cfg,meta)
        measured=read(output/"sampling_timing.json")
        meta.update(rebuilt,**{k:v for k,v in measured.items() if k!="models"},
                    completed_utc=datetime.now(timezone.utc).isoformat(),
                    finalization_validation_source_sha256=checked["src/evidence.py"],
                    finalization_note="Original particles and SMC receipts retained; derived-B archive check was corrected.")
        require(all(digest(f)==sha for f,sha in prior_hashes.items()),"Sampler archives changed")
        require(published_evidence_verified(output,meta),"Recovered publication did not verify")
        write_json(meta_path,meta)
        _progress(output,"FINISHED",runs)
        with (output/"FINAL_REPORT.md").open("a",encoding="utf8") as stream:
            stream.write(f"\n原采样墙钟 {measured['smc_seconds']:.3f} 秒。"
                         "修复派生 B 归档校验后重新核验原始收据。\n")
        record(output,"Validated original draws after fixing derived-B archive validation")
        write_hashes(output)
    return verify(output)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots",nargs="+",type=Path)
    args=ap.parse_args()
    for root in args.roots:
        print(root,finalize(load_run(root)),flush=True)


if __name__=="__main__":
    main()
