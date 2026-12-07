"""Read-only validation of archived prior identities and published Excel."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from openpyxl import load_workbook

from run_batch_xlsx import HEADERS, SUMMARY_PRIORS_PROPERTY, SUMMARY_PROPERTY, SUMMARY_SCHEMA, require_current_summary, summary_values
from src.io_utils import digest, read, write_json
from src.workflow import prepare_output
from .verify_ms_smc import verify


def archive(path):
    ready=[f.parent for f in path.glob("*/run_*/run_metadata.json") if "checkpoint_" not in str(f)]
    one,=ready
    return one


def prior_refusals(old,smoke):
    before=[archive(old/"verification/P0_regression"),archive(old/"verification/P3_930000/Dosan")]
    now=read(smoke/"run_metadata.json")
    cfg=read(smoke/"config_used.json")
    for tag, location in zip(("V2.1 P0","V2.1 P3"),before,strict=True):
        with TemporaryDirectory(dir=smoke.parent) as scratch:
            folder=Path(scratch)
            record=read(location/"run_metadata.json")
            assert now["prior_sha256"]!=record["prior_sha256"]
            record["status"]="SMC_RUNNING"
            write_json(folder/"run_metadata.json",record)
            try:
                prepare_output(folder,now,cfg,True)
            except ValueError as err:
                assert "prior fingerprint differs" in str(err)
            else:
                raise AssertionError(tag)
            record["prior_sha256"]=now["prior_sha256"]
            write_json(folder/"run_metadata.json",record)
            try:
                prepare_output(folder,now,cfg,True)
            except ValueError as err:
                assert "provenance" in str(err)
            else:
                raise AssertionError(tag)
        print(tag,"actual archived metadata rejected for both prior fingerprint and retired version",flush=True)
    return [read(p/"run_metadata.json")["prior_sha256"] for p in before]


def refresh(root,old_priors):
    run=archive(root)
    assert verify(run)["mode"]=="PRODUCTION"
    result=subprocess.run([sys.executable,"-B","run_batch_xlsx.py","--refresh-summary","--output-root",str(root)],
                          text=True,encoding="utf-8",capture_output=True)
    if result.returncode or "Refreshed 1 verified" not in result.stdout:
        raise AssertionError(result.stdout+result.stderr)
    path=root/"Results_summary.xlsx"
    original=digest(path)
    data=read(run/"run_metadata.json")
    expected=summary_values(run,data,data["prior_sha256"])
    with_workbook=load_workbook(path,data_only=True)
    try:
        sheet=with_workbook["Sheet1"]
        assert tuple(c.value for c in sheet[1])==HEADERS
        assert with_workbook.custom_doc_props[SUMMARY_PRIORS_PROPERTY].value==data["prior_sha256"]
        assert with_workbook.custom_doc_props[SUMMARY_PROPERTY].value==SUMMARY_SCHEMA
        for a,b in zip([c.value for c in sheet[2][3:]],expected,strict=True):
            if isinstance(b,(float,int)): np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-14)
            else: assert a==b
        for prior in old_priors:
            try: require_current_summary(with_workbook,sheet,prior_sha256=prior)
            except ValueError as err: assert "different priors" in str(err)
            else: raise AssertionError("Wrong-prior Excel accepted")
    finally: with_workbook.close()
    assert original==digest(path)
    print(root,"verified Excel values, refresh, and both foreign priors refused",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old",type=Path,default=Path("../MS_SMC_V2.1"))
    ap.add_argument("--excel",nargs="*",type=Path,default=[])
    a=ap.parse_args()
    smoke=archive(Path("verification/smoke_single"))
    assert verify(smoke)["mode"]=="SMOKE"
    old=prior_refusals(a.old,smoke)
    for p in a.excel: refresh(p,old)


if __name__=="__main__":
    main()
