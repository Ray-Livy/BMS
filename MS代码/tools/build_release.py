"""Build and validate the complete V2.2 release archive."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import os

ROOT=Path(__file__).resolve().parents[1]
TOP=ROOT.parent
DEST=TOP/"MS_SMC_V2.2_先验优化最终版.zip"
SKIP={".cache","__pycache__",".venv","node_modules","temp","results","results_smoke"}
TEST_SCRATCH={"library_recovered","prior_predictive","workbook_trial","workbook_previews"}


def release_files():
    for folder, dirs, files in os.walk(ROOT):
        base=Path(folder)
        prefix=base.relative_to(ROOT)
        dirs[:]=[d for d in dirs if d not in SKIP and
                 not ("verification" in prefix.parts and d in TEST_SCRATCH)]
        for name in files:
            if name.endswith((".pyc",".tmp",".inspect.ndjson")) or name==".run.lock":
                continue
            yield base/name


def main():
    assert not DEST.exists(),DEST
    required={"README.md","requirements.txt","FINAL_TEST_REPORT.md","PRIOR_CALIBRATION_REPORT.md",
        "HAY_IDENTIFIABILITY_REPORT.md","PRIOR_COMPARISON.xlsx","config/production.yaml","config/smoke.yaml",
        "src/priors.py","verification/comparison.json","docs/CHANGE_AUDIT.md"}
    files=sorted(release_files())
    have={p.relative_to(ROOT).as_posix() for p in files}
    assert required<=have, required-have
    assert len(list((ROOT/"verification/formal").glob("**/SHA256SUMS.txt")))==10
    assert len(list((ROOT/"verification/prior_predictive_full/figures").glob("*.png")))==280
    temp=DEST.with_suffix(".zip.partial")
    with ZipFile(temp,"x",compression=ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for f in files:
            z.write(f,f.relative_to(TOP).as_posix())
    with ZipFile(temp) as z:
        assert set(z.namelist())=={f.relative_to(TOP).as_posix() for f in files}
        assert z.testzip() is None
    temp.replace(DEST)
    with DEST.open("rb") as f:
        checksum=sha256()
        for block in iter(lambda:f.read(2**20),b""):
            checksum.update(block)
    print(f"{len(have)} files, {DEST.stat().st_size:,} bytes, SHA256 {checksum.hexdigest()}")
    print(DEST)


if __name__=="__main__":
    main()
