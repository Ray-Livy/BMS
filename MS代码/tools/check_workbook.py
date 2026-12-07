"""Validate the saved workbook against its verified input dataset."""
import json
import math
import os
from pathlib import Path
import runpy
import sys
from zipfile import ZipFile
from openpyxl import load_workbook

file=Path(sys.argv[1])
source=Path(sys.argv[2])
skill=Path(sys.argv[3])
data=json.loads(source.read_text(encoding="utf8"))
samples=json.loads((file.parent/"verification/workbook_previews/ranges.json").read_text(encoding="utf8"))
if not hasattr(os,"fchmod"):
    os.fchmod=lambda fd,mode:None
roles=["--print-output","种子对照"]
for item in samples[1:]:
    roles.extend(("--print-input",item["name"]))
style=[]
for item in samples:
    n,e=item["name"],item["end"]
    style.extend(("--title",f"{n}!B2:{e}2","--gutter",f"{n}!A","--neutral-header",f"{n}!B6:{e}6"))

def run(name,*args):
    target=skill/name
    sys.argv=[str(target),str(file),*args]
    try: runpy.run_path(str(target),run_name="__main__")
    except SystemExit as exc:
        if exc.code: raise

run("set_default_font.py","--middle",*roles)
run("set_default_font.py","--middle",*roles)
run("check_style.py","--middle",*roles,*style)
run("check_formulas.py")

with ZipFile(file) as archive:
    assert archive.testzip() is None
with_file=load_workbook(file,read_only=True,data_only=True)
formula=load_workbook(file,read_only=True)
expected={(r["case"],r["seed"],r["scheme"],r["model"]):r for r in data["scores"]}
pairs=[r for r in data["scores"] if r["scheme"]=="P0_CALIBRATED_V22" and (r["case"],r["seed"],"P0_V21",r["model"]) in expected]
try:
    assert with_file.sheetnames==[x["name"] for x in samples]
    sheet=with_file["证据差值"]
    found=[]
    for row in sheet.iter_rows(min_row=7,min_col=2,max_col=10,values_only=True):
        if row[0] is None: continue
        c,s,m,old_z,new_z,dz,old_p,new_p,dp=row
        a=expected[c,s,"P0_V21",m]
        b=expected[c,s,"P0_CALIBRATED_V22",m]
        numbers=[a["logZ"],b["logZ"],b["logZ"]-a["logZ"],a["prob"],b["prob"],b["prob"]-a["prob"]]
        assert all(math.isclose(i,j,abs_tol=1e-14,rel_tol=1e-12) for i,j in zip(row[3:],numbers,strict=True))
        found.append((c,s,m))
    assert len(found)==len(set(found))==len(pairs)
    if len(data["states"])==10:
        assert len(pairs)==50
    assert all(c.data_type=="f" for r in formula["证据差值"].iter_rows(
        min_row=7,max_row=len(pairs)+6,min_col=5,max_col=10) for c in r)
    for name,key in (("独立积分","references"),("证据明细","scores"),("先验预测","predictive"),
                     ("后验参数","params"),("边界与相关性","boundaries"),("正式运行","states")):
        rows=[r for r in with_file[name].iter_rows(min_row=7,min_col=2,max_col=2,values_only=True) if r[0] is not None]
        assert len(rows)==len(data[key]),(name,len(rows),len(data[key]))
finally:
    with_file.close()
    formula.close()
print(f"Workbook passed: {len(pairs)} model pairs, {len(pairs)*6} verified references/differences, and all dataset counts.")
