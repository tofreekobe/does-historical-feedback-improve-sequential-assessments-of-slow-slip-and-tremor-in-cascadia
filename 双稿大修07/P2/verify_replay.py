"""Cross-check revision ledgers against unique case keys and the frozen archive."""
from pathlib import Path
import hashlib
import json
from xml.etree import ElementTree as ET
import pandas as pd
import numpy as np
from PIL import Image
from pypdf import PdfReader
import pypdfium2 as pdfium

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "互补与取证03/P2"
RESULTS = HERE / "paired_results"
FIGURE = HERE.parent / "图件/P2/Fig8"
P_COLS = ["p_minus", "p_undetermined", "p_plus"]


def main():
    manifest = json.loads((RESULTS / "input_sha256.json").read_text("utf8"))
    for rel, sig in manifest.items():
        assert hashlib.sha256((ARCHIVE / rel).read_bytes()).hexdigest() == sig, rel
    b = pd.read_csv(RESULTS/"budget_cases.csv")
    o = pd.read_csv(RESULTS/"optional_cases.csv")
    s = pd.read_csv(RESULTS/"branch_cases.csv")
    prices=pd.read_csv(RESULTS/"price_summary.csv")
    assert len(b)==15120 and len(o)==7560 and len(s)==1080 and len(prices)==48
    rows = b.query("scenario=='native' and method not in ['always_indeterminate']")
    for expr,g in rows.groupby("expr"):
        folder=ARCHIVE/"phase" if expr=="phase_matched" else ARCHIVE
        locked=pd.concat([pd.read_csv(folder/(n+".csv")) for n in ("scored_budgeted","scored_budgeted_2026")])
        locked=locked.loc[(locked.expr==expr)&(locked.group=="primary")]
        ix=["task","method","budget"]
        a=g.set_index(ix).sort_index()
        ref=locked.set_index(ix).sort_index()
        assert a.index.equals(ref.index)
        assert np.allclose(a.brier,ref.brier,atol=2e-10)
    phase = b.query("expr=='phase_matched' and scenario=='native' and budget==2 and method=='fixed'")
    assert phase.groupby(["release","valid"]).size().tolist()==[60,30,22,8]
    assert phase.query("release=='2026' and valid==1").epoch.nunique()==1
    phase_o = o.query("expr=='phase_matched' and scenario=='native' and method in ['bellman3','fixed']")
    assert phase_o.cost.sum()==0 and phase_o.submitted.sum()==0 and phase_o.capped_cost.eq(3).all()
    three=s.query("scenario=='train_query_three' and expr=='phase_matched'")
    elig=three.loc[three.eligible]
    assert elig.groupby("release").size().tolist()==[82,30]
    assert np.all(elig.donor_year < elig.year)
    assert np.all(elig.donor.str.split("_").str[2].astype(int) == elig.band)
    assert np.all(elig.donor.str.split("_").str[1] == elig.epoch.str.split("_").str[1])
    assert elig.groupby("release").changed.sum().tolist()==[26,6]
    assert np.allclose(elig.loc[elig.changed==0,"route_delta"],0,atol=1e-12)
    for prefix in ["observed","alternative"]:
        p=elig[[prefix+"_"+col for col in P_COLS]].to_numpy()
        assert np.allclose(p.sum(axis=1),1)
        label=np.array([-1,0,1]) == elig.label.to_numpy()[:,None]
        assert np.allclose(((p-label)**2).sum(axis=1),elig[prefix+"_brier"])
    assert prices.confirmed.sum()==0 and prices.submissions.sum()==0
    assert prices.loc[prices.assumed_request_price>0,"actual_requests"].sum()==0
    cheap=prices.query("method=='bellman3' and assumed_wrong_penalty==.2 and assumed_request_price==0")
    assert sorted(cheap.actual_requests)==[2,2,6,6]
    drawing=ET.parse(FIGURE.with_suffix(".svg"))
    ns="{http://www.w3.org/2000/svg}"
    assert len(drawing.findall(".//"+ns+"text"))>25 and not drawing.findall(".//"+ns+"image")
    with Image.open(FIGURE.with_suffix(".png")) as img:
        assert img.size[0]>=4000 and img.info["dpi"][0]>599
    doc=PdfReader(FIGURE.with_suffix(".pdf"));page=doc.pages[0];box=page.mediabox
    assert abs(float(box.width)*25.4/72-170)<0.02
    assert all(x.get_object()["/Subtype"]!="/Type3" for x in page["/Resources"]["/Font"].get_object().values())
    pdff=pdfium.PdfDocument(str(FIGURE.with_suffix(".pdf")));pg=pdff[0];tp=pg.get_textpage()
    width,height=pg.get_size()
    for j in range(tp.count_chars()):
        left,bottom,right,top=tp.get_charbox(j)
        assert min(left,bottom,width-right,height-top)>=-.1
    print(f"Audited {len(manifest)} input digests, all frozen primary Brier scores, outcome and price ledgers, and Fig. 8 exports.")


if __name__=="__main__":
    main()
