"""Check plate dimensions and editable text, then render normal and simulated print views.

Usage: python verify.py --preview-dir <empty or existing temporary review folder>
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from xml.etree import ElementTree as ET
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent
# Machado, Oliveira & Fernandes (2009), full deuteranomaly matrix in linear RGB.
M=np.array([[.367322,.860646,-.227968],[.280085,.672501,.047413],[-.011820,.042940,.968881]])

def simulate(image):
    srgb=np.asarray(image,dtype=float)/255.
    lin=np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)
    modified=np.clip(lin@M.T,0,1)
    display=np.where(modified<=.0031308,12.92*modified,1.055*modified**(1/2.4)-.055)
    return Image.fromarray(np.round(255*display).astype("uint8"))

def font_embedded(font):
    base=font.get_object()
    for descendant in base.get("/DescendantFonts",[]):
        if font_embedded(descendant):return True
    desc=base.get("/FontDescriptor")
    return bool(desc and any(key in desc.get_object() for key in ("/FontFile","/FontFile2","/FontFile3")))

def verify(preview_dir):
    texts=json.loads((HERE/"captions.json").read_text(encoding="utf8"))
    assert set(texts)==set(map(str,range(1,8)))
    hashes=json.loads((HERE/"source_sha256.json").read_text(encoding="utf8"))
    for key,value in hashes.items():
        assert hashlib.sha256((HERE.parents[2]/key).read_bytes()).hexdigest()==value,key
    audit=[]
    preview_dir.mkdir(exist_ok=True,parents=True)
    for n in range(1,8):
        name=f"Fig{n}"
        svg=ET.parse(HERE/(name+".svg")).getroot()
        count=len(svg.findall(".//{http://www.w3.org/2000/svg}text"))
        assert count>16 and not svg.findall(".//{http://www.w3.org/2000/svg}image")
        p,=PdfReader(HERE/(name+".pdf")).pages
        assert abs(float(p.mediabox.width)*25.4/72-170)<.01
        fonts=list(p["/Resources"]["/Font"].values())
        assert fonts and all(font_embedded(f) for f in fonts)
        objects=p["/Resources"].get("/XObject")
        if objects:assert all(v.get_object().get("/Subtype")!="/Image" for v in objects.get_object().values())
        with Image.open(HERE/(name+".png")) as input_image:
            dpi=input_image.info["dpi"]
            assert min(dpi)>599.9 and abs(input_image.width/600*25.4-170)<.1
            target_width=round(170/25.4*96)
            normal=input_image.convert("RGB").resize((target_width,round(input_image.height*target_width/input_image.width)),Image.Resampling.LANCZOS)
            gray=ImageOps.grayscale(normal).convert("RGB")
            alt=simulate(normal)
        sheet=Image.new("RGB",(target_width*3,normal.height+23),"white")
        for i,(im,text) in enumerate([(normal,"Colour at 170 mm / 96 ppi"),(gray,"Grayscale"),(alt,"Deuteranopia approximation")]):
            sheet.paste(im,(i*target_width,23));ImageDraw.Draw(sheet).text((i*target_width+4,2),text,fill="#34434b")
        sheet.save(preview_dir/(name+".jpg"),quality=95)
        audit.append(dict(figure=n,svg_text_objects=count,width_mm=round(float(p.mediabox.width)*25.4/72,4),
                          embedded_pdf_fonts=len(fonts),png_dpi=round(dpi[0]),checked_source_files=len(hashes)))
    (HERE/"verification.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding="utf8")
    return audit
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--preview-dir",type=Path,required=True)
    verify(parser.parse_args().preview_dir)
