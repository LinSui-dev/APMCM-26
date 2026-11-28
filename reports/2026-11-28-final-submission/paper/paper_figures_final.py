"""Draw vector figures onto the reviewed manuscript."""
import io
import json
import shutil
from pathlib import Path

import pymupdf as fitz
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from release_paths import ROOT, BUILD, RELEASE, SOURCE_FILES, register_fonts
SOURCE = BUILD / "with-events/Aapmcm26305273.pdf"
OUT = BUILD / "with-figures"
H = 841.89
register_fonts()
NAVY = colors.HexColor("#183b53")
TEAL = colors.HexColor("#187c80")
AMBER = colors.HexColor("#b7642e")
GRAY = colors.HexColor("#576c77")
LIGHT = colors.HexColor("#edf4f4")
PALE = colors.HexColor("#f5efe8")


def text(c, x, top, value, size=8, color=NAVY, font="Arial", center=False):
    c.setFillColor(color)
    c.setFont(font, size)
    if center:
        c.drawCentredString(x, H-top, value)
    else:
        c.drawString(x, H-top, value)


def box(c, x, top, width, height, title, lines, fill=LIGHT):
    c.setFillColor(fill)
    c.setStrokeColor(colors.HexColor("#a2bcbe"))
    c.roundRect(x, H-top-height, width, height, 5, fill=1, stroke=1)
    text(c, x+width/2, top+14, title, 8.2, font="ArialBold", center=True)
    for i, line in enumerate(lines):
        text(c, x+width/2, top+28+i*10, line, 7.3, color=GRAY, center=True)


def arrow(c, x1, y1, x2, y2, color=TEAL):
    c.setStrokeColor(color)
    c.setFillColor(color)
    c.setLineWidth(1.1)
    c.line(x1, H-y1, x2, H-y2)
    p=c.beginPath()
    p.moveTo(x2,H-y2)
    p.lineTo(x2-4,H-y2+2.4)
    p.lineTo(x2-4,H-y2-2.4)
    p.close()
    c.drawPath(p,fill=1,stroke=0)


def workflow(c):
    box(c, 90, 190, 88, 58, "Attachment 1", ["Optical + GF-3 HH", "Reference masks"])
    box(c, 192, 190, 91, 58, "Q1  Detection", ["Spatial holdout", "Area and errors"])
    box(c, 297, 190, 95, 58, "Q2  Fusion", ["Area-aware model", "Intensity grades"])
    box(c, 406, 190, 99, 58, "Transfer test", ["Common windows", "Sensor differences"], PALE)
    arrow(c,178,219,191,219)
    arrow(c,283,219,296,219)
    arrow(c,392,219,405,219,AMBER)
    box(c, 90, 275, 125, 61, "Q3  Hengzhou", ["Event-date reference maps", "Dated candidate masks"])
    box(c, 235, 275, 125, 61, "Q4  Exposure", ["People and road overlap", "Inspection priority"])
    box(c, 380, 275, 125, 61, "Q5  Allocation", ["Depot access and stock", "Minimum service"])
    arrow(c,215,305,234,305)
    arrow(c,360,305,379,305)
    c.setStrokeColor(AMBER)
    c.setDash(2,2)
    c.line(456,H-248,456,H-259)
    c.line(456,H-259,154,H-259)
    c.line(154,H-259,154,H-275)
    c.setDash()
    text(c, 222, 271, "Q2 score and later observations assessed against event-date maps", 7.0, color=AMBER)


def timeline(c):
    c.setStrokeColor(colors.HexColor("#b9cbd0"))
    c.setLineWidth(1)
    c.line(105,H-475,490,H-475)
    points=[(110,"6 Jul","Event map"),(230,"7 Jul","Two SAR maps"),
            (354,"12 Jul","Optical"),(481,"16 Jul","Follow-up SAR")]
    for x,date,label in points:
        c.setFillColor(TEAL if x<300 else AMBER)
        c.circle(x,H-475,3,stroke=0,fill=1)
        text(c,x,470,date,7.2,font="ArialBold",center=True)
        text(c,x,488,label,7.2,color=GRAY,center=True)
    text(c,90,499,"Dates refer to separate observations and supports; see C5–C6.",7,color=GRAY)


def service(c):
    c.saveState()
    c.translate(0, -275)
    text(c,90,406,"Effect of losing backup lanes",8.2,font="ArialBold")
    text(c,90,419,"Low stock, two depots",7.4,color=GRAY)
    c.setFillColor(colors.HexColor("#e6eeee"))
    c.roundRect(265,H-420,185,8,3,stroke=0,fill=1)
    c.roundRect(265,H-437,185,8,3,stroke=0,fill=1)
    c.setFillColor(TEAL)
    c.roundRect(265,H-420,185*.60,8,3,stroke=0,fill=1)
    c.setFillColor(AMBER)
    c.roundRect(265,H-437,185*.489797887,8,3,stroke=0,fill=1)
    text(c,174,419,"All lanes",7.6,color=GRAY)
    text(c,174,436,"Nearest only",7.6,color=GRAY)
    text(c,456,420,"60.00%",8,font="ArialBold")
    text(c,456,437,"48.98%",8,font="ArialBold")
    text(c,90,447,"Minimum town–commodity–day fill; scenario assumptions in C4.",7,color=GRAY)
    c.restoreState()


def main():
    OUT.mkdir(exist_ok=True)
    doc=fitz.open(SOURCE)
    original_count=len(doc)
    page=doc[2]
    # Preserve the existing caption and the body outside the old figure.
    page.add_redact_annot(fitz.Rect(86,184,509,359),fill=False)
    page.apply_redactions(images=2,graphics=2,text=0)
    buf=io.BytesIO()
    c=canvas.Canvas(buf,pagesize=(595.28,H))
    for i in range(original_count):
        if i==2:
            workflow(c)
        elif i==9:
            timeline(c)
        elif i==25:
            service(c)
        c.showPage()
    c.save()
    with fitz.open(stream=buf.getvalue(),filetype="pdf") as overlay:
        for i in [2,9,25]:
            doc[i].show_pdf_page(doc[i].rect,overlay,i)
    result=OUT/"Aapmcm26305273.pdf"
    doc.save(result,garbage=4,deflate=True)
    ai=BUILD/"with-events/Aapmcm26305273ai.pdf"
    with fitz.open(ai) as disclosure:
        page = disclosure.new_page(width=595.28,height=841.89)
        page.insert_text((76,85),"Additional AI-assisted figure design",fontsize=15,fontname="hebo")
        remaining = page.insert_textbox(fitz.Rect(76,105,519,200),
            "On 28 November 2026, the team requested clearer figures for the final paper. OpenAI Codex "
            "redesigned the five-question workflow, added an observation-date timeline, and visualized the "
            "existing depot-access service results. The figure values use the archived computational results, "
            "including the 60.00% and 48.98% low-stock cases. The generated paper was visually reviewed after figure placement.",
            fontsize=11,lineheight=1.4,fontname="helv")
        assert remaining >= 0
        disclosure.save(OUT/ai.name,garbage=4,deflate=True)
    print(result)


if __name__=="__main__":
    main()
