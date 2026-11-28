"""Keep the manuscript and replace its source listing with a compact audited copy."""
import io
import re
import shutil
from pathlib import Path

import pymupdf as pdf
from reportlab.lib import colors
from reportlab.pdfgen.canvas import Canvas
from format_apmcm_q3 import REPO, Q3, TEAM, NAME, W, H, para
from release_paths import BUILD, SOURCE_FILES

CURRENT = BUILD / "with-figures"
OUT = BUILD / "final"
EVIDENCE = "reports/2026-11-28-paper-evidence/"
FIRST_CODE = 29
OMIT = {
    "analysis/preflood_water_vs_label.py",  # Rejected optical-index experiment.
    "p1-landcover-fpfn/configs/smoke.yaml",
    "p1-sar-baseline/configs/default_smoke.yaml",
    "p1-unet-fusion/configs/smoke.yaml",
    "p2-intensity/configs/smoke.yaml",
    EVIDENCE + "build_paper.py",
    EVIDENCE + "verify_release.py",
    EVIDENCE + "write_change_log.py",
    "shared/p3/p3_analysis.py",  # Superseded regional definition.
    "shared/p3/p3_smooth_test.py",
    "shared/p3/p3_variants.py",
    "shared/p3/ml_sar.py",  # Input for the superseded variants trial.
    "shared/p3/probe_north.py",
    "shared/repair_rerun_fullraster.ps1",
    "hengzhou-event/align_water_anchors.py",  # Unused exploratory registration variant.
}


def sources():
    names = SOURCE_FILES
    files = {
        name: None for name in names if Path(name).suffix in {".py", ".yaml", ".yml", ".ps1"}
    }
    files.update({f"hengzhou-event/{p.name}":p for p in sorted(Q3.glob("*.py"))})
    assert OMIT <= files.keys()
    for name, local in files.items():
        if name in OMIT:
            continue
        if local:
            content=local.read_text(encoding="utf-8-sig")
        else:
            content=(REPO / name).read_text(encoding="utf-8-sig")
        if re.search(r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY|[?&]sig=[A-Za-z0-9%]{18,}",content):
            raise ValueError(name)
        yield name,content


def ascii_text(s):
    return s.encode("ascii","backslashreplace").decode("ascii")


def code_columns(entries):
    columns=[[]]
    starts=[]
    height=60
    for name,source in entries:
        name=ascii_text(name)
        if len(columns[-1])>height-6:
            columns.append([])
        starts.append(len(columns)-1)
        columns[-1].extend([(True,name),(False,"")])
        for number,raw in enumerate(source.splitlines(),1):
            line=ascii_text(raw.expandtabs(4))
            for start in range(0,max(len(line),1),88):
                if len(columns[-1])==height:
                    columns.append([(True,name+" (continued)"),(False,"")])
                prefix=f"{number:4d} " if start==0 else "   > "
                columns[-1].append((False,prefix+line[start:start+88]))
        columns[-1].append((False,""))
        if len(columns[-1])>height:
            columns[-1].pop()
    return columns,starts


def header(c,page,total,width,height):
    c.setFont("Body",10)
    c.setFillColor(colors.black)
    c.drawString(90,height-51,"Team A"+TEAM)
    c.drawRightString(width-90,height-51,f"Page {page} of {total}")
    c.setLineWidth(.4)
    c.line(90,height-54,width-90,height-54)


def main():
    OUT.mkdir(exist_ok=True)
    entries=list(sources())
    cols,starts=code_columns(entries)
    count_index=(len(entries)+41)//42
    start_code=FIRST_CODE+count_index
    total=start_code+(len(cols)+1)//2-1
    with pdf.open(CURRENT/(NAME+".pdf")) as doc:
        original_total=len(doc)
        assert doc.get_toc()[-1][2] == FIRST_CODE
        doc.delete_pages(from_page=FIRST_CODE-1,to_page=original_total-1)
        buf=io.BytesIO()
        c=Canvas(buf,pagesize=(W,H))
        for i,page in enumerate(doc,1):
            # Replace only the page-count label. Keep the team and rule line.
            page.add_redact_annot(pdf.Rect(432,41,509,53.6),fill=False)
            page.apply_redactions(images=0,graphics=0,text=0)
            c.setFont("Body",10)
            c.drawRightString(505,H-51,f"Page {i} of {total}")
            c.showPage()
        for j in range(count_index):
            header(c,FIRST_CODE+j,total,W,H)
            y=para(c,"D. Software and source code",81,15,18,font="Bold")+12
            if j==0:
                y=para(c,"Software used in the study includes Python, NumPy, SciPy, Pillow, Rasterio/GDAL, "
                       "PyTorch, Matplotlib, OpenCV, PyMuPDF and ReportLab. The listing gives the available "
                       "source and configurations for the reported computations. It excludes draft-only tools, "
                       "superseded experiments and smoke configurations. Continuation symbols and Unicode "
                       "escapes are for legibility. Appendix B records any limitations of the historical archive.",y,10.5,13)+14
            for index in range(42*j,min(42*(j+1),len(entries))):
                name=ascii_text(entries[index][0])
                side="L" if starts[index]%2==0 else "R"
                y=para(c,f"{name}  ·  {start_code+starts[index]//2} {side}",y,8.8,11.8)+1
            assert y<780
            c.showPage()
        c.setPageSize((H,W))
        for i in range(0,len(cols),2):
            header(c,start_code+i//2,total,H,W)
            c.setStrokeColor(colors.HexColor("#d2d8da"))
            c.line(H/2,W-67,H/2,26)
            for base,column in zip((28,H/2+12),cols[i:i+2]):
                for row,(heading,line) in enumerate(column):
                    c.setFont("Mono",7.0)
                    c.setFillColor(colors.HexColor("#134853") if heading else colors.black)
                    c.drawString(base,W-73-row*8.15,line)
            c.showPage()
        c.save()
        with pdf.open(stream=buf.getvalue(),filetype="pdf") as overlay:
            for i,page in enumerate(doc):
                page.show_pdf_page(page.rect,overlay,i)
            doc.insert_pdf(overlay,from_page=FIRST_CODE-1)
        toc=doc.get_toc()
        # Removing the old D target can drop its destination and page-2 link.
        if toc[-1][1]=="D. Software and source code":
            toc[-1][2]=FIRST_CODE
        else:
            toc.append([1,"D. Software and source code",FIRST_CODE])
        doc.set_toc(toc)
        contents=doc[1]
        if not any(l.get("page")==FIRST_CODE-1 for l in contents.get_links()):
            y=125+(len(toc)-1)*19
            contents.insert_link({"kind":pdf.LINK_GOTO,"from":pdf.Rect(90,y-11,505,y+3),
                                  "page":FIRST_CODE-1,"to":pdf.Point(90,76)})
        assert len(doc)==total
        doc.save(OUT/(NAME+".pdf"),garbage=4,deflate=True)
    shutil.copyfile(CURRENT/(NAME+"ai.pdf"),OUT/(NAME+"ai.pdf"))
    print(f"{original_total} -> {total} pages, {len(entries)} source/config files")


if __name__=="__main__":
    main()
