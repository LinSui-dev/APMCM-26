import io
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

import pymupdf as pdf
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from release_paths import ROOT, BUILD, RELEASE, SOURCE_FILES, register_fonts
REPO = ROOT
OUT = BUILD / "with-events"
Q3 = RELEASE / "hengzhou-event"
Q3_RESULTS = Q3 / "results"
EXTRA = 2
START_D = 27+EXTRA
TEAM = "apmcm26305273"
NAME = "A" + TEAM
W, H = 595.28, 841.89
L, R = 90, 505
register_fonts()


def para(c, text, y, size=11, leading=15, x=L, width=415, font="Body"):
    p = Paragraph(escape(text), ParagraphStyle("Body", fontName=font, fontSize=size, leading=leading))
    _, height = p.wrap(width, H)
    p.drawOn(c, x, H-y-height)
    return y+height


def head(c, i, total):
    c.setFont("Body", 10)
    c.drawString(L, H-51, "Team " + NAME)
    c.drawRightString(R, H-51, f"Page {i} of {total}")
    c.setLineWidth(.4)
    c.line(L, H-54, R, H-54)


def source_pages():
    listing = SOURCE_FILES
    pages = []
    index = []
    works = [(name, None) for name in listing]
    works += [(f"hengzhou-event/{p.name}", p) for p in sorted(Q3.glob("*.py"))]
    for name, local in works:
        if Path(name).suffix not in {".py", ".ps1", ".yaml", ".yml"}:
            continue
        source = local.read_text(encoding="utf-8-sig") if local else (REPO / name).read_text(encoding="utf-8-sig")
        if re.search(r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY|[?&]sig=[A-Za-z0-9%]{18,}", source):
            raise ValueError(f"Unreviewed secret-like string in {name}")
        lines = []
        for number, line in enumerate(source.splitlines(), 1):
            # Retain visible Unicode in source. Controls use visible escapes.
            line = line.expandtabs(4)
            line = ''.join(ch if ch.isascii() and ch.isprintable() else ch.encode("ascii", "backslashreplace").decode("ascii") for ch in line)
            width = 92
            for start in range(0, max(len(line), 1), width):
                prefix = f"{number:4d}  " if start == 0 else "    > "
                lines.append(prefix + line[start:start+width])
        display_name = name.encode("ascii", "backslashreplace").decode("ascii")
        index.append((display_name, len(pages)))
        for offset in range(0, max(len(lines), 1), 66):
            pages.append((display_name, lines[offset:offset+66], offset > 0))
    return pages, index


def main():
    OUT.mkdir(exist_ok=True)
    doc = pdf.open(REPO / "reports/APMCM-2026-A-revised.pdf")
    old_toc = doc.get_toc()
    source, index = source_pages()
    index_count = (len(index)+41)//42
    total = 26+EXTRA+index_count+len(source)
    summary = [b[4].strip().replace("\n", " ") for b in doc[0].get_text("blocks") if b[4].startswith(
        ("How much", "On 156", "The 12 July", "The follow-up"))]
    assert len(summary)==4
    summary[2] = (
        "In a 63.95 km² corridor readable in three published event-date maps, we digitize 19.28 km² of "
        "6 July inundation and 4.84 km² marked by both 7 July products. With later Sentinel observations and "
        "geographic holdout, a locally fitted model recovers more of the 6 July footprint than a frozen Q2 "
        "network. Its ranking against the VV change rule varies with boundary exclusion. On the separate "
        "16 July regional footprint, the archived radar follow-up records 38.881 km² of candidate inundation."
    )
    reference_page = doc[19].get_text()
    refs = reference_page.split("9. References",1)[1].split("APMCM 2026 Problem A  |",1)[0]
    refs += "\n[17] OpenAI Codex."
    records = re.findall(r"(?ms)^\[(\d+)\]\s+(.+?)(?=^\[\d+\]|\Z)",refs)
    assert len(records)==17
    sections = [
        (str(i)+". "+label if i<=9 else ["A. Supplementary derivations","B. Companion computational materials",
             "C1. Matched training and geographic holdout","C2. Optical change on jointly clear pixels",
             "C3. Local transfer to Sentinel observations","C4. Inspection budgets and backup routes"][i-10], page)
        for i, (_,label,page) in enumerate(old_toc,1)
    ] + [("C5. Event-date reference and optical follow-up",27),("C6. Transfer with geographic holdout",28),("D. Software and source code",START_D)]
    buf = io.BytesIO()
    c = Canvas(buf,pagesize=(W,H))
    for i in range(1,27):
        page=doc[i-1]
        whole=i in {1,2,20}
        if whole:
            for link in page.get_links():
                page.delete_link(link)
        page.add_redact_annot(pdf.Rect(0,0,W,57) if not whole else page.rect,fill=False)
        q3_text = {
            10:(376,500,"The earlier 256.501 km² direct transfer used archived GF-3 HH weights. The Q2 study fit and "
                "the reproduced coarse network are distinct. We ran the coarse fit on paired Sentinel windows "
                "(Appendix C3), and then assessed its contribution to a geographically held-out reconstruction "
                "of the 6 July inundation footprint using 12 July optical and 16 July radar imagery (Appendix C6). "
                "Published 6–7 July maps [19] locate the event-date inundation separately (Appendix C5). "
                "The optical baseline and VV rule below retain the original regional footprint for Q4–Q5."),
            12:(127,231,"At VV cutoffs of −3.5, −3.0 and −2.5 dB, 16 July candidates cover 21.522, 38.881 and "
                "87.825 km², or 0.747%, 1.349% and 3.046% of this footprint. This sweep expresses cutoff "
                "sensitivity. Q4 calibrates grades within its own 1 km grid. The middle setting feeds the "
                "exposure and allocation exercises. Appendix C5 separately gives event-date areas from public "
                "maps and later spectral observations within a documented common reservoir corridor."),
            19:(521,685,"The matched area loss effects varied across the full and coarse image scales. The supplied labels "
                "sometimes include pre-event water, which limits their interpretation as physical water gain.\n"
                "Published event-date maps show a smaller area in the two 7 July products than in the 6 July map on "
                "the same local corridor. With geographic holdout, adding the Q2 score to local spectral and radar "
                "calibration modestly reduces area error, while comparison to the VV rule varies with boundary treatment. "
                "The 16 July map remains the dated input to the regional inspection and supply exercise. Inspection "
                "coverage depends on its budget and the least-served demand depends on usable lanes as well as stock and fleet.")
        }.get(i)
        if q3_text:
            page.add_redact_annot(pdf.Rect(87,q3_text[0],508,q3_text[1]),fill=False)
        page.apply_redactions(images=2 if whole else 0,graphics=2,text=0)
        head(c,i,total)
        if q3_text:
            y=q3_text[0]
            for block in q3_text[2].split("\n"):
                y=para(c,block,y,10.5,14)+4
            assert y-4<=q3_text[1]
        if i==1:
            c.setFont("Bold",11)
            c.drawString(L,H-91,"Problem Chosen")
            c.drawRightString(R,H-91,"Team Number")
            c.setFont("Body",12)
            c.drawString(L,H-110,"A")
            c.drawRightString(R,H-110,TEAM)
            c.setFont("Bold",13)
            c.drawCentredString(W/2,H-146,"2026 APMCM Summary Sheet")
            c.setFont("Bold",17)
            c.drawCentredString(W/2,H-179,"Flood Inundation, Exposure, and")
            c.drawCentredString(W/2,H-201,"Relief Allocation in Hengzhou")
            c.setFont("Bold",12)
            c.drawCentredString(W/2,H-231,"Summary")
            y=246
            for item in summary:
                y=para(c,item,y)+8
            y=para(c,"Keywords: flood mapping, multisource fusion, spatial exposure, robust supply allocation",y+5)+8
            assert para(c,"AI-assisted study. See reference [17] and the separate AI use statement.",y)<775
        elif i==2:
            para(c,"Contents",82,16,20,font="Bold")
            for j,(label,n) in enumerate(sections):
                y=125+j*19
                c.setFont("Body",11)
                c.drawString(L,H-y,label)
                c.drawRightString(R,H-y,str(n))
                start=L+pdfmetrics.stringWidth(label,"Body",11)+6
                c.setDash(1,2)
                c.line(start,H-y+2,R-26,H-y+2)
                c.setDash()
        elif i==20:
            para(c,"9. References",81,13,18,font="Bold")
            y=108
            for number, original in records:
                s=re.sub(r"https:\s+//","https://"," ".join(original.split()))
                url=re.search(r"https?://\S+",s)
                if number=="2":
                    s="Ronneberger, O., Fischer, P., and Brox, T. U-Net: Convolutional Networks for Biomedical Image Segmentation [C]. MICCAI, LNCS 9351, 2015, pp. 234–241. https://doi.org/10.1007/978-3-319-24574-4_28."
                elif number=="16":
                    s="Sphere Association. The Sphere Handbook: Humanitarian Charter and Minimum Standards in Humanitarian Response [M]. Geneva: Sphere Association, 2018, pp. 105–107."
                elif number=="17":
                    s="OpenAI Codex, GPT-6 family, OpenAI, 2026-11-28. See the separate AI use statement."
                elif url:
                    link=url.group().rstrip(".")
                    main=s[:url.start()].rstrip()
                    date="Access attempted 2026-11-28" if number in {"9","11"} else "Accessed 2026-11-28"
                    s=f"{main} {link}. {date}."
                y=para(c,f"[{number}] {s}",y,10.5,12.1)+1.8
            y=para(c,"[18] Microsoft Planetary Computer. Sentinel-2 Level-2A. https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a. Accessed 2026-11-28.",y,10.5,12.6)
            y=para(c,"[19] Shan, S., Dai, K., Wen, N., et al. Dianjian-1 and Chinese Mini SAR Satellites for Rapid Flood Response: A Case Study of the 2026 Guangxi Flood Event [J]. Remote Sensing, 2026, 18(23), 4011. https://www.mdpi.com/2072-4292/18/23/4011.",y+2,10.1,11.6)
            y=para(c,"[20] Dongguan University of Technology Remote Sensing Laboratory. Hengzhou Liulan Reservoir emergency observations. https://eslab.dgut.edu.cn/posts/guang-xi-heng-zhou-liu-lan-shui-ku-fa-sheng. Accessed 2026-11-28.",y+2,10.1,11.6)
            assert y<802,y
        elif i==24:
            bottom=max(b[3] for b in page.get_text("blocks") if b[1]>57)
            assert para(c,"Sentinel-2 Level-2A imagery and scene classifications are hosted by Microsoft Planetary Computer [18].",bottom+12,10.5,14)<780
        c.showPage()

    from q3_supplement import render
    render(c,total,head,para,Q3_RESULTS)
    for ix in range(index_count):
        i=START_D+ix
        head(c,i,total)
        y=para(c,"D. Software and source code",81,15,18,font="Bold")+12
        if ix==0:
            y=para(c,"Python 3.12, NumPy, SciPy, Pillow, Rasterio/GDAL, PyTorch CPU, PyMuPDF and ReportLab. "
                   "PowerShell and Git support the local workflow. This listing includes the available study source and configurations "
                   "from the computational archive. Appendix B describes the historical artifacts unavailable for replay. "
                   "Line numbers and continuation markers are for reading. Non-ASCII characters outside the code font are written as Unicode escapes.",y,10.5,13)+14
        for name, offset in index[ix*42:(ix+1)*42]:
            y=para(c,f"{name}  ·  {START_D+index_count+offset}",y,8.8,11.8)+1
        assert y<780,y
        c.showPage()
    for offset,(name,lines,continued) in enumerate(source):
        head(c,START_D+index_count+offset,total)
        y=para(c,name+(" (continued)" if continued else ""),80,10,13,font="Bold")+12
        c.setFont("Mono",7)
        for line in lines:
            assert pdfmetrics.stringWidth(line,"Mono",7)<=415
            c.drawString(L,H-y,line)
            y+=10
        assert y<789
        c.showPage()
    c.save()
    with pdf.open(stream=buf.getvalue(),filetype="pdf") as overlay:
        for i in range(26):
            doc[i].show_pdf_page(doc[i].rect,overlay,i)
        doc.insert_pdf(overlay,from_page=26)
    doc.set_toc([[1,title,number] for title,number in sections])
    for j,(_,number) in enumerate(sections):
        y=125+j*19
        doc[1].insert_link({"kind":pdf.LINK_GOTO,"from":pdf.Rect(L,y-11,R,y+3),
                            "page":number-1,"to":pdf.Point(L,76)})
    doc.del_xml_metadata()
    doc.set_metadata({"title":"Flood Inundation, Exposure, and Relief Allocation in Hengzhou",
                      "author":"","subject":"","creator":"","keywords":""})
    name=OUT/(NAME+".pdf")
    doc.save(name,garbage=4,deflate=True)
    print(name,total,len(index))


def ai_disclosure():
    style = ParagraphStyle("Statement", fontName="Body", fontSize=11, leading=13.4)
    labels = ParagraphStyle("Heading", fontName="Bold", fontSize=12, leading=14, spaceBefore=7, spaceAfter=3)
    blocks = [
        ("Tool and date","OpenAI Codex, GPT-6 series, OpenAI, 28 November 2026. The conversational workspace also identifies GPT-6.2 Sol for the formatting pass. References in the revised paper identify Codex [17]."),
        ("Image and label review","Codex assisted with comparing GeoTIFF extents, plotting alternate registration overlays, and making two separate AI readings of pre-event imagery under blind codes. The team-requested audit preserved the supplied masks and recorded uncertainties. The two readings were AI-generated evaluations."),
        ("Experimental code, execution and interpretation","Codex implemented and ran paired 55-epoch reduced-resolution U-Net fits, reloaded and checked the checkpoints, fetched public Sentinel imagery, and generated the local transfer, optical support, inspection-budget and dispatch-feasibility experiments. Its analysis informed the revised abstract, Problems 1–5, letter and appendices. The original full-resolution results were retained from the supplied manuscript and identified by provenance."),
        ("Key interaction 1","Request: compare direct row/column overlays and coordinate-aligned overlays for nine named tiles and controls, then expand stratified optical-only review before opening the labels. Response: preserve the original correspondence, quantify conditional overlap on readable pre-event water, and report the disagreement and uncertain cases."),
        ("Key interaction 2","Request: use the local and Git materials to write scripts, train models, run the experiments, revise the English paper and upload the evidence. Response: the two coarse models produced test MAEs of 0.1241 and 0.1288 square kilometres per tile. The transfer experiment was reported on three windows and two dates. Backup-lane removal reduced the modeled minimum service from 60.00% to 48.98% in the low-stock case."),
        ("Key interaction 3","Request: apply the local submission rules with team number apmcm26305273 and export separate paper and AI-disclosure PDFs. Response: Codex rebuilt the summary and contents, formatted anonymous running headers and references, and included the available source code in the appendix."),
        ("Key interaction 4","Request: strengthen Problem 3 through public data, computation, training and manuscript revisions. Response: Codex found and digitized event-date maps, extracted public Sentinel bands, attempted AIRSAT quicklook registration, fitted spatially held-out calibrations, and revised the Summary, Problem 3 and supplementary evidence. The code and outputs record the actual tests."),
        ("Adoption and human edits","The source manuscript carried an AI-assisted study statement. The visible conversation confirms the topic, team number and requested workflow. The complete original interaction history and any later human edits or independent team verification were not supplied.")
    ]
    flow=[Paragraph("AI Tool Use Statement",ParagraphStyle("Title",fontName="Bold",fontSize=18,leading=24)),
          Spacer(1,9),Paragraph(f"2026 APMCM · Problem A · Team {TEAM}",style)]
    for title,body in blocks:
        flow.extend([Paragraph(title,labels),Paragraph(escape(body),style)])
    path=OUT/(NAME+"ai.pdf")
    SimpleDocTemplate(str(path),pagesize=(W,H),leftMargin=76,rightMargin=76,topMargin=63,bottomMargin=58,
                      title="AI Tool Use Statement",author="").build(flow)
    print(path)


if __name__=="__main__":
    main()
    ai_disclosure()
