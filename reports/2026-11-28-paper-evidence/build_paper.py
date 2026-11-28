"""Revise the supplied typeset manuscript while preserving equations and figures."""
import html
import csv
import io
import json
import os
from pathlib import Path

import pymupdf as pdf
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
DATA=HERE/'data'
FINAL=HERE.parent/'APMCM-2026-A-revised.pdf'
fontdir=Path(os.getenv('WINDIR','C:/Windows'))/'Fonts'
if (fontdir/'times.ttf').is_file():
    pdfmetrics.registerFont(TTFont('Paper',str(fontdir/'times.ttf')))
    pdfmetrics.registerFont(TTFont('PaperB',str(fontdir/'timesbd.ttf')))
    REG,BOLD='Paper','PaperB'
else:
    REG,BOLD='Times-Roman','Times-Bold'
W,H=595.28,841.89
L,R=90,505
NAVY=colors.HexColor('#20394a')
GRAY=colors.HexColor('#465863')

def paragraph(c,top,text,width=415,x=L,size=10.5,leading=14.6,limit=900,font=None,color=None):
    p=Paragraph(html.escape(text),ParagraphStyle('body',fontName=font or REG,fontSize=size,leading=leading,textColor=color or colors.black))
    _,h=p.wrap(width,H)
    if h>limit+0.01:raise ValueError(f'Paragraph too tall ({h:.2f}/{limit:.2f}): {text[:60]}')
    p.drawOn(c,x,H-top-h)
    return top+h

def grid(c,top,headers,rows,widths):
    data=[headers]+rows
    t=Table(data,colWidths=widths,hAlign='LEFT')
    t.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),REG),('FONTNAME',(0,0),(-1,0),BOLD),
        ('FONTSIZE',(0,0),(-1,-1),9.3),('LEADING',(0,0),(-1,-1),12),
        ('ALIGN',(1,0),(-1,-1),'RIGHT'),('ALIGN',(0,0),(0,-1),'LEFT'),
        ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7eff0')),
        ('LINEBELOW',(0,0),(-1,0),.55,NAVY),('LINEBELOW',(0,-1),(-1,-1),.4,GRAY),
        ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),
        ('LEFTPADDING',(0,0),(-1,-1),3),('RIGHTPADDING',(0,0),(-1,-1),4)]))
    _,h=t.wrap(sum(widths),H);t.drawOn(c,L,H-top-h);return top+h

def header(c,i):
    c.setFont(REG,9);c.setFillColor(GRAY)
    c.drawString(L,H-52,'APMCM 2026 Problem A  |  AI-assisted study revision [17]')
    c.drawRightString(R,H-52,f'Page {i} of 26')
    c.setFillColor(colors.black)

def title(c,text):
    return paragraph(c,80,text,font=BOLD,size=15,leading=19,color=NAVY)+12

def section(c,top,text):
    return paragraph(c,top,text,font=BOLD,size=11.5,leading=16,color=NAVY)+3

def main():
    rg=json.loads((OUT/'regional.json').read_text());nn=json.loads((OUT/'unet_fit.json').read_text())
    checks=json.loads((OUT/'unet_checks.json').read_text())
    ranks=json.loads((OUT/'rank_fit.json').read_text())
    replay=json.loads((OUT/'checkpoint_replay.json').read_text())
    with (OUT/'crossdate_occupancy.csv').open() as f: occupied=list(csv.DictReader(f))
    assert len(nn)==2 and len(rg['controls'])==2
    ctrl,area=nn
    fmt=lambda x,n=3: 'n/a' if x is None else f'{x:.{n}f}'
    pair=', '.join(f"{r['test']['mae_km2']:.3f}" for r in nn)
    delta=area['test']['mae_km2']-ctrl['test']['mae_km2']
    doc=pdf.open(DATA/'team-study.pdf');assert len(doc)==22
    toc=doc.get_toc()
    changes={
    1:[(218,552,
        f'How much land appears newly inundated, and how should that information change an inspection or delivery plan? We connect five decisions using labelled image tiles and the July 2026 flood in Hengzhou.\n'
        f'On 156 spatially held-out tiles, archived optical–radar fusion reduced area MAE from 1.1725 to 0.0774 km² per tile relative to a SAR threshold. In the original matched U-Net experiment the area penalty reduced MAE by 0.54% (0.06984 to 0.06946 km²), while pooled IoU fell from 0.86072 to 0.85910. At 32 × 32 output resolution, test MAE increased from {ctrl["test"]["mae_km2"]:.4f} to {area["test"]["mae_km2"]:.4f} km² despite a lower validation MAE. The incremental gain did not repeat across these two settings.\n'
        'The 12 July optical classification changed from clear land to water over 21.252 km² of 1,010.275 km² clear on both dates. The 16 July radar follow-up gave 38.881 km² of candidate inundation on its separate footprint. Differences in dates, coverage and sensor response preclude interpreting their difference as flood growth.\n'
        'The follow-up overlay gives 13,708 residential population equivalents and a 22.65 km road-overlap proxy. Inspecting the top 148 composite-ranked cells retains 50.12% of population overlap and 42.96% of road overlap. With two usable depots and reduced stock, the minimum town–commodity–day fill is 60.00% under full access and 48.98% when each node can use only its nearest depot. Verified alternative routes are therefore part of the replenishment decision.',10.5,14.4)],
    4:[(81,215,
        'contain 160 and 156 tiles, respectively. No block crosses splits; adjacent blocks may still be geographically close. Nine same-column labels drift about 13 SAR pixels at the eastern edge. Four have empty labels. Six neighbouring controls give identical row/column and coordinate overlays on their common domain. We retain the original row/column pairing. In a stratified random sample of 46 tiles, two blinded AI readings agreed on visible pre-event water in 17; 15 of those touched a positive label. After stratum weighting, 2.0% of the jointly delineated water pixels were positive. This conditional estimate describes easy-to-recognise interiors. All test errors use the supplied labels; physical water change is defined separately in Section 4.',10.5,14.1)],
    7:[(671,775,
        'The area-aware U-Net lowers MAE by 10.3% against archived fusion, but that comparison also changes the training procedure. The controlled comparison in Table 2 fixes the procedure and seed. The archived-to-area-aware comparison improves sparse-tile MAE by 55.9% while signed total bias changes from −6.025 to −7.107 km². Reweighting four test blocks gives a 2.5th–97.5th percentile range of [−0.0174, 0.0104] km² for the paired MAE change. Appendix C1 repeats the matched design at a coarser output resolution and provides both fitted checkpoints.',10.5,14.0)],
    8:[(304,337,
        'Against the matched control, MAE falls 0.54% and pooled IoU falls 0.00162. The four-block MAE difference spans −0.0063 to +0.0136 km² under reweighting; the sign depends on block composition.',10.1,13.8)],
    10:[(376,500,
        'The archived fusion network produced 256.501 km² of cleaned candidates on a 2,877.132 km² subset. Its GF-3 HH training intensities differ from Hengzhou Sentinel-1 VV. The full-resolution area-aware fit in Table 2 has different weights. We transferred the two new coarse fits (Appendix C1) to three common windows on 4 and 16 July. With RGB plus B08, the area-aware network and local VV rule had zero overlap in four of six window–date comparisons; the largest Jaccard was 0.083. Appendix C3 varies the encoding of the undocumented source bands. These results give little basis for regional extrapolation. We use the dated optical baseline and VV rule below for exposure; independent accuracy remains unknown.',10.5,14.1)],
    12:[(127,231,
        'The 16 July candidate area rises from 21.522 to 38.881 to 87.825 km² as the VV cutoff moves from −3.5 through −3.0 to −2.5 dB (0.747%, 1.349% and 3.046% of the footprint). These are sensitivity settings. The patch cutpoint shown in Figure 7 is a scale illustration; Q4 calibrates its own thresholds on 1 km reporting cells. The central 38.881 km² estimate underlies the exposure and allocation exercises. Appendix C2 adds a clear-support optical comparison on 12 July and documents the loss of usable coverage on 15 July.',10.5,14.0)],
    14:[(596,685,
        'At the 148-cell budget, composite screening retains 50.12% of population overlap and 42.96% of road overlap, versus 45.49% and 31.43% for flood-only ranking. The retained candidate area falls from 40.34% to 36.76%. Of the 148 baseline cells, 105 recur in all four composite weight profiles; Jaccard ranges from 0.721 to 0.805. Halving the budget changes the area comparison: composite screening then captures more of all three totals. Appendix C4 reports the full budget comparison.',10.5,14.0)],
    17:[(641,745,
        'Without a fill floor, at least one demand row goes entirely unserved in each stress scenario. In the low-stock case, weighted shortage falls from 40.00% to 37.52% as higher-priority rows receive more stock. Replacing Hengzhou with Luancheng leaves just Nayang usable in the last two scenarios and cuts the worst floor to 30.00%. Equation (21) assumes complete lanes. A separate linear program retains both depots but restricts backup routes: assigning each node only to its nearest depot cuts the low-stock floor to 48.98% (Appendix C4). The closures are scenarios; actual road access requires verification.',10.5,14.0)],
    19:[(166,392,
        '1. Date each map and publish its usable footprint. The 12 July optical comparison covered 1,010 km² jointly clear with a pre-event baseline; the two examined 15 July tiles supplied no clear surface in our window. Request event-time radar for the 6–7 July response and field reports from the northern reservoir corridor.\n'
        '2. For a 148-cell inspection budget, the composite list contains half the estimated residential overlap and 43% of the road proxy. Confirm actual occupancy and access to the four shelter schools. The 500 m neighbourhood totals include entire touched cells. Hospital geometry is missing; verify the hospital and its access independently.\n'
        '3. Before dispatch, verify each depot’s stock by commodity and each settlement’s alternate lane. With two depots, limited stock and full access, the weakest delivery row receives 60%. Removing every backup lane lowers this to 48.98% in our route stress test. Record the least-served location, commodity and day after each update.',10.5,14.0),
        (521,685,
        'The area penalty lowers full-resolution test MAE by 0.00038 km² per tile; at coarse resolution the same penalty increases test MAE despite improving validation MAE. With four held-out geographic blocks, neither comparison establishes a general advantage. Attachment labels also sometimes include pre-event water. Pixel agreement against them cannot establish event-time water gain.\n'
        'For Hengzhou, 12 July clear-surface change, 16 July radar candidates and the exposure overlay each require their own date and denominator. The three-window transfer check identifies sensitivity to target encoding and coverage. A coincident independent reference is still needed for accuracy. In planning, the benefit of ranking depends on the inspection budget, and the minimum service fraction depends on usable routes as well as stock and fleet.',10.5,14.1),
        (704,733,'Provenance. Codex assisted with the source study and the revisions marked [17], including code, computations and text. Appendix B distinguishes original and newly reproduced results.',9.6,12.6)],
    22:[(505,580,
        'The source PDF records the full-resolution fits in Table 2, the 80 m screen in Table 5 and the dispatch results in Table 8. The revision preserves these as source-reported results. The evidence directory supplies the new paired checkpoints, validation sweeps, held-out tile ledgers, optical and radar extracts, grids and lane-stress outputs for Appendix C. The full regional 10 m mask and the original Table 2 area-aware weights were unavailable for direct replay.',10.5,14.0)]}
    # Redact old text before placing the replacements, preserving the original
    # equation/vector/image objects on the remainder of each page.
    for index in range(22):
        pg=doc[index];number=index+1
        h=pg.rect.height
        pg.add_redact_annot(pdf.Rect(86,42,510,54),fill=False)
        for top,bot,_,_,_ in changes.get(number,[]):
            pg.add_redact_annot(pdf.Rect(87,top,508,bot),fill=False)
        pg.apply_redactions(images=0,graphics=0,text=0)
        buf=io.BytesIO();can=Canvas(buf,pagesize=(W,H));header(can,number)
        for top,bot,text,size,leading in changes.get(number,[]):
            y=top
            for s in text.split('\n'):
                y=paragraph(can,y,s,size=size,leading=leading,limit=bot-y)+3
        if number==2:
            for i,txt in enumerate(['C1. Matched training and geographic holdout','C2. Optical water-class change on common support',
                                    'C3. Local transfer to Sentinel observations','C4. Inspection budgets and backup routes']):
                yy=282+i*15;can.setFont(REG,10.5);can.drawString(L,H-yy,txt);can.drawRightString(R,H-yy,str(23+i))
        if number==20:
            paragraph(can,641,'[17] OpenAI. Codex, GPT-6 family, 28 November 2026. AI-assisted revision, experimental code and computational checks in Appendix C.',size=9.5,leading=13)
        can.save()
        with pdf.open(stream=buf.getvalue(),filetype='pdf') as layer:pg.show_pdf_page(pg.rect,layer,0)
    buffer=io.BytesIO();c=Canvas(buffer,pagesize=(W,H))
    header(c,23);y=title(c,'C1. Matched training and geographic holdout')
    y=paragraph(c,y,'Can the area term improve area estimation when the input resolution changes? We trained the original 488,289-parameter five-channel U-Net twice from seed 42 on the frozen 684/160/156 split. Each 8 × 8 native block supplies its mean input values and fractional positive label, giving 32 × 32 logits per tile. The coarse predictor is constant across each native block. Pixel counts, soft Dice and area are therefore evaluated against all native pixels. Reference and prediction areas retain their respective georeferencing.')+13
    y=paragraph(c,y,'Both runs use AdamW (0.001, weight decay 0.0001), cosine decay over 55 epochs, batches of 12, and shared flips and quarter-turns per batch. Only the coefficient of the area loss changes. The best validation IoU at 0.5 selects the checkpoint. Among cutoffs 0.10–0.90 in steps of 0.025, we minimize validation MAE within 0.005 of the best validation IoU. Coarse and full-resolution fits have different prediction supports. The historical holdout was already known; the new runs are a retrospective check.')+14
    y=section(c,y,'Table C1. Coarse U-Net results on the same 156 test tiles')
    y=grid(c,y,['Area weight','Epoch','Cutoff','IoU','MAE (km²/tile)','Bias (km²)'],[[str(r['penalty']),str(r['epoch']),fmt(r['cut']),fmt(r['test']['iou'],4),fmt(r['test']['mae_km2'],4),fmt(r['test']['bias_km2'],2)] for r in nn],[73,44,57,50,104,87])+12
    lo,hi=checks['range_2_5_to_97_5_km2']
    y=paragraph(c,y,f'The paired MAE difference (area minus control) is {delta:+.4f} km² per tile. Pooling the tiles in each of 256 ordered four-block draws with replacement gives a 2.5th–97.5th percentile range of [{lo:+.4f}, {hi:+.4f}]. On the 29 sparse positive tiles, MAE is {replay[0]["sparse_mae_km2"]:.4f} and {replay[1]["sparse_mae_km2"]:.4f} km², respectively. The fixed Equation (7) cutpoints yield {replay[0]["wrong_grade"]} and {replay[1]["wrong_grade"]} grade errors. Comparing Table C1 to Table 2 confounds spatial resolution with implementation.')+12
    y=section(c,y,'A simpler cross-sensor comparator')
    y=paragraph(c,y,f'An additional 512-bin lookup model uses within-tile octiles of the pre-event green channel, post-event radar intensity and a rounded 5 × 5 local mean of radar octile codes. BCE, soft Dice and the optional area term are calculated from tile histograms; logits have a small quadratic penalty. Both fits used the fixed 400-iteration L-BFGS budget. Without/with the area term, test IoU was {ranks[0]["test"]["iou"]:.3f}/{ranks[1]["test"]["iou"]:.3f} and MAE was {ranks[0]["test"]["mae_km2"]:.3f}/{ranks[1]["test"]["mae_km2"]:.3f} km². Ranks discard absolute brightness and may suppress between-tile water differences. This comparator alone is a weak source-domain segmenter.')
    assert y<783;c.showPage()
    header(c,24);y=title(c,'C2. Optical change on jointly clear pixels')
    y=paragraph(c,y,'We paired Sentinel-2 L2A scene classifications on the 20 m grid of the archived rectangle (UTM 49N). The rectangular sample covers 2,882.408 km² after trimming a partial row. Two granules (49QCE and 49QCF) were used on each date. We retained classes 4, 5 and 6 as clear, with class 6 denoting water. At each pixel 31 May takes precedence; 9 April fills gaps. Only pixels also clear on the comparison date enter the change assessment. A new water-class pixel moved from class 4 or 5 to class 6.')+12
    y=grid(c,y,['July date','Observed','Clear','Joint clear','Land to water','Water to land'],[['12','1,727.663','1,084.027','1,010.275','21.252','0.555'],['15','1,746.876','0.000','0.000','n/a','n/a']],[54,72,63,74,76,76])+9
    y=paragraph(c,y,'Table C2. All entries are km². Observed means a nonzero SCL value. In the jointly clear July 12 subset, baseline water occupies 35.565 km². A missing change estimate on July 15 reflects the absence of jointly clear pixels.')+8
    c.drawImage(str(OUT/'optical_map.png'),L,H-y-219,width=248,height=219)
    paragraph(c,y+9,'12 July 2026',width=142,x=351,font=BOLD)
    for j,(col,label) in enumerate([('#d2d2d0','Outside common support'),('#f6f4e7','Stable clear land'),('#2a5e8b','Retained water'),('#009170','Land to water'),('#c8793c','Water to land')]):
        yy=y+42+j*24;c.setFillColor(colors.HexColor(col));c.rect(351,H-yy,10,10,fill=1,stroke=0);c.setFillColor(colors.black);c.setFont(REG,9);c.drawString(367,H-yy+1,label)
    y+=230
    y=paragraph(c,y,'Figure C1. North is up. The rectangle spans 57.10 km east–west and 50.48 km north–south. Pale gray covers both cloud-affected and unavailable observations. The 21.252 km² transition is conditional on this support. Seasonal changes, irrigation and classification error may contribute to apparent water gain.')+12
    y=paragraph(c,y,f'For a same-footprint cross-date check, {occupied[0]["cells"]} complete 500 m cells were clear at all 625 optical samples (195.5 km²). In these cells the 12 July optical gain totals 1.057 km² and the 16 July radar candidate totals 3.273 km². Occupancy Jaccard is 34/317 = 0.107 for any positive area and 17/253 = 0.067 at a minimum 0.25 ha per cell. These are grid-occupancy comparisons four days apart. The 10 July screen in Table 5 uses another window and resolution. The three dates do not locate the event peak.')
    assert y<783;c.showPage()
    header(c,25);y=title(c,'C3. Local transfer to Sentinel observations')
    y=paragraph(c,y,'We froze the attachment-trained weights and cutoffs for a 4 July lead-up and a 16 July follow-up. Three 2.56 km squares cover the archived largest follow-up cluster, the rectangle centre and its northwest quarter point. Clear April/May optical bands and each date’s VV in dB are clipped at the local valid 2nd/98th percentiles, scaled to [0,1] and median-filled outside support before pooling. This transformation cannot remove differences between GF-3 HH and Sentinel-1 VV.')+9
    y=paragraph(c,y,'Both masks use common pre-event land, two-pixel edge exclusion, radius-two closing/opening and a 25-pixel minimum component. The VV rule uses a −3 dB drop in 3 × 3 mean linear power from 27 June; all three acquisitions use ascending relative orbit 157. Local baseline water is SCL 6 or green above NIR. Shared exclusion and cleaning can increase agreement. The table assumes B08 in the unknown fourth source slot.')+9
    both_dates=[r for r in checks['transfer'] if r['penalty']==2 and r['encoding'] in ['RGB_NIR','unobserved']]
    transfer=[r for r in both_dates if r['date']=='20260716']
    y=grid(c,y,['July','Window','Land (km²)','U-Net','VV rule','Intersection','Jaccard'],[[r['date'][-2:],r['case'].title(),fmt(r['support_km2']),fmt(r['filtered_km2']),fmt(r['change_km2']),fmt(r['intersection_km2']),fmt(r['jaccard'])] for r in both_dates],[29,60,72,58,57,77,62])+6
    y=paragraph(c,y,'Table C3. Areas are km². Jaccard is intersection divided by union on the same date, grid and land mask. An empty union gives an undefined Jaccard. No Hengzhou labels enter these comparisons.',size=9.5,leading=12.5)+10
    for i,r in enumerate(transfer):
        suffix='' if r['case']=='hotspot' else '_'+r['case']
        if (OUT/f'unet_overlap{suffix}.png').exists():c.drawImage(str(OUT/f'unet_overlap{suffix}.png'),L+143*i,H-y-118,118,118)
        c.setFont(BOLD,9);c.drawString(L+143*i,H-y-131,r['case'].title())
    y+=143
    y=paragraph(c,y,'Figure C2. The 16 July windows share a scale. Gray = excluded; cream = neither; blue = U-Net only; orange = VV rule only; green = both. North is up. The stored masks preserve the exact grid.',size=9.5,leading=12.5)+9
    primary=transfer[0];sensitivity=[r for r in checks['transfer'] if r['date']=='20260716' and r['case']=='hotspot' and r['penalty']==2]
    y=paragraph(c,y,f'On the hotspot, the U-Net predicts {fmt(primary["filtered_km2"])} km² after filtering. Reversing the RGB order or replacing the fourth band by a constant changes the candidate area across encodings to {min(r["filtered_km2"] for r in sensitivity):.3f}–{max(r["filtered_km2"] for r in sensitivity):.3f} km². The simpler rank model gives {rg["chip"]["rank_km2"]:.3f} km² here. These local diagnostics cannot replace the archived 38.881 km² regional estimate or establish pixel accuracy. A same-date independent mapped reference would be needed for that.')
    assert y<783;c.showPage()
    header(c,26);y=title(c,'C4. Inspection budgets and backup routes')
    y=paragraph(c,y,'We ranked the archived 2,958 cells with Equation (15) and with its flood-only terms. Ties use row then column. Each retained percentage divides by the regional total of the same variable. Doubling and halving the 148-cell budget reveal how the inspection policy changes the trade-off.')+8
    y=grid(c,y,['Cells','Ranking','Population (%)','Road proxy (%)','Area (%)'],[[str(r['budget']),r['method'],fmt(r['population_pct'],2),fmt(r['road_pct'],2),fmt(r['area_pct'],2)] for r in rg['budgets']],[43,78,108,106,80])+9
    y=paragraph(c,y,'Table C4. Composite ranking retains more residential and road overlap at every tested budget. Its area advantage at 74 cells reverses at 148 and 296. These are overlaps on the follow-up map, not observations of road closure or population displacement.')+13
    y=section(c,y,'Can an accessible depot actually reach each node?')
    y=paragraph(c,y,'We held exposure, commodity demands and the two-depot fleet fixed. Each of the 23 nodes starts with a lane to Hengzhou and to Nayang. We retained its nearer lane and removed 0, 6, 12 or all 23 backup lanes, in descending great-circle distance of the backup. For each pattern we maximized the worst positive town–commodity–day fill under Equations (18)–(20), with missing-lane flows fixed at zero. This experiment asks about service feasibility only. It leaves cost and secondary shortage optimization aside.')+8
    lanes=rg['lanes']
    y=grid(c,y,['Backup lanes removed','Usable lanes','55% stock / depot','30% stock / depot'],[[str(a['removed_backup_lanes']),str(a['active_lanes']),fmt(a['minimum_fill_pct'],2)+'%',fmt(b['minimum_fill_pct'],2)+'%'] for a,b in zip(lanes[:4],lanes[4:])],[114,74,111,116])+9
    y=paragraph(c,y,'Table C5. The full-lane solutions agree with Equation (21). Keeping only the nearest lane lowers the minimum fill from 68.06% to 55.56% with nominal stock, and from 60.00% to 48.98% when stock is tighter. Each node still has a route; loss of pooling across depots is sufficient to lower service. Closures are hypothetical and distances are straight-line proxies. Dispatchers need time-stamped road and stock reports to interpret the bound operationally.')
    assert y<783;c.showPage();c.save()
    with pdf.open(stream=buffer.getvalue(),filetype='pdf') as appendix:doc.insert_pdf(appendix)
    doc.set_toc(toc+[[1,title,i] for i,title in enumerate(['Matched training and geographic holdout','Optical change on jointly clear pixels','Local transfer to Sentinel observations','Inspection budgets and backup routes'],23)])
    meta=doc.metadata;meta['title']='Flood Inundation, Exposure, and Relief Allocation in Hengzhou — Revised Study';doc.set_metadata(meta)
    doc.save(FINAL,garbage=4,deflate=True);doc.close()
    print(FINAL)
if __name__=='__main__':main()
