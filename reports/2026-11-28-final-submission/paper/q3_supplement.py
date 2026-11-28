"""Typeset the event reference and geographically held-out calibration."""
import json
from reportlab.lib import colors
from reportlab.platypus import Table, TableStyle


def table(c, top, rows, widths):
    t = Table(rows,colWidths=widths)
    t.setStyle(TableStyle([
        ("FONTNAME",(0,0),(-1,-1),"Body"),("FONTNAME",(0,0),(-1,0),"Bold"),
        ("FONTSIZE",(0,0),(-1,-1),9.5),("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e9f0f0")),
        ("LINEBELOW",(0,0),(-1,0),.45,colors.black),
        ("LINEBELOW",(0,-1),(-1,-1),.45,colors.black),
        ("TOPPADDING",(0,0),(-1,-1),3.5),("BOTTOMPADDING",(0,0),(-1,-1),3.5),
        ("ALIGN",(1,0),(-1,-1),"RIGHT"),
    ]))
    _, h=t.wrap(415,842)
    t.drawOn(c,90,841.89-top-h)
    return top+h


def render(c,total,head,p,results):
    data=json.loads((results/"event_reference.json").read_text())
    evt=data[0]
    spec=json.loads((results/"optical_checks.json").read_text())
    fit=json.loads((results/"retrospective_transfer.json").read_text())
    head(c,27,total)
    y=p(c,"C5. Event-date reference and optical follow-up",80,15,19,font="Bold")+11
    y=p(c,"Shan et al. [19] published separate flood maps from Shenqi-2 on 6 July and Dianjian-1 and DP-15 "
        "on 7 July. They report 25.37, 11.46 and 10.47 km², respectively, for their downstream area. We independently "
        "digitized the visible polygon colors in Figures 3 and 6 and compared them within the common part of "
        "109.250–109.369° E, 22.881–22.934° N. This is a local corridor north of much of the archived Sentinel window.",y)+8
    y=p(c,"The printed graticules set a north-up local scale. We resampled display classes to a 20 m UTM grid, "
        "removed the scene-edge blank region and conspicuous annotation colors, and used only pixels visible in "
        "all three panels. The table measures extracted display polygons. Text, cover by other overlays and "
        "approximate geolocation affect class boundaries.",y)+10
    y=table(c,y,[["Map or overlap","Full common (km²)","Clear on 12 July (km²)"],
        ["Eligible area",f'{evt["shared_km2"]:.2f}',f'{evt["clear12_km2"]:.2f}'],
        ["6 July Shenqi-2",f'{evt["july6_km2"]:.2f}',f'{evt["july6_inside_clear12_km2"]:.2f}'],
        ["7 July Dianjian-1",f'{evt["july7_a_km2"]:.2f}',"—"],
        ["7 July DP-15",f'{evt["july7_b_km2"]:.2f}',"—"],
        ["7 July overlap of the two",f'{evt["july7_agreement_km2"]:.2f}',f'{evt["july7_agreement_inside_clear12_km2"]:.2f}']],
        [175,110,130])+6
    y=p(c,"Table C6. Areas within the common corridor. A dash indicates an individual clear-subset area is unreported.",y,9.5,12.5)+9
    c.drawImage(str(results/"event_reference_panel.png"),90,841.89-y-79,width=415,height=79,mask="auto")
    y=p(c,"Figure C3. Purple denotes the displayed class on a pre-event Sentinel-1 background. "
        "Gray denotes unavailable pixels. Late optical panel shows SCL water-class gain.",y+83,9.5,12.5)+9
    jr=[x["july6_km2"] for x in data]; sr=[x["july7_agreement_km2"] for x in data]
    y=p(c,f"Across 20-display-pixel shifts in each direction (about 200 m), the 6 July area is "
        f"{min(jr):.2f}–{max(jr):.2f} km² and the 7 July common area is {min(sr):.2f}–{max(sr):.2f} km². "
        "This checks sensitivity to map location. The common area is the intersection of two mapped results. "
        "Use both individual 7 July areas when comparing recession to 6 July.",y)+9
    s=spec["optical"][1]
    y=p(c,f"On {s['valid_km2']:.2f} km² with clear pre-event and 12 July observations, using SCL water or NDWI ≥ 0 "
        f"gives {s['baseline_water_km2']:.3f} km² baseline water, {s['new_km2']:.3f} km² gained, and "
        f"{s['net_km2']:+.3f} km² net ({s['new_pct']:.2f}% new). Gains span "
        f"{spec['optical'][2]['new_km2']:.3f}–{spec['optical'][0]['new_km2']:.3f} km² over thresholds ±0.05. "
        f"The median paired 12 July NDMI difference is {spec['median_ndmi_diff']:+.3f} across {spec['pairs']} matched 500 m "
        "blocks, giving no local evidence for a general residual wetness increase under this screen. These later observations describe "
        "post-event conditions on clear pixels.",y)
    assert y<781,y
    c.showPage()
    head(c,28,total)
    y=p(c,"C6. Transfer with geographic holdout",80,15,19,font="Bold")+11
    y=p(c,"We tested whether later observations recover parts of the published 6 July footprint in held-out longitude "
        "belts. Inputs are 12 July Sentinel-2 NDWI/NDMI, 16 July VV, its change from 4 July, and distance to "
        "pre-event water. We evaluated four methods on the same clear baseline land: a −3 dB radar rule, "
        "the frozen Q2 network, a locally fitted logistic model and the same calibration with the Q2 score added.",y)+8
    y=p(c,"We pooled 20 m inputs to 80 m for the frozen Q2 network, with overlapping tiles, pre-event RGB and "
        "the assumed B08 channel. In each of three longitude belts, calibration and cutoff selection use only the "
        "other belts, separated by at least 0.0025° longitude from the test belt. L2-penalized logistic fits use "
        "identical inputs apart from the Q2 score. Cutoffs minimize area-share error within 0.01 of the best "
        "calibration IoU. We omit pixels within 80 m of the display-mask boundary, repeat at 40 m, and calculate "
        "area MAE across the three held-out belts.",y)+10
    a,b=fit
    rows=[["Method","80 m IoU","80 m MAE","40 m IoU","40 m MAE"]]
    for lab,g,h in zip(["VV change","Frozen Q2 U-Net","Calibration","Calibration plus Q2"],a["summary"],b["summary"]):
        rows.append([lab,f'{g["iou"]:.3f}',f'{g["area_mae_km2"]:.3f}',f'{h["iou"]:.3f}',f'{h["area_mae_km2"]:.3f}'])
    y=table(c,y,rows,[151,66,66,66,66])+6
    y=p(c,f"Table C7. MAE in km² per belt. The eligible areas are {a['eligible_km2']:.2f} and "
        f"{b['eligible_km2']:.2f} km². IoU pools all held-out pixels within the corresponding support.",y,9.5,12.5)+10
    c.drawImage(str(results/"retrospective_transfer.png"),90,841.89-y-63,width=415,height=63,mask="auto")
    y=p(c,"Figure C4. At 80 m boundary exclusion, purple is reference only, orange is estimate only, "
        "green is agreement, cream is neither and gray is unscored.",y+66,9.5,12.5)+10
    y=p(c,"Adding the Q2 score reduces held-out area MAE relative to calibration without it at both exclusions. "
        "At 80 m, the VV rule retains the lowest area MAE and slightly higher IoU. At 40 m, the combined calibration "
        "leads on both metrics. This supports a modest contribution from the Q2 score to retrospective reconstruction, "
        "conditional on the sampled clear land, approximate reference and the date gap. These experiments "
        "cannot establish event-date operational accuracy or the flood maximum.",y)+10
    y=p(c,"The AIRSAT-05 quicklook was acquired on 7 July at 15:00:37 local time [20]. Feature matching and "
        "independent northern terrain registration were inconsistent by more than 1 km. We excluded it from "
        "quantitative scoring. Using the original georeferenced event-date imagery would permit a separate "
        "same-date transfer test.",y)
    assert y<781,y
    c.showPage()
