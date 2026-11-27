# Paper-ready English sections — Questions 3, 4 and 5

> Draft for the 2026 APMCM Problem A paper. All numbers come from the 27 November 2026
> official rerun: `shared/p3/derived/p3_final_stats.json`, `p3_raster_extent.json`,
> `p3_threshold_sensitivity.csv`, `shared/p4/derived/p4_summary_20260716.json`,
> `p4_hypsometry.csv`, `p4_terrain.json`, `shared/p5/derived/p5_scenarios.csv`,
> `p5_plan.csv`, `p5_summary.json` and `p5_sensitivity.csv`.
> Figures already rendered: `shared/p3/figures/fig_p3_final_20260716.png`,
> `fig_p3_zoom_20260716.png`, `fig_p3_distance_decay_20260716.png`,
> `fig_p3_definitions.png`, `shared/p4/figures/fig_p4_exposure.png`,
> `fig_p4_terrain.png`, `shared/p5/figures/fig_p5_map.png`, `fig_p5_sensitivity.png`.

---

## 4. Question 3 — Transfer of the flood model to Hengzhou, Guangxi

### 4.1 Study area and satellite data

Hengzhou is a county-level city in Nanning, Guangxi, crossed by the Yujiang and its
tributaries. Between 4 and 7 July 2026 the remnant circulation of Typhoon Maysak produced
extreme rainfall over the catchment; the Liulan and Yunbiao reservoirs overtopped and
downstream townships, notably Yunbiao, were inundated.

Our study area is the 2 882.961 km² raster whose pixel-corner extent is 108.993402–
109.55471°E, 22.444138–22.90603°N (10 m UTM 49N, 5 710 × 5 049). The northern border of
the pre-event Sentinel-1 footprint runs diagonally across the county. A prior probe north
of 22.90°N retained valid data for only 54.7% of the strip, with a change signal less than
one third of that in the south; that probe was not independently rechecked in this
revision, and we restrict the analysis to the fully observed raster. Official area totals
use every valid 10 m pixel of this raster: we do not clip it at 22.90°N and we do not cut
township polygons out of it. The seat of Wuli Zhen lies outside the raster (in Qintang,
Guigang). The seat of Yunbiao Zhen sits on the northern edge, but the southern part of
that township lies inside the raster and is included in the Question 3 and 4 totals. In
Question 5, Yunbiao is dropped as a demand point and cells inside the raster are
reassigned to neighbouring towns; Wuli was not in the demand list.

We used three Sentinel-1 IW GRD RTC scenes on a common 10 m UTM 49N grid
(5 710 × 5 049 pixels): 27 June (pre-event reference), 4 July and 16 July 2026 (the latter
is the 10th day after the 6 July peak), VV and VH, converted to dB. The pre-event
optical reference is a cloud-screened mosaic of Sentinel-2 L2A on 31 May and 9 April 2026
(B02, B03, B04, B08 and the scene-classification layer), reprojected to the SAR grid; 7.2%
of the area was filled from the April acquisition and the cloud/shadow fraction was reduced
from 24.6% to below 10%.

### 4.2 Why the P1 model cannot be applied directly

Applying the P1 network unchanged to the mapped scenes gives an implausible result: after
the same morphological clean used in the definition comparison, it labels 256.501 km² as
inundated, or 8.897% of the official 2 882.961 km² study area (definition M in
`shared/p3/derived/p3_definitions.csv`). The 8.915% reported in that file is
`frac_of_valid` and uses a 2 877.132 km² valid-area denominator, not the official
study area. The predicted pattern is fragmented and hillslope-covering, and does not
follow the drainage network.

We traced this to radiometric non-transferability rather than to the model. The P1 training
labels are distributed over two sub-scenes with fundamentally different SAR baselines: the
Dongting patches have a median land backscatter of 76.23 DN and 63% of their pixels fall
below the global decision threshold of 80.76, whereas the Poyang patches have a median of
159.70 DN and only 25% fall below it. A threshold calibrated in that pooled space therefore
classifies 45% of any new scene as water. The same pathology affects the network, which
learned a "dark means water" mapping conditional on a radiometric offset that does not
exist in Sentinel-1 VV data of a different season, incidence angle and polarisation.

Two checks confirm this reading. First, multi-looking the SAR before inference (3 × 3 and
5 × 5 means in linear power) changes the detected fraction from 11.99% to only 11.74%: the
over-detection is not speckle. Second, re-mapping the scene onto the Poyang sub-scene
baseline instead of the pooled one halves the detected area (122.7 km²), which shows that
the absolute threshold, not the spatial pattern, is what fails.

### 4.3 Transfer protocol adopted

We therefore define the P3 product with a change-based rule that is invariant to the
radiometric offset, and keep the network as a cross-check:

1. **Pre-event water mask** from the cloud-screened optical mosaic, using the scene
   classification plus a negative normalised difference water index, morphological closing
   and removal of components smaller than 20 pixels: 131.019 km² (4.5% of the area).
2. **Backscatter change** Δ = VV_post − VV_pre in dB after 3 × 3 multi-looking in linear
   power, computed on the 27 June / 4 July and 27 June / 16 July pairs.
3. **New inundation** = (Δ ≤ −3 dB) ∧ (not pre-event water), 5 × 5-disk closing then
   opening, minimum mapping unit 0.25 ha, then a final removal of pre-event water and a
   second MMU filter. **Receded water** = (pre-event water) ∧ (Δ ≥ +3 dB).
4. **Threshold sensitivity**: the same official pipeline at −2.5, −3.0 and −3.5 dB.
   A smoothness-window sweep is not part of the official product and is not reported as
   an uncertainty interval.

### 4.4 Results

| Quantity | 4 July 2026 | 16 July 2026 |
| --- | --- | --- |
| New inundation (km²) | 8.55 | **38.881** |
| Share of analysed area | 0.297% | **1.349%** |
| Receded water (km²) | 9.607 | 1.691 |
| Net increase (km²) | −1.058 | **+37.189** |
| Total water after the event (km²) | 129.961 | 168.208 |
| Largest connected patch (ha) | 10.18 | 72.3 |

The 4 July acquisition predates the peak stage and indeed shows no net gain, which is a
useful internal control. The 16 July scene shows 38.881 km² of new inundation, a net
increase of 37.189 km² over the 131.019 km² of pre-event water, i.e. a 28% increase in
surface water.

Under the same official pipeline, the 16 July new-inundation area is 87.825 km² at −2.5 dB,
38.881 km² at −3.0 dB and 21.522 km² at −3.5 dB (`p3_threshold_sensitivity.csv`). The same
morphology without the final pre-flood-water removal gives 113.836, 54.585 and 31.180 km²
respectively; those figures include pre-event water and must not be combined with the
official product into a single interval. No smoothness-window range is reported. The
physical interpretation is unambiguous: the event produced **widespread, shallow,
field-scale agricultural waterlogging**, not a contiguous deep-water sheet.

### 4.5 Spatial distribution

The inundation is organised along the drainage network. Treating the mapped new inundation
as a point pattern and measuring its density relative to the area available at each distance
from the nearest pre-event water pixel gives an enrichment ratio that decays monotonically
with distance: 2.24 within 100 m, 1.54 at 100–250 m, 1.36 at 250–500 m, 1.14 at 0.5–1 km,
0.85 at 1–2 km, 0.48 at 2–5 km and 0.42 at 5–10 km. The same statistic computed for the
4 July pair is flat and close to unity (2.00 within 100 m, 0.88–1.15 elsewhere), which
confirms that the 16 July pattern is hydrological rather than a uniform seasonal drift.

The largest connected patch (72.3 ha) lies at 109.161°E, 22.694°N on the western floodplain
of the Yujiang. On the 4 July scene the largest patch is 10.18 ha at 109.286°E, 22.734°N;
the second largest is 6.88 ha.

---

## 5. Question 4 — Regional impact assessment

### 5.1 Data

| Layer | Source | Resolution / vintage |
| --- | --- | --- |
| Population | WorldPop 2020 UN-adjusted, aggregated 1 km | 1 km |
| Land cover | ESA WorldCover 10 m v200 | 10 m, 2021 |
| Road network | OpenStreetMap via Geofabrik, Guangxi free extract | vector, 2026 snapshot |
| Administrative boundary | GADM 4.1 level-3 (county); not used to clip the study area | vector |
| Terrain | Copernicus DEM GLO-30 (tile N22E109), bilinear to the flood grid | 30 m |
| Settlement locations | OSM places layer, 536 names in the area | vector |

All layers were resampled to a common 1 km analysis grid in UTM 49N aligned with the flood
mask (100 × 100 flood pixels per cell, with remainder edge blocks included, 2 958 cells,
2 882.961 km², matching the 10 m raster). Official population and exposure are sums over
every valid 10 m pixel of that raster. Source cell counts were warped (average) onto the
10 m flood grid and converted to persons per 10 m pixel using the source cell area at
22.7°N. OSM buildings and facilities were inspected but rejected: the free extract contains
only 290 building polygons in 2 882.961 km² and no hospital, clinic or shelter tag inside
the study area, so building exposure is reported in terms of the built-up class of
WorldCover instead. This limitation is stated explicitly rather than papered over.

### 5.2 Results

| Indicator | Value |
| --- | --- |
| Analysed area | 2 882.961 km² |
| New inundation | 38.881 km² (1.349%) |
| Population in the analysed area | 974 233 |
| Population exposed (10 m official) | **13 710 (1.41%)** |
| Population exposed (1 km grid check) | 13 708.3 |
| Road length in the area | 2 465.3 km |
| Road length inundated | 22.6 km (0.92%) |
| Built-up area inundated | 0.531 km² (0.42% of built-up) |
| Cropland inundated | **21.684 km² (56% of all new inundation, 3.27% of cropland)** |
| Tree cover inundated | 12.008 km² (0.65%) |
| Grassland inundated | 2.631 km² (2.13%) |

Exposed population by land-cover class: cropland 8 134, tree cover 3 432, grassland 966,
water 535, built-up 474, bare 168. Cropland is therefore both the largest sink of inundation
and the class in which most exposed people live, which is consistent with a rural,
agriculture-dominated floodplain: the event destroyed a harvest rather than a city. The
1 km grid area matches the 10 m raster exactly; its exposed-population total of 13 708.3
agrees with the official 10 m sum of 13 710 to within rounding, and Question 5 allocates
that grid total.

### 5.3 Terrain control

Superimposing the inundation on the Copernicus GLO-30 elevation model confirms that the
mapping is physically coherent. Inundated pixels have a median elevation of 80.2 m
(10th–90th percentile 56.3–131.1 m) against 97.7 m for dry land, and a median slope of
**1.59°** against **11.12°** for dry land; 78.6% of the inundated area lies below 100 m and
only 1.17% below 50 m, i.e. exactly the valley-floor and low-terrace band that the Yujiang
and its tributaries occupy. Pre-event water sits lower still (median 60.5 m). The
within-band inundation share peaks at 2.75% in the 50–60 m band (2.346% in the 60–70 m
band) and falls below 1% above 130 m, so elevation acts as a first-order control and the
mask does not extend onto hillslopes. Mean slope of the inundated surface being under 2°
is also an independent confirmation of the "shallow, field-scale waterlogging" reading
obtained from the official product in Section 4.4.

---

## 6. Question 5 — Relief commodity allocation

### 6.1 Model

We formulate allocation as a multi-warehouse, multi-commodity, multi-period mixed-integer
linear program, solved with HiGHS via SciPy (`scipy.optimize.milp`):

minimise
  c_open · Σ_s y_s  +  c_km · Σ_{s,d,k,t} w_k ℓ_{s,d} x_{s,d,k,t}  +  Σ_{d,k,t} π_k u_{d,k,t}

subject to
  Σ_s x_{s,d,k,t} + u_{d,k,t} = R_{d,k,t}                       (demand balance)
  Σ_{d,t} x_{s,d,k,t} ≤ σ Σ_{d,t} R_{d,k,t} y_s                 (inventory)
  Σ_k x_{s,d,k,t} / κ_k ≤ v_{s,d,t}                             (vehicle equivalent)
  Σ_d v_{s,d,t} ≤ N_veh                                         (fleet cap)
  y_s ∈ {0,1},  x, u, v ≥ 0                                     (domain)

Requirements R follow the Sphere minimum standards (15 L of water and 0.5 kg of food per
person per day, 0.25 tents per person, one medical kit per 50 people) applied to the
13 708.3 exposed residents allocated on the 1 km grid to 23 affected settlements (Yunbiao
dropped as a demand point by exact name; Wuli was not in the list), over a three-day
window. This grid total is consistent with the official 10 m exposure of 13 710. Travel
distances ℓ are shortest-path lengths on the OSM graph with segments within 150 m of the
mapped inundation slowed by a factor of 0.3.

Flooding is modelled as a speed penalty rather than as link deletion, and this choice is
evidence-based: of the 215 road segments that cross a watercourse, only one intersects the
mapped inundation, so the event did not sever the trunk network.

### 6.2 Results

| Scenario | Setting | Depots opened | Loadings | Unmet | Objective (CNY) |
| --- | --- | --- | --- | --- | --- |
| S1 baseline | 4 candidate depots, 12 loadings/depot/day | Hengzhou, Nayang, Pingnan | 88.4 | **0%** | 123 820 |
| S2 slow roads | S1 + inundated links at 30% speed | Hengzhou, Nayang, Pingnan | 88.4 | 0% | 125 667 (+1.49%) |
| S3 depot cut | Hengzhou, Nayang only | Hengzhou, Nayang | 72.0 (saturated) | **10.29%** | 3 099 779 |
| S4 depot cut + shortage | S3 with inventory at 30% | Hengzhou, Nayang | 53.0 | **40.0%** | 10 706 432 |

Three findings follow.

1. **Road degradation is not the binding constraint** (+1.49% cost, no additional unmet
   demand). The network is redundant; the flood damaged field tracks rather than highways.
2. **Capacity is the binding constraint, with a threshold near nine loadings per depot per
   day.** A fleet sweep gives 40.2% unmet at four loadings, 10.3% at six, 0% from nine
   onwards, while the objective keeps falling (163 964 at nine, 123 820 at twelve, 84 074 at
   eighteen) because fewer depots are needed.
3. **Cost minimisation concentrates scarcity on peripheral settlements.** Under S3, 19 of
   23 settlements still reach 99.47% service, but Fozi, Daling and Yandun fall to 3.25% and
   Pingshan to 61.44%. An equity constraint or a third forward depot is therefore
   recommended, not because the model is wrong but because efficiency and fairness diverge
   exactly at the moment capacity saturates.

---

## 7. Letter to the Hengzhou emergency management department

> To: Hengzhou Emergency Management Bureau
> Subject: Where to pre-position relief stocks for the 2026 flood season
>
> Dear colleagues,
>
> Our satellite-based assessment of the July 2026 flood, based on Sentinel-1 and Sentinel-2
> imagery and open population and road data, supports four concrete recommendations.
>
> **1. The risk is agricultural, not urban.** About 56% of the newly inundated area
> (21.684 km² of 38.881 km²) lies on cropland, and 8 134 of the 13 710 exposed residents
> live on farmland. Preparations should therefore prioritise protecting the late-rice crop
> and farm livelihoods, not only urban infrastructure. Built-up area lost to flooding was
> only 0.531 km².
>
> **2. Pre-position stocks in three places, not one.** In our optimisation the baseline plan
> opens depots at Hengzhou, Nayang and Pingnan and covers all demand within three days.
> If only the two urban depots are used, deliveries saturate and 10.29% of demand is lost; with
> a simultaneous inventory shortfall, 40.0% is lost. A forward depot in the south (Pingnan)
> is what keeps the southern townships inside the response window.
>
> **3. Plan for at least nine truck loadings per depot per day.** Below that level unmet
> demand rises steeply (10.3% at six, 40.2% at four); above it, coverage is complete and
> additional trucks only reduce cost by allowing a depot to be closed.
>
> **4. Protect the peripheral townships explicitly.** In a cost-minimising plan with only
> two depots, Fozi, Daling and Yandun receive only 3.25% of their requirement, and
> Pingshan 61.44%. We recommend a standing rule that no township falls below a minimum
> service share. The seat of Wuli Zhen lies outside the raster we could analyse; the seat
> of Yunbiao Zhen sits on the northern edge, but the southern part of that township is
> already inside the mapped totals. Yunbiao was not used as a demand point in the
> allocation. The northern reservoir-downstream area should still be covered by a
> separate contingency plan.
>
> **5. Watch the reservoirs, not only the river.** The inundation we mapped follows the
> drainage network and thins monotonically within 2 km of it, which is the signature of
> shallow overbank and field waterlogging after the Yunbiao and Liulan overtopping rather
> than of a deep river flood. Early warning should therefore combine reservoir operation
> with forecasts of rainfall over the upstream catchment.
>
> We are happy to share the maps, the affected-settlement table and the optimisation code.
>
> Yours sincerely,
> Team Aapmcm26300001

---

## 8. Limitations to state in the paper

- The study area is the fully observed 2 882.961 km² Sentinel-1 raster (pixel-corner
  extent 108.993402–109.55471°E, 22.444138–22.90603°N). Official totals use every valid
  pixel of this raster; they are not clipped at 22.90°N and are not cut to township
  polygons. The seat of Wuli Zhen lies outside the raster; the southern part of Yunbiao
  Zhen lies inside it and is included in the Question 3 and 4 totals. Question 5 drops
  Yunbiao as a demand point only.
- Official 16 July new inundation is 38.881 km² at −3 dB after close-then-open, an MMU of
  0.25 ha, and a final removal of residual pre-event water. The same pipeline gives
  87.825 km² at −2.5 dB and 21.522 km² at −3.5 dB. These are threshold sensitivities, not
  a smoothness-window range, and they must not be merged with the including-pre-flood
  figures (113.836 / 54.585 / 31.180 km²).
- The model of Question 2 is used as a cross-check, not as the primary detector, because its
  absolute radiometric calibration does not transfer to a new sensor, season and
  polarisation.
- Population is WorldPop 2020 (1 km); land cover is WorldCover 2021; road topology is an
  OSM snapshot. All three are the best open products available but are not contemporaneous
  with the event. Official exposure is the 10 m sum (13 710); the 1 km grid (13 708.3)
  is a coverage check and the allocation layer, not a second official total.
- Warehouse capacities, fleet size and penalty weights are assumptions; only fleet size was
  subjected to sensitivity analysis.
- A prior probe of coverage north of 22.90°N (54.7% valid pixels) was not independently
  rechecked in this revision.
