# 2026 APMCM Problem A study reference

This English LaTeX study follows the five questions of Problem A from inundation identification to relief allocation. It includes derivations, real-data experiments, sensitivity analyses, editable figures, and a letter to the Hengzhou Emergency Management Bureau. It was developed with Codex assistance for learning.

- [Study paper PDF](paper/APMCM-2026-A-study.pdf)
- [Modeling design](reports/ANALYSIS_MODELING_REPORT.md) and [results guide](reports/RESULTS_REPORT.md)
- [Verification report](reports/VERIFY_REPORT.md)
- [LaTeX entry point](paper/main.tex), [Python code](code/), [tables and metadata](results/) and [figures](figures/)

## Check or rebuild the main outputs

Run these commands from `team-study/` in an environment with Python 3.12, NumPy, pandas, Matplotlib, SciPy and XeLaTeX. Tested versions and additional dependencies are recorded in the results guide.

```text
python -B code/verify_study.py
python -B code/problem3_archive.py
python -B code/problem4.py
python -B code/problem5.py
python -B code/render_roadmap.py
python -B code/build_paper.py
```

The first command checks exported data across the five problems. Rebuilding Q4 before Q5 regenerates the ranked exposure cells used to estimate demand. The paper build runs XeLaTeX three times, then copies the finished PDF to `paper/`. The DrawIO source is editable and its PDF reads the same layout.

### Attachment experiments

The two audit commands use the frozen team archive and the bundled new-run inference tables. Clone the `share/20261127-teammate-review` branch of [APMCM-26](https://github.com/LinSui-dev/APMCM-26/tree/share/20261127-teammate-review) as a sibling directory named `APMCM-26-teammate-review` and check out commit `4550989b7b06ef1b459fb7921aab4fb6f98d176e`. Pass `--archive` to specify a different location.

```text
python -B code/problem1.py
python -B code/problem2.py
```

Replaying or training the U-Net also needs PyTorch, Pillow and the three original APMCM inner ZIP files. Use the official event download and compare hashes with the [attachment inventory](results/attachment_inventory.json). The training code accepts `--attachments` for the parent directory of `Problem A Dataset 1` and `Problem A Dataset 2`. The [Q1–Q2 report](reports/Q1_Q2.md) includes replay and training commands. [Official problem and dataset announcement](https://www.apmcm.org/detail/2514)

### Hengzhou observations and scope

See the [Q3 report](reports/Q3.md) for the public Sentinel products, the coarse expanded-footprint run and the cloud-limited optical check. That run also uses Rasterio and Requests and reads public cloud-optimized GeoTIFFs on demand. Source products and transient clips remain with their existing access and licensing terms. The Q4–Q5 models use the archived 16 July candidate to maintain a consistent footprint and date. The [Q4–Q5 report](reports/Q4_Q5.md) covers grid scoring, facility screening, and the allocation scenarios.

OpenStreetMap-derived overlays include data © OpenStreetMap contributors, licensed under the ODbL. Other data sources retain the attribution shown in the reports and paper. [OpenStreetMap copyright and licence](https://www.openstreetmap.org/copyright)
