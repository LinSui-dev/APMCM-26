"""Export the checked-in DrawIO roadmap to PDF using its own geometry."""

from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as PlotPath


FIGURES = Path(__file__).resolve().parents[1] / "figures"


def coordinates(node, keys):
    return tuple(float(node.attrib[key]) for key in keys)


def render(source, output):
    graph = ET.parse(source).find(".//mxGraphModel")
    width, height = coordinates(graph, ("pageWidth", "pageHeight"))
    figure = plt.figure(figsize=(width / 110, height / 110))
    axes = figure.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    axes.set_axis_off()
    bounds = {}
    edges = []

    for cell in graph.findall("root/mxCell"):
        geometry = cell.find("mxGeometry")
        if geometry is None:
            continue
        flags = cell.get("style", "").strip(";").split(";")
        style = dict(entry.split("=", 1) for entry in flags if "=" in entry)
        if cell.get("edge") == "1":
            edges.append((cell, geometry, style))
            continue
        x, y, w, h = coordinates(geometry, ("x", "y", "width", "height"))
        bounds[cell.attrib["id"]] = (x, y, w, h)
        label = cell.attrib["value"].splitlines()
        font_size = float(style["fontSize"]) * 72 / 110
        if "text" in flags:
            axes.text(x, y + h / 2, label[0], va="center", fontsize=font_size,
                      color=style["fontColor"], weight="bold" if style.get("fontStyle") == "1" else "normal")
            continue
        axes.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8",
                                     facecolor=style["fillColor"], edgecolor=style["strokeColor"], linewidth=1))
        line_step = 24
        for index, line in enumerate(label):
            baseline = y + h / 2 + (index - (len(label) - 1) / 2) * line_step
            axes.text(x + w / 2, baseline, line, ha="center", va="center", fontsize=font_size,
                      color=style["fontColor"], weight="bold" if index == 0 else "normal")

    for cell, geometry, style in edges:
        if "source" in cell.attrib:
            x, y, w, h = bounds[cell.attrib["source"]]
            start = (x + w * float(style["exitX"]), y + h * float(style["exitY"]))
            x, y, w, h = bounds[cell.attrib["target"]]
            end = (x + w * float(style["entryX"]), y + h * float(style["entryY"]))
        else:
            start = coordinates(geometry.find("mxPoint[@as='sourcePoint']"), ("x", "y"))
            end = coordinates(geometry.find("mxPoint[@as='targetPoint']"), ("x", "y"))
        waypoints = [coordinates(node, ("x", "y")) for node in geometry.findall("Array/mxPoint")]
        vertices = [start, *waypoints, end]
        route = PlotPath(vertices, [PlotPath.MOVETO] + [PlotPath.LINETO] * (len(vertices) - 1))
        axes.add_patch(FancyArrowPatch(path=route, arrowstyle="-|>", mutation_scale=9,
                                       color=style["strokeColor"], linewidth=float(style["strokeWidth"]) * 72 / 110,
                                       linestyle="--" if style.get("dashed") == "1" else "-"))

    figure.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


if __name__ == "__main__":
    render(FIGURES / "fig_roadmap.drawio", FIGURES / "fig_roadmap.pdf")
