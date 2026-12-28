#!/usr/bin/env python3
"""Architecture overview with local connections, input ports, and compact TD learning."""

from pathlib import Path
import argparse
import xml.etree.ElementTree as ET


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "outputs/figures")
OUT = parser.parse_args().output_dir / "methods_architecture.svg"
OUT.parent.mkdir(parents=True, exist_ok=True)
W, H = 1750, 1130
NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)
C = {
    "ink": "#222222", "muted": "#606060", "line": "#3F3F3F",
    "panel": "#FFFFFF", "edge": "#AAAAAA",
    "blue": "#3D5C75", "blue_fill": "#F4F7FA",
    "gold": "#876724", "gold_fill": "#FFF1C4",
    "purple": "#6B547C", "purple_fill": "#F7F3F8",
    "green": "#456A52", "green_fill": "#F2F7F2",
}
root = ET.Element(f"{{{NS}}}svg", {
    "viewBox": f"25 100 {W} {H}", "width": "160mm", "height": "103.314286mm",
    "role": "img", "aria-labelledby": "title description",
})
drawing_parent = root


def el(tag, parent=None, **attrs):
    return ET.SubElement(drawing_parent if parent is None else parent,
                         f"{{{NS}}}{tag}",
                         {k.replace("_", "-"): str(v) for k, v in attrs.items()})


el("title", id="title").text = "Patient architecture overview"
el("desc", id="description").text = (
    "Patient architecture separating pre-shock prediction and action from "
    "post-shock inference and learning. Visual preprocessing supplies the "
    "observation. Retained cause counts determine the prior used for prediction "
    "and action. After the outcome, the recurrent encoder supplies a representation "
    "to the learned inference mechanism. The splitting criterion "
    "selects whether to activate a candidate cause; a labeled creation arrow "
    "links this decision to model updates. The learned approximate posterior over "
    "the retained causes supplies soft assignments for model and count updates. "
    "One shared observation decoder accompanies "
    "cause-specific shock predictions. TD error supplies critic and actor learning. "
    "Named inputs show stored counts, cause-specific shock predictions, and "
    "shared observation-decoder parameters explicitly. Inference and splitting "
    "derive their candidate-inclusive prior from the counts. "
    "The prior in the pre-shock panel is renormalized over existing causes only. "
    "Matching labels identify shared inputs; the dashed loop returns updated "
    "model quantities to retained causes for subsequent trials."
)
defs = el("defs")
for name in ("line", "blue", "gold", "purple", "green"):
    m = el("marker", parent=defs, id=f"arrow-{name}", viewBox="0 0 10 10",
           refX=9, refY=5, markerWidth=8, markerHeight=8,
           orient="auto-start-reverse", markerUnits="userSpaceOnUse")
    el("path", parent=m, d="M 0 0 L 10 5 L 0 10 Z", fill=C[name])
el("rect", x=25, y=100, width=W, height=H, fill="white")


def box(x, y, w, h, fill="white", stroke=None, dashed=False, radius=5, width=1.6):
    return el("rect", x=x, y=y, width=w, height=h, rx=min(radius, 5), fill=fill,
              stroke=stroke or C["edge"], stroke_width=width,
              **({"stroke_dasharray": "10 7"} if dashed else {}))


def txt(x, y, lines, size=29, color=None, weight=400, anchor="middle", gap=None):
    lines = [lines] if isinstance(lines, str) else lines
    t = el("text", x=x, y=y, fill=color or C["ink"],
           font_family="Liberation Sans, DejaVu Sans, sans-serif", font_size=size,
           font_weight=weight, text_anchor=anchor)
    for i, line in enumerate(lines):
        el("tspan", parent=t, x=x, dy=0 if i == 0 else gap or size * 1.28).text = line
    return t


def indexed(x, y, base, index, size=30, color=None, subsize=None):
    t = el("text", x=x, y=y, fill=color or C["ink"],
           font_family="Liberation Sans, DejaVu Sans, sans-serif", font_size=size,
           text_anchor="middle")
    el("tspan", parent=t, font_style="italic").text = base
    el("tspan", parent=t, font_size=subsize or size * 0.64,
       baseline_shift="-25%").text = index
    return t


def flow(d, color="line", dashed=False, arrow=True, width=2.0, clearance=False):
    if clearance:
        el("path", d=d, fill="none", stroke="white", stroke_width=width + 6,
           stroke_linecap="round", stroke_linejoin="round")
    attrs = {"d": d, "fill": "none", "stroke": C[color],
             "stroke_width": width, "stroke_linecap": "round",
             "stroke_linejoin": "round"}
    if dashed:
        attrs["stroke_dasharray"] = "10 8"
    if arrow:
        attrs["marker_end"] = f"url(#arrow-{color})"
    return el("path", **attrs)


# Three columns; the post-US panel includes a separate learning inset.
box(50, 245, 420, 195, fill="white", radius=20)
box(50, 490, 420, 550, fill="#F5F5F5", stroke="#999999", radius=20)
box(550, 125, 840, 315, fill=C["panel"], radius=20)
box(550, 490, 840, 680, fill=C["panel"], radius=20)
box(1470, 125, 280, 315, fill="white", radius=20)
txt(80, 285, "Inputs", size=31, weight=600, anchor="start")
txt(75, 468, "* hidden after avoidance", size=22, color=C["muted"], anchor="start")
txt(80, 535, "Latent causes", size=31, weight=600, anchor="start")
txt(580, 170, "Before the shock", size=31, weight=600, anchor="start")
txt(580, 535, "After the outcome", size=31, weight=600, anchor="start")
txt(1365, 535, "inference and learning only if approached", size=24, color=C["muted"], anchor="end")
txt(1500, 170, "Outputs", size=31, weight=600, anchor="start")

# Keep actual local data transfers. The labeled creation path conveys allocation,
# not a routing score or direct posterior input.
flow("M 865 308 H 940 V 250 H 1037", color="blue")
flow("M 940 308 V 375 H 1037", color="blue")
el("circle", cx=940, cy=308, r=4.5, fill=C["blue"])
flow("M 1335 250 H 1487", color="green")
flow("M 1335 375 H 1487", color="purple")
# Move the post-US paths with their components after removing the subtitle.
drawing_parent = el("g", transform="translate(0,-45)")
flow("M 810 690 H 862", color="blue")
flow("M 1095 690 H 1147", color="blue")
flow("M 1255 755 V 812", color="blue")
flow("M 880 925 H 1147", color="gold")
txt(1015, 912, "creates new cause", size=22, color=C["gold"])
drawing_parent = root
# The model update loop passes below B without crossing its learning inset.
flow("M 1360 865 H 1420 V 1205 H 260 V 1043", color="blue", dashed=True)

# Frozen visual preprocessing remains outside the Inputs panel.
box(80, 145, 75, 55, fill="white", stroke=C["muted"], radius=7)
el("circle", cx=136, cy=159, r=5, fill=C["muted"])
flow("M 88 190 L 107 170 L 122 183 L 134 175 L 148 191", arrow=False, width=2.0)
txt(117.5, 227, "CS image", size=23)
box(220, 135, 220, 80, fill="#F1F1F1", stroke="#888888", radius=13)
txt(330, 167, ["Frozen", "ResNet18"], size=27, weight=500, gap=34)
flow("M 157 175 H 217")
flow("M 330 217 V 230 H 360 V 262")

# Right-aligned inputs and short outgoing source ports.
box(280, 265, 160, 45, fill="white", stroke="#A3AFBB", radius=12)
txt(360, 299, "xₜ", size=33, weight=500)
box(280, 325, 160, 45, fill="white", stroke="#A3AFBB", radius=11)
txt(360, 359, "Shock sₜ*", size=25)
box(280, 385, 160, 45, fill=C["purple_fill"], stroke=C["purple"], radius=11)
txt(360, 419, "Reward rₜ", size=24, color=C["purple"])
for y, label, color in ((287.5, "xₜ", "line"),
                         (347.5, "sₜ", "line"),
                         (407.5, "rₜ", "purple")):
    flow(f"M 440 {y} H 485", color=color)
    txt(499, y + 8, label, size=24, color=C[color], anchor="start")


def cause_card(y, idx, candidate=False):
    color = C["gold"] if candidate else C["ink"]
    edge = C["gold"] if candidate else "#777777"
    box(80, y, 360, 100, fill=C["gold_fill"] if candidate else "white",
        stroke=edge, dashed=candidate, radius=14)
    indexed(145, y + 61, "z", "candidate" if candidate else idx,
            size=33, subsize=16 if candidate else 23, color=color)
    txt(250, y + 30, "Count", size=22, color=C["muted"])
    txt(372, y + 30, "P(shock)", size=22, color=C["muted"])
    if candidate:
        txt(250, y + 72, "0", size=30, color=color)
        indexed(372, y + 72, "p", "candidate", size=28, subsize=16, color=color)
    else:
        indexed(250, y + 72, "N", idx, size=30, subsize=20)
        indexed(372, y + 72, "p", idx, size=30, subsize=20)


cause_card(565, "1")
txt(260, 704, "⋮", size=34, color=C["muted"])
cause_card(725, "n")
cause_card(850, "candidate", candidate=True)
box(80, 965, 360, 65, fill=C["blue_fill"], stroke=C["blue"], radius=13)
txt(260, 993, ["Shared observation", "decoder (μ, σ)"], size=24, weight=500, gap=29)
flow("M 470 555 H 505", color="blue")
txt(519, 563, "Nₖ, pₖ", size=21, color=C["blue"], anchor="start")
flow("M 440 997 H 485", color="blue")
txt(499, 1005, "μ, σ", size=21, color=C["blue"], anchor="start")

# Pre-US components. Repeated labels identify source and destination ports.
box(595, 245, 270, 125, fill=C["blue_fill"], stroke=C["blue"])
txt(730, 295, "Prior", size=28, weight=500)
txt(730, 333, "bₜᵖʳᵉᵈ", size=29, color=C["blue"])
flow("M 555 308 H 592", color="blue")
txt(573, 295, "Nₖ", size=21, color=C["blue"])
box(1040, 200, 295, 100, fill=C["green_fill"], stroke=C["green"])
txt(1187.5, 239, ["Predicted shock", "probability"], size=27, weight=500, gap=37)
flow("M 1290 172 V 197", color="blue")
txt(1290, 160, "pₖ", size=22, color=C["blue"])
box(1040, 330, 295, 90, fill=C["purple_fill"], stroke=C["purple"])
txt(1187.5, 366, "Actor–critic", size=30, weight=500)
txt(1187.5, 400, "π (action), V (value)", size=23, color=C["muted"])
flow("M 1110 455 V 423", color="purple")
txt(1110, 480, "xₜ", size=22, color=C["purple"])
flow("M 1187 420 V 455", color="purple")
txt(1201, 459, "Vₜ", size=21, color=C["purple"], anchor="start")
box(1490, 200, 240, 100, fill="white", stroke=C["green"])
txt(1610, 260, "Freezing proxy", size=27, weight=600, color=C["green"])
box(1490, 330, 240, 90, fill="white", stroke=C["purple"])
txt(1610, 365, ["Approach", "/ avoid"], size=27, weight=500, color=C["purple"], gap=33)

# Post-US inference and allocation. Splitting changes support, not routing scores.
drawing_parent = el("g", transform="translate(0,-45)")
box(580, 625, 230, 130, fill=C["blue_fill"], stroke=C["blue"])
txt(695, 675, "LSTM encoder", size=27, weight=500)
txt(695, 718, "history hₜ", size=24, color=C["blue"])
flow("M 532 690 H 577")
txt(555, 677, "xₜ, sₜ", size=21, color=C["muted"])
box(865, 625, 230, 130, fill=C["blue_fill"], stroke=C["blue"])
txt(980, 674, ["Learned", "inference"], size=27, weight=500, gap=38)
flow("M 980 795 V 758", color="blue")
txt(980, 820, "sₜ, Nₖ, pₖ", size=21, color=C["blue"])
box(1150, 625, 210, 130, fill=C["blue_fill"], stroke=C["blue"])
txt(1255, 672, "Posterior", size=29, weight=500)
txt(1255, 710, "qₜ", size=29, color=C["blue"])
box(580, 815, 300, 135, fill=C["gold_fill"], stroke=C["gold"])
txt(730, 871, ["Cause-splitting", "criterion"], size=26, weight=500,
    color=C["gold"], gap=37)
flow("M 730 790 V 812", color="gold")
txt(730, 780, "xₜ, sₜ, Nₖ, pₖ, μ, σ", size=21, color=C["gold"])
box(1150, 815, 210, 135, fill=C["blue_fill"], stroke=C["blue"])
txt(1255, 857, ["Model + count", "updates"], size=26, weight=500, gap=36)

# Compact learning inset: TD error supplies critic and actor learning.
# RMS advantage scaling and the two losses remain in the Methods equations.
box(580, 1000, 780, 190, fill="white", stroke="#B8AABD", radius=16)
txt(1335, 1037, "if avoidance is available", size=22, color=C["muted"], anchor="end")
txt(605, 1037, "Actor–critic learning", size=27, color=C["purple"],
    weight=600, anchor="start")
box(605, 1090, 250, 75, fill=C["purple_fill"], stroke=C["purple"], radius=13)
txt(730, 1122, "TD error", size=26, weight=500, color=C["purple"])
txt(730, 1152, "δₜ", size=25, color=C["purple"])
flow("M 730 1073 V 1087", color="purple")
txt(730, 1066, "rₜ, Vₜ, Vₜ₊₁", size=21, color=C["purple"])
box(1040, 1090, 295, 75, fill=C["purple_fill"], stroke=C["purple"], radius=13)
txt(1187.5, 1120, ["Critic + actor", "update"], size=27, weight=500,
    color=C["purple"], gap=33)
flow("M 855 1127.5 H 1037", color="purple")
drawing_parent = root

ET.indent(root, space="  ")
ET.ElementTree(root).write(OUT, encoding="utf-8", xml_declaration=True)
print(OUT)
