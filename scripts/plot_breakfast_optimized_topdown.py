#!/usr/bin/env python3
"""Plot a measurement-ready top-down map of the optimized breakfast layout."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
LAYOUT_PATH = ROOT / "results/breakfast_descriptor_transfer_v1/layouts/breakfast_random_006.json"
OUTPUT = ROOT / "results/paper_figures"

FOOTPRINTS = {"cereal": (0.172, 0.046), "milk": (0.100, 0.060)}
COLORS = {
    "cereal_cheerios": "#E9C46A",
    "cereal_froot_loops": "#E76F51",
    "chocolate_powder": "#8C5A3C",
    "milk_whole": "#5B8FF9",
    "milk_oat": "#C9A66B",
    "milk_soy": "#66B87A",
}
SHORT = {
    "cereal_cheerios": "Cheerios",
    "cereal_froot_loops": "Froot Loops",
    "chocolate_powder": "Chocolate",
    "milk_whole": "Whole milk",
    "milk_oat": "Oat milk",
    "milk_soy": "Soy milk",
}


def main():
    layout = json.loads(LAYOUT_PATH.read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, (ax, table_ax) = plt.subplots(
        1, 2, figsize=(9.2, 5.6), gridspec_kw={"width_ratios": (1.55, 1.0)}
    )

    # Valid tabletop/layout region used in the breakfast experiment.
    ax.add_patch(Rectangle((.25, -.48), .63, .96, facecolor="#F6EFE5",
                           edgecolor="#555555", linewidth=1.2, zorder=0))

    for item in layout["objects"]:
        name = item["name"]
        x, y = item["pose"][:2]
        width, depth = FOOTPRINTS[item["template"]]
        ax.add_patch(Rectangle((x - width / 2, y - depth / 2), width, depth,
                               facecolor=COLORS[name], edgecolor="#222222",
                               linewidth=1.0, zorder=3))
        ax.text(x, y, SHORT[name], ha="center", va="center", fontsize=7.2,
                weight="bold", zorder=4)
        px, py = item["pregrasp_pose"][:2]
        ax.scatter(px, py, marker="x", s=30, color="#222222", linewidth=1.0, zorder=5)
        ax.annotate("", xy=(x - width / 2, y), xytext=(px, py),
                    arrowprops={"arrowstyle": "-|>", "color": "#666666",
                                "linewidth": .8, "linestyle": "--"}, zorder=2)

    sx, sy = layout["start_pose"][:2]
    ax.scatter(sx, sy, marker="D", s=45, color="black", edgecolor="white",
               linewidth=.6, zorder=7)
    ax.text(sx + .012, sy + .018, "Nominal start", fontsize=7.5, weight="bold",
            ha="left", va="bottom")

    ax.annotate("Sawyer side\napproach +x", xy=(.35, -.405), xytext=(.255, -.405),
                ha="left", va="center", fontsize=8, weight="bold",
                arrowprops={"arrowstyle": "-|>", "color": "#222222", "linewidth": 1.2})
    ax.set_title("Optimized breakfast layout (top view)", fontsize=12,
                 weight="bold", pad=8)
    ax.set_xlim(.22, .91); ax.set_ylim(-.52, .54)
    ax.set_aspect("equal")
    ax.set_xlabel("x from Sawyer base (m)")
    ax.set_ylabel("y (m)")
    ax.set_xticks([.25, .35, .45, .55, .65, .75, .85])
    ax.set_yticks([-.4, -.2, 0, .2, .4])
    ax.grid(color="white", linewidth=1.0, alpha=.95, zorder=1)
    ax.spines[["top", "right"]].set_visible(False)

    table_ax.axis("off")
    table_ax.text(.5, .975, "Object-center coordinates", ha="center", va="top",
                  fontsize=11, weight="bold", transform=table_ax.transAxes)
    rows = []
    for item in layout["objects"]:
        x, y = item["pose"][:2]
        rows.append([SHORT[item["name"]], f"{x:.3f}", f"{y:.3f}"])
    table = table_ax.table(cellText=rows, colLabels=["Object", "x (m)", "y (m)"],
                           cellLoc="center", colLoc="center", bbox=[.02, .30, .96, .60])
    table.auto_set_font_size(False); table.set_fontsize(8.4)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#BBBBBB")
        if row == 0:
            cell.set_facecolor("#E9EEF2"); cell.set_text_props(weight="bold")
        elif col == 0:
            cell.set_facecolor("#F7F7F7")

    note = (
        "Orientation: all cartons/boxes at yaw = 0°\n"
        "Cereal footprint: 17.2 × 4.6 cm\n"
        "Milk footprint: 10.0 × 6.0 cm\n"
        "× marks the side-grasp pregrasp point\n"
        "Coordinates are object centers relative to Sawyer base.\n"
        "Layout ID: breakfast_random_006"
    )
    table_ax.text(.04, .235, note, ha="left", va="top", fontsize=8.1,
                  linespacing=1.45, transform=table_ax.transAxes,
                  bbox={"boxstyle": "round,pad=.45", "facecolor": "#F5F8FA",
                        "edgecolor": "#B8C4CC"})

    fig.subplots_adjust(left=.075, right=.985, top=.95, bottom=.11, wspace=.20)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT / "breakfast_optimized_layout_topdown"
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=400 if suffix == "png" else None,
                    bbox_inches="tight", pad_inches=.035)
    print(stem)


if __name__ == "__main__":
    main()
