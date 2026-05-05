"""Generate conceptual SAT Boolean-space visualizations.

The figures illustrate clauses, decisions, implications, resolution, and
learned clauses over a small 3-variable Boolean cube.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib import patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - registers 3D projection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.proj3d import proj_transform


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"


def configure_fonts():
    """Prefer a CJK-capable font when available so Chinese labels render correctly."""
    available_fonts = {font.name for font in fm.fontManager.ttflist}
    preferred_fonts = [
        "WenQuanYi Micro Hei",
        "Noto Sans CJK TC",
        "Noto Sans CJK SC",
        "Source Han Sans TW",
        "Microsoft JhengHei",
        "SimHei",
    ]
    for font_name in preferred_fonts:
        if font_name in available_fonts:
            plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "bg": "#08111f",
    "panel": "#0f1b2d",
    "grid": "#31445f",
    "text": "#ecf2ff",
    "muted": "#9fb3d5",
    "cube": "#8ea7d8",
    "clause": "#ff6b6b",
    "decision": "#4dabf7",
    "implication": "#51cf66",
    "resolution": "#ffd43b",
    "learn": "#c77dff",
    "satisfy": "#63e6be",
    "white": "#ffffff",
}


@dataclass(frozen=True)
class Vertex:
    a: int
    b: int
    c: int

    @property
    def xyz(self) -> tuple[int, int, int]:
        return (self.a, self.b, self.c)

    @property
    def label(self) -> str:
        return f"{self.a}{self.b}{self.c}"


class Arrow3D(FancyArrowPatch):
    """3D arrow patch projected to the active Matplotlib renderer."""

    def __init__(self, xs, ys, zs, *args, **kwargs):
        super().__init__((0, 0), (0, 0), *args, **kwargs)
        self._verts3d = xs, ys, zs

    def do_3d_projection(self, renderer=None):
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, _ = proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return np.min(zs3d)


def setup_figure(figsize=(13, 9)):
    fig = plt.figure(figsize=figsize, facecolor=COLORS["bg"], constrained_layout=True)
    return fig


def style_3d_axis(ax, title: str, subtitle: str | None = None):
    ax.set_facecolor(COLORS["panel"])
    ax.set_xlim(-0.18, 1.18)
    ax.set_ylim(-0.18, 1.18)
    ax.set_zlim(-0.18, 1.18)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=-42)
    ax.set_xlabel("a", color=COLORS["muted"], labelpad=8, fontweight="bold")
    ax.set_ylabel("b", color=COLORS["muted"], labelpad=8, fontweight="bold")
    ax.set_zlabel("c", color=COLORS["muted"], labelpad=8, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_zticks([0, 1])
    ax.tick_params(colors=COLORS["muted"], labelsize=9)
    ax.grid(True, color=COLORS["grid"], linewidth=0.5, alpha=0.5)
    ax.xaxis.pane.set_facecolor("#0b1728")
    ax.yaxis.pane.set_facecolor("#0b1728")
    ax.zaxis.pane.set_facecolor("#0b1728")
    ax.xaxis.pane.set_edgecolor(COLORS["grid"])
    ax.yaxis.pane.set_edgecolor(COLORS["grid"])
    ax.zaxis.pane.set_edgecolor(COLORS["grid"])
    ax.set_title(title, color=COLORS["text"], fontsize=14, fontweight="bold", pad=16)
    if subtitle:
        ax.text2D(
            0.5,
            0.95,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            color=COLORS["muted"],
            fontsize=10,
        )


def style_2d_axis(ax, title: str, subtitle: str | None = None):
    ax.set_facecolor(COLORS["panel"])
    ax.set_title(title, color=COLORS["text"], fontsize=15, fontweight="bold", pad=16)
    if subtitle:
        ax.text(
            0.5,
            0.98,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="top",
            color=COLORS["muted"],
            fontsize=10,
        )
    ax.tick_params(colors=COLORS["muted"])
    for spine in ax.spines.values():
        spine.set_color(COLORS["grid"])


def cube_vertices() -> list[Vertex]:
    return [Vertex(*bits) for bits in product([0, 1], repeat=3)]


def cube_edges() -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
    edges = []
    for v in product([0, 1], repeat=3):
        for axis in range(3):
            w = list(v)
            w[axis] = 1 - w[axis]
            if v[axis] == 0:
                edges.append((v, tuple(w)))
    return edges


def add_cube_edges(ax, alpha=0.55, color=None, linewidth=1.7):
    for p0, p1 in cube_edges():
        xs, ys, zs = zip(p0, p1)
        ax.plot(xs, ys, zs, color=color or COLORS["cube"], alpha=alpha, linewidth=linewidth)


def add_cube_vertices(
    ax,
    color_by_label: dict[str, str] | None = None,
    size_by_label: dict[str, int] | None = None,
    alpha_by_label: dict[str, float] | None = None,
    labels: bool = True,
):
    color_by_label = color_by_label or {}
    size_by_label = size_by_label or {}
    alpha_by_label = alpha_by_label or {}
    for vertex in cube_vertices():
        color = color_by_label.get(vertex.label, COLORS["white"])
        size = size_by_label.get(vertex.label, 68)
        alpha = alpha_by_label.get(vertex.label, 0.95)
        x, y, z = vertex.xyz
        ax.scatter([x], [y], [z], s=size, c=[color], edgecolors="#0a1020", linewidths=1.2, alpha=alpha)
        if labels:
            ax.text(
                x + 0.035,
                y + 0.025,
                z + 0.035,
                vertex.label,
                color=COLORS["text"],
                fontsize=8,
                path_effects=[pe.withStroke(linewidth=3, foreground=COLORS["bg"])],
            )


def add_face(ax, points, color, alpha=0.17, linewidth=1.5):
    collection = Poly3DCollection([points], facecolor=color, edgecolor=color, alpha=alpha, linewidth=linewidth)
    ax.add_collection3d(collection)


def add_glowing_segment(ax, p0, p1, color, linewidth=5, label=None):
    xs, ys, zs = zip(p0, p1)
    ax.plot(xs, ys, zs, color=color, linewidth=linewidth + 5, alpha=0.16, solid_capstyle="round")
    ax.plot(xs, ys, zs, color=color, linewidth=linewidth, alpha=0.95, solid_capstyle="round", label=label)


def add_arrow3d(ax, start, end, color, mutation_scale=18, linewidth=2.2):
    arrow = Arrow3D(
        [start[0], end[0]],
        [start[1], end[1]],
        [start[2], end[2]],
        mutation_scale=mutation_scale,
        lw=linewidth,
        arrowstyle="-|>",
        color=color,
        alpha=0.95,
    )
    ax.add_artist(arrow)
    return arrow


def add_legend_box(ax, lines: list[tuple[str, str]], loc=(0.03, 0.03)):
    x0, y0 = loc
    height = 0.055 * len(lines) + 0.04
    for i, (label, color) in enumerate(lines):
        y = y0 + height - 0.045 - i * 0.055
        ax.text2D(
            x0,
            y,
            f"-- {label}",
            transform=ax.transAxes,
            va="center",
            color=color,
            fontsize=9,
            path_effects=[pe.withStroke(linewidth=3, foreground=COLORS["bg"])],
        )


def save_figure(fig, filename: str):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    print(path.relative_to(ROOT))


def figure_boolean_cube_overview():
    fig = setup_figure((12, 10))
    ax = fig.add_subplot(111, projection="3d")
    style_3d_axis(
        ax,
        "Boolean Space：3 變數布林立方體",
        "a,b,c 共有 8 個 minterms；SAT 就是在剩下的頂點中找 witness",
    )
    add_cube_edges(ax, alpha=0.5)
    add_face(
        ax,
        [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)],
        COLORS["decision"],
        alpha=0.18,
        linewidth=2.0,
    )
    add_glowing_segment(ax, (0, 0, 0), (0, 0, 1), COLORS["learn"], linewidth=4)
    add_cube_vertices(
        ax,
        color_by_label={
            "001": COLORS["clause"],
            "000": COLORS["learn"],
            "101": COLORS["satisfy"],
            "111": COLORS["satisfy"],
        },
        size_by_label={"001": 180, "000": 120, "101": 150, "111": 150},
    )
    ax.text(
        0.16,
        -0.11,
        1.1,
        "Clause C=(a+b+c')\n切掉 001",
        color=COLORS["clause"],
        fontsize=11,
        path_effects=[pe.withStroke(linewidth=3, foreground=COLORS["bg"])],
    )
    ax.text(
        1.09,
        0.33,
        0.86,
        "Decision a=1\n選到這個面",
        color=COLORS["decision"],
        fontsize=11,
        path_effects=[pe.withStroke(linewidth=3, foreground=COLORS["bg"])],
    )
    ax.text(
        -0.14,
        0.0,
        0.5,
        "Learned (a+c)\n封住 a=0,c=0",
        color=COLORS["learn"],
        fontsize=11,
        path_effects=[pe.withStroke(linewidth=3, foreground=COLORS["bg"])],
    )
    ax.text(
        0.72,
        0.95,
        1.12,
        "綠色頂點：\n可能的 SAT witnesses",
        color=COLORS["satisfy"],
        fontsize=11,
        path_effects=[pe.withStroke(linewidth=3, foreground=COLORS["bg"])],
    )
    add_legend_box(
        ax,
        [
            ("紅點：被 clause 排除的 minterm", COLORS["clause"]),
            ("藍面：decision 選中的 subspace", COLORS["decision"]),
            ("紫邊：learned clause 封住的區域", COLORS["learn"]),
            ("綠點：仍可能滿足的 candidates", COLORS["satisfy"]),
        ],
    )
    save_figure(fig, "01_boolean_cube_overview.png")


def figure_clause_decision_implication_conflict():
    fig = setup_figure((16, 12))
    axes = [fig.add_subplot(2, 2, i + 1, projection="3d") for i in range(4)]

    # 1. Clause cut
    ax = axes[0]
    style_3d_axis(ax, "1) Clause = 切掉不可行點", "C=(a+b+c') 只在 001 為 false")
    add_cube_edges(ax)
    add_cube_vertices(ax, color_by_label={"001": COLORS["clause"]}, size_by_label={"001": 210})
    add_arrow3d(ax, (0.35, -0.18, 1.15), (0.03, 0.03, 1.0), COLORS["clause"])
    ax.text(
        0.38,
        -0.25,
        1.18,
        "被排除的 minterm",
        color=COLORS["clause"],
        fontsize=10,
        path_effects=[pe.withStroke(linewidth=3, foreground=COLORS["bg"])],
    )

    # 2. Decision face
    ax = axes[1]
    style_3d_axis(ax, "2) Decision = 選擇 subspace", "Decision a=1 只保留立方體的一半")
    add_cube_edges(ax, alpha=0.3)
    add_face(ax, [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], COLORS["decision"], alpha=0.24)
    add_cube_vertices(
        ax,
        color_by_label={label: COLORS["decision"] for label in ["100", "101", "110", "111"]},
        size_by_label={label: 125 for label in ["100", "101", "110", "111"]},
        alpha_by_label={label: 0.25 for label in ["000", "001", "010", "011"]},
    )
    ax.text(
        1.05,
        0.45,
        1.08,
        "search 現在限制在\n a=1 這個面",
        color=COLORS["decision"],
        fontsize=10,
        path_effects=[pe.withStroke(linewidth=3, foreground=COLORS["bg"])],
    )

    # 3. Implication
    ax = axes[2]
    style_3d_axis(ax, "3) BCP implication = 被迫縮小", "Clause (a'+b) 搭配 a=1 會強迫 b=1")
    add_cube_edges(ax, alpha=0.28)
    add_face(ax, [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], COLORS["decision"], alpha=0.12)
    add_glowing_segment(ax, (1, 1, 0), (1, 1, 1), COLORS["implication"], linewidth=6)
    add_glowing_segment(ax, (1, 0, 0), (1, 0, 1), COLORS["clause"], linewidth=3)
    add_cube_vertices(
        ax,
        color_by_label={"110": COLORS["implication"], "111": COLORS["implication"], "100": COLORS["clause"], "101": COLORS["clause"]},
        size_by_label={"110": 150, "111": 150, "100": 120, "101": 120},
        alpha_by_label={label: 0.25 for label in ["000", "001", "010", "011"]},
    )
    add_arrow3d(ax, (1.0, 0.15, 0.5), (1.0, 0.85, 0.5), COLORS["implication"], mutation_scale=20, linewidth=2.6)
    ax.text(
        0.86,
        0.55,
        1.13,
        "b=0 會違反\n(a'+b)，所以 b=1",
        color=COLORS["implication"],
        fontsize=10,
        path_effects=[pe.withStroke(linewidth=3, foreground=COLORS["bg"])],
    )

    # 4. Conflict
    ax = axes[3]
    style_3d_axis(ax, "4) Conflict = 目前 subspace 為空", "(a+c+d) 與 (a+c+d') 封住 a=0,c=0")
    add_cube_edges(ax, alpha=0.3)
    add_glowing_segment(ax, (0, 0, 0), (0, 0, 1), COLORS["clause"], linewidth=6)
    add_cube_vertices(
        ax,
        color_by_label={"000": COLORS["clause"], "001": COLORS["clause"]},
        size_by_label={"000": 170, "001": 170},
    )
    ax.text(
        -0.16,
        -0.09,
        0.55,
        "沒有任何 d 值可存活",
        color=COLORS["clause"],
        fontsize=10,
        path_effects=[pe.withStroke(linewidth=3, foreground=COLORS["bg"])],
    )
    ax.text(
        0.08,
        0.12,
        -0.16,
        "這個 conflict 可 resolve 成 learned clause (a+c)",
        color=COLORS["resolution"],
        fontsize=9,
        path_effects=[pe.withStroke(linewidth=3, foreground=COLORS["bg"])],
    )

    save_figure(fig, "02_clause_decision_implication_conflict.png")


def draw_boolean_grid(ax, title: str, d_value: int | None, blocked_cells: list[tuple[int, int]], note: str):
    style_2d_axis(ax, title, note)
    ax.set_xlim(-0.2, 2.2)
    ax.set_ylim(-0.2, 2.2)
    ax.set_aspect("equal")
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(["a=0", "a=1"], color=COLORS["muted"])
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(["c=0", "c=1"], color=COLORS["muted"])
    ax.grid(False)
    for a in [0, 1]:
        for c in [0, 1]:
            color = "#14243a"
            edge = COLORS["grid"]
            hatch = None
            if (a, c) in blocked_cells:
                color = COLORS["clause"]
                edge = COLORS["clause"]
                hatch = "////"
            rect = Rectangle((a, c), 1, 1, facecolor=color, edgecolor=edge, linewidth=2, alpha=0.65, hatch=hatch)
            ax.add_patch(rect)
            if d_value is None:
                label = f"a={a}, c={c}\n任意 d"
            else:
                label = f"a={a}, c={c}\nd={d_value}"
            ax.text(a + 0.5, c + 0.5, label, ha="center", va="center", color=COLORS["text"], fontsize=10)
    ax.set_xlabel("a", color=COLORS["muted"], fontweight="bold")
    ax.set_ylabel("c", color=COLORS["muted"], fontweight="bold")


def figure_resolution_learning_projection():
    fig = setup_figure((17, 6))
    ax1, ax2, ax3 = [fig.add_subplot(1, 3, i + 1) for i in range(3)]

    draw_boolean_grid(
        ax1,
        "Clause C1=(a+c+d)",
        d_value=0,
        blocked_cells=[(0, 0)],
        note="在 d=0 切片中，C1 排除 a=0,c=0",
    )
    draw_boolean_grid(
        ax2,
        "Clause C2=(a+c+d')",
        d_value=1,
        blocked_cells=[(0, 0)],
        note="在 d=1 切片中，C2 排除同一個 a,c 格子",
    )
    draw_boolean_grid(
        ax3,
        "Resolution 學到 (a+c)",
        d_value=None,
        blocked_cells=[(0, 0)],
        note="兩個 d 切片都不可能，因此把 d 投影消去",
    )

    for ax in (ax1, ax2, ax3):
        ax.text(
            0.5,
            -0.18,
            "紅色格子 = forbidden region",
            transform=ax.transAxes,
            ha="center",
            color=COLORS["clause"],
            fontsize=10,
        )

    fig.text(
        0.5,
        1.03,
        "Resolution：把 conflict 做幾何投影",
        ha="center",
        color=COLORS["text"],
        fontsize=20,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.98,
        "在 a=0,c=0 下，C1 與 C2 覆蓋 d 的兩種值；learned clause 直接切掉整個 column。",
        ha="center",
        color=COLORS["muted"],
        fontsize=11,
    )
    save_figure(fig, "03_resolution_learning_projection.png")


def add_flow_box(ax, xy, text, color, width=2.15, height=0.82, fontsize=10.5):
    x, y = xy
    shadow = FancyBboxPatch(
        (x + 0.04, y - 0.04),
        width,
        height,
        boxstyle="round,pad=0.035,rounding_size=0.08",
        linewidth=0,
        facecolor="#020713",
        alpha=0.35,
    )
    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.035,rounding_size=0.08",
        linewidth=1.8,
        edgecolor=color,
        facecolor="#14243a",
        alpha=0.95,
    )
    ax.add_patch(shadow)
    ax.add_patch(box)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", color=COLORS["text"], fontsize=fontsize)
    return (x + width, y + height / 2)


def add_flow_arrow(ax, start, end, color=COLORS["muted"], curve=0.0):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=18,
        linewidth=2,
        color=color,
        connectionstyle=f"arc3,rad={curve}",
        alpha=0.9,
    )
    ax.add_patch(arrow)


def figure_cdcl_flow():
    fig = setup_figure((15, 8))
    ax = fig.add_subplot(111)
    style_2d_axis(ax, "CDCL 在 Boolean Space 中搜尋", "Learning 把局部 conflict 變成全域 cut")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    boxes = {
        "space": ((0.6, 5.3), "2^n Boolean\nspace", COLORS["cube"]),
        "decision": ((3.3, 5.3), "Decision\n選 subcube", COLORS["decision"]),
        "bcp": ((6.0, 5.3), "BCP implication\n被迫縮小", COLORS["implication"]),
        "conflict": ((8.7, 5.3), "Conflict\nsubcube 為空", COLORS["clause"]),
        "analysis": ((8.7, 3.4), "Conflict analysis\nresolution cuts", COLORS["resolution"]),
        "learn": ((6.0, 3.4), "Learned clause\n新的 forbidden region", COLORS["learn"]),
        "backjump": ((3.3, 3.4), "Non-chronological\nbacktrack", COLORS["decision"]),
        "refined": ((0.6, 3.4), "Refined space\n搜尋範圍更小", COLORS["satisfy"]),
    }
    centers = {}
    for key, (xy, label, color) in boxes.items():
        x, y = xy
        add_flow_box(ax, xy, label, color)
        centers[key] = (x + 1.075, y + 0.41)

    add_flow_arrow(ax, (2.75, 5.71), (3.3, 5.71), COLORS["cube"])
    add_flow_arrow(ax, (5.45, 5.71), (6.0, 5.71), COLORS["decision"])
    add_flow_arrow(ax, (8.15, 5.71), (8.7, 5.71), COLORS["implication"])
    add_flow_arrow(ax, (9.78, 5.3), (9.78, 4.22), COLORS["clause"])
    add_flow_arrow(ax, (8.7, 3.81), (8.15, 3.81), COLORS["resolution"])
    add_flow_arrow(ax, (6.0, 3.81), (5.45, 3.81), COLORS["learn"])
    add_flow_arrow(ax, (3.3, 3.81), (2.75, 3.81), COLORS["decision"])
    add_flow_arrow(ax, (1.68, 4.22), (1.68, 5.3), COLORS["satisfy"], curve=-0.35)

    # Conceptual shrinking-space inset.
    inset = fig.add_axes([0.18, 0.08, 0.64, 0.22], facecolor=COLORS["panel"])
    inset.axis("off")
    inset.set_xlim(0, 10)
    inset.set_ylim(0, 2)
    rectangles = [
        (0.2, 0.35, 2.5, 1.2, COLORS["cube"], "原始\nspace"),
        (3.0, 0.35, 2.0, 1.2, COLORS["decision"], "加入\nclauses"),
        (5.3, 0.35, 1.55, 1.2, COLORS["learn"], "經過\nlearning"),
        (7.2, 0.35, 1.2, 1.2, COLORS["satisfy"], "candidate\nwitness"),
    ]
    for x, y, w, h, color, label in rectangles:
        inset.add_patch(Rectangle((x, y), w, h, facecolor=color, alpha=0.35, edgecolor=color, linewidth=2))
        inset.text(x + w / 2, y + h / 2, label, ha="center", va="center", color=COLORS["text"], fontsize=10)
    for start_x, end_x in [(2.7, 3.0), (5.0, 5.3), (6.85, 7.2)]:
        add_flow_arrow(inset, (start_x, 0.95), (end_x, 0.95), COLORS["muted"])
    inset.text(
        9.35,
        0.95,
        "若沒有 candidate 留下：\n得到 UNSAT proof",
        ha="center",
        va="center",
        color=COLORS["muted"],
        fontsize=10,
    )

    save_figure(fig, "04_cdcl_flow.png")


def write_output_readme():
    content = """# SAT Boolean Space Visualizations

These images were generated with `python3 scripts/visualize_sat_boolean_space.py`.

## Files

1. `01_boolean_cube_overview.png` - Boolean cube overview with clause, decision, learned cut, and candidate witnesses.
2. `02_clause_decision_implication_conflict.png` - Four-panel view of clause cuts, decisions, BCP implications, and conflicts.
3. `03_resolution_learning_projection.png` - Resolution as projecting a conflict across both values of a resolved variable.
4. `04_cdcl_flow.png` - CDCL flow from search to conflict analysis, learned clauses, and refined space.

## Conceptual takeaway

Decisions select subspaces, clauses remove forbidden minterms/subcubes, BCP forces smaller subspaces,
conflicts prove the current subspace is empty, resolution explains the conflict with fewer variables,
and learned clauses permanently cut away the impossible region.
"""
    (OUTPUT_DIR / "README.md").write_text(content, encoding="utf-8")
    print((OUTPUT_DIR / "README.md").relative_to(ROOT))


def main():
    configure_fonts()
    figure_boolean_cube_overview()
    figure_clause_decision_implication_conflict()
    figure_resolution_learning_projection()
    figure_cdcl_flow()
    write_output_readme()


if __name__ == "__main__":
    main()
