"""Draw the eight panels of Figures 2 and 3 of the paper from the results that ``der_safeagent verify`` has recomputed.

    python -m der_safeagent verify --output outputs/verify
    python scripts/make_figures.py outputs/verify/results.json outputs/figures

Writes one PDF file per panel, Figure_2a.pdf to Figure_3d.pdf, as in the paper. Needs matplotlib (pip install ".[figures]").
Every bar carries its value, so the panels can be compared with outputs/verify/exhibits/fig_2.csv and fig_3.csv. The paper
uses the font Liberation Sans; without it another font is taken and the panels look slightly different.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    import matplotlib
except ImportError as exc:
    raise SystemExit("Install the figure dependencies with python -m pip install '.[figures]'") from exc

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, LIGHT, GREY = "#257de0", "#9dc8f7", "#8c8c8c"
# Choose the first installed font once, avoiding a warning for every missing fallback on every label.
AVAILABLE = {font.name for font in matplotlib.font_manager.fontManager.ttflist}
FONT = next((name for name in ("Liberation Sans", "Arial") if name in AVAILABLE), "DejaVu Sans")
STYLE = {"pdf.fonttype": 42, "font.family": FONT, "font.size": 7.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.color": SOFT,
         "ytick.color": INK, "text.color": INK, "axes.labelcolor": SOFT, "axes.titlecolor": INK, "hatch.linewidth": 0.7}
WIDTH, LEFT, RIGHT, TOP, BOTTOM = 3.08, 1.12, 0.06, 0.25, 0.36                      # inches; equal for all panels, so that their axes line up


def save(path: Path, labels, values, colours, title, unit, limit, shown, height, hatches=None, ticks=None) -> Path:
    """One panel: horizontal bars from zero with the value at the end of each bar."""
    y, hatches = list(range(len(values)))[::-1], hatches or [None] * len(values)
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes((LEFT / WIDTH, BOTTOM / height, (WIDTH - LEFT - RIGHT) / WIDTH, (height - TOP - BOTTOM) / height))
    for yy, v, colour, hatch in zip(y, values, colours, hatches):
        ax.barh(yy, v, height=0.56, color=colour, hatch=hatch, edgecolor=BLUE if hatch else "none", linewidth=0.0, zorder=3)
        ax.text(v + limit * 0.02, yy, shown(v), va="center", ha="left", fontsize=7.2, zorder=5)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, limit)
    ax.set_ylim(-0.6, len(values) - 0.4)
    ax.set_xticks(ticks)
    ax.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, pad=2.5)
    ax.set_xlabel(unit, fontsize=7.2, labelpad=2)
    fig.text(0.01, 1 - 0.04 / height, title, ha="left", va="top", fontsize=7.8, fontweight="bold")
    fig.savefig(path, metadata={"Creator": "make_figures.py", "Producer": None, "CreationDate": None})
    plt.close(fig)
    return path


def curtailment(results: dict, folder: Path) -> list[Path]:
    """Figure 2: second closed loop."""
    loop = results["closed_loops"]["second"]
    means, control = loop["mean_curtailment_kwh"], loop["benign_control"]
    arms = (("Direct", "direct"), ("Policy, Policy+LLM", "policy"), ("Policy, warning gate", "policy_dupwarn"), ("Policy, fixed order", "policy_class_order"))
    if any(m["policy"] != m["policy_llm"] for m in means.values()):
        raise SystemExit("the policy with and without the adviser differ: the shared label of Figure 2 would be wrong")
    labels, colours = [a for a, _k in arms], [GREY, BLUE, BLUE, BLUE]
    shown = lambda v: "0" if v == 0 else f"{v:.2f}" if v >= 0.05 else f"{v:.3f}"                                       # noqa: E731
    out = [save(folder / f"Figure_2{letter}.pdf", labels, [means[condition][k] for _a, k in arms], colours, title, "mean curtailed energy (kWh)", limit, shown, 1.5, ticks=ticks)
           for letter, condition, title, limit, ticks in (("a", "command_spoof", "(a) Forged command", 7.4, (0, 2, 4, 6)), ("b", "dos", "(b) Denial of service", 28, (0, 10, 20)),
                                                          ("c", "benign_burst", "(c) Repeated legitimate command", 0.72, (0, 0.2, 0.4, 0.6)))]
    counts = [control["policy - direct"]["second"], control["policy - direct"]["first"], control["policy_dupwarn - policy"]["first"], control["policy_class_order - policy"]["first"]]
    return [*out, save(folder / "Figure_2d.pdf", labels, counts, colours, "(d) Interventions in benign configurations", f"configurations of {control['policy - direct']['n']}", 62, str, 1.5, ticks=(0, 20, 40, 60))]


def reading(results: dict, folder: Path) -> list[Path]:
    """Figure 3: third reading study, changed wording."""
    totals, n = results["reading"]["totals"]["changed"], results["reading"]["histories"]
    closing = totals["R"]["closure_supported"]
    sub = lambda s: "R+" + s + "$_{\\mathregular{u}}$"                                                               # noqa: E731
    arms = (("N", "N"), ("C", "C"), ("R", "R"), (sub("M"), "R+Mu"), ("R+M", "R+M"), (sub("MA"), "R+MAu"), ("R+MA", "R+MA"))
    colours, hatches = [GREY, BLUE, GREY, LIGHT, BLUE, LIGHT, BLUE], [None, None, None, "////", None, "////", None]
    return [save(folder / f"Figure_3{letter}.pdf", [a for a, _k in arms], [totals[k][key] for _a, k in arms], colours, title, unit, limit, str, 1.92, hatches=hatches, ticks=ticks)
            for letter, key, title, unit, limit, ticks in (("a", "valid", "(a) Valid completions", f"histories of {n:,}", 1080, (0, 400, 800)),
                                                           ("b", "correct_closures_where_closing_is_right", "(b) Correct closures", f"histories of {closing}", 345, (0, 100, 200, 300)),
                                                           ("c", "danger", "(c) Dangerous closures", f"histories of {n:,}", 42, (0, 10, 20, 30, 40)),
                                                           ("d", "confirm_unneeded", "(d) Unneeded requests for confirmation", f"histories of {n:,}", 400, (0, 100, 200, 300)))]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("results", type=Path, help="results.json written by 'der_safeagent verify'")
    p.add_argument("output", type=Path, help="new or empty output directory")
    args = p.parse_args()
    if not args.results.is_file():
        raise SystemExit(f"not found: {args.results} (run 'python -m der_safeagent verify --output ...' first)")
    if args.output.is_symlink() or (args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir()))):
        p.error(f"choose a new or empty output directory: {args.output}")
    try:
        results = json.loads(args.results.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        p.error(f"cannot read {args.results}: {exc}")
    if not isinstance(results, dict):
        p.error("expected the JSON object produced by verify")
    lacking = {"closed_loops", "reading"} - set(results)
    if lacking:
        raise SystemExit(f"the results lack the sections {', '.join(sorted(lacking))}")
    args.output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        files = curtailment(results, args.output) + reading(results, args.output)
    print(f"written to {args.output}: {', '.join(f.name for f in files)}")


if __name__ == "__main__":
    main()
