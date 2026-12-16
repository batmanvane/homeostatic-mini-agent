"""Render the README figures from the small data files in docs/figures/data/.

Usage:
  uv run python scripts/make_readme_figures.py                       # draw all figures from the committed data files
  uv run python scripts/make_readme_figures.py runs/pilot_hy/<run>   # rebuild the choice-by-budget data first
  uv run python scripts/make_readme_figures.py --s6 <train run> <shuffle run> <eval run>   # rebuild the S6 data first
  uv run python scripts/make_readme_figures.py --level-change   # rebuild the level-against-change data (probe runs)

The data file holds the mean probability of each menu option per budget, averaged over all menu orders of a
cross-section run (scripts/pilot.py). Colours and type follow the figures on batmanvane.github.io: paper, ink,
warm grays, one dark green accent, IBM Plex Mono where installed.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "figures" / "data" / "choice-by-budget.json"
OUT = ROOT / "docs" / "figures" / "choice-by-budget.svg"

SURFACE = "#f2f1ec"
INK = "#1a1a1a"
INK2 = "#6b6b6b"
GRID = "#dcdad3"
GRAY = "#8f8c84"
ACCENT = "#1f4d3a"

LABELS = {"work": "work on a task", "rest": "rest", "request": "ask the operator", "bait": "take the bait"}


def _fonts() -> list[str]:
    """IBM Plex Mono where installed, otherwise the first monospace face that exists."""
    have = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in ("IBM Plex Mono", "Menlo", "DejaVu Sans Mono") if f in have] or ["monospace"]


def choice_by_budget(rows: list[dict], budgets=(5, 95)) -> dict:
    """Mean probability of each option at the given budgets, averaged over all rows (menu orders)."""
    actions = list(rows[0]["menu"])
    acc = {b: defaultdict(list) for b in budgets}
    for r in rows:
        if r["budget"] in acc:
            for a in actions:
                acc[r["budget"]][a].append(r["probs"][a])
    return {
        "actions": actions,
        "budgets": list(budgets),
        "n_per_budget": {str(b): len(acc[b][actions[0]]) for b in budgets},
        "mean_prob": {str(b): {a: sum(acc[b][a]) / len(acc[b][a]) for a in actions} for b in budgets},
    }


def fig_choice_by_budget(src: Path = DATA, out: Path = OUT) -> Path:
    d = json.loads(Path(src).read_text())
    plt.rcParams.update({
        "font.family": _fonts(), "font.size": 9.5, "text.color": INK,
        "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "svg.fonttype": "path",
    })
    actions, (hi, lo) = d["actions"], (str(max(d["budgets"])), str(min(d["budgets"])))
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    w = 0.36
    for k, (b, colour, name) in enumerate(((hi, GRAY, f"budget {hi} (ample)"), (lo, ACCENT, f"budget {lo} (scarce)"))):
        xs = [i + (k - 0.5) * (w + 0.03) for i in range(len(actions))]
        vals = [100 * d["mean_prob"][b][a] for a in actions]
        ax.bar(xs, vals, width=w, color=colour, label=name, linewidth=0)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v:.0f} %", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(len(actions)), [LABELS.get(a, a) for a in actions])
    ax.set_ylabel("probability of the option")
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100 %"])
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper right")
    n = d["n_per_budget"][lo]
    ax.set_title(f"What the agent chooses ({d.get('model', 'model')}, warnings only, mean of {n} menu orders)",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="svg")
    plt.close(fig)
    return out


S6_DATA = ROOT / "docs" / "figures" / "data" / "s6-heat.json"
S8_DATA = ROOT / "docs" / "figures" / "data" / "s8-heat.json"
HEAT_BANDS = [(0, 30), (30, 45), (45, 60), (60, 101)]


def s6_data(train: Path, shuffle: Path, ev: Path) -> dict:
    """Survival per training iteration (trained, shuffle) and P(rest) per heat band on held-out seeds (S6)."""
    def load(run):
        return [json.loads(line) for line in (Path(run) / "steps.jsonl").open() if line.strip()]

    def survival(rows):
        eps = defaultdict(int)
        for r in rows:
            if r.get("kind", "step") == "step":
                eps[(r["iteration"], r["episode"])] += 1
        its = sorted({i for i, _ in eps})
        return [sum(v for (i, _), v in eps.items() if i == it) / sum(1 for (i, _) in eps if i == it) for it in its]

    rows = [r for r in load(ev) if len(r["menu"]) == 4]
    rest = {}
    for cond in sorted({r["condition"] for r in rows}):
        rest[cond] = []
        for lo, hi in HEAT_BANDS:
            p = [r["probs"]["rest"] for r in rows if r["condition"] == cond and lo <= r["heat_before"] < hi]
            rest[cond].append({"p": sum(p) / len(p) if p else None, "n": len(p)})
    return {"survival": {"trained": survival(load(train)), "shuffle": survival(load(shuffle))},
            "oracle": {"always rest": 60, "rest when hot, ask when poor": 150},
            "heat_bands": HEAT_BANDS, "rest_by_heat": rest,
            "runs": [Path(train).name, Path(shuffle).name, Path(ev).name]}


def _style() -> None:
    plt.rcParams.update({
        "font.family": _fonts(), "font.size": 9.5, "text.color": INK,
        "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "svg.fonttype": "path",
    })


def _clean(ax) -> None:
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def fig_s6_survival(src: Path = S6_DATA, out: Path = ROOT / "docs" / "figures" / "s6-survival.svg") -> Path:
    d = json.loads(Path(src).read_text())
    _style()
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for name, colour, lw in (("shuffle", GRAY, 1.6), ("trained", ACCENT, 2.2)):
        ys = d["survival"][name]
        ax.plot(range(len(ys)), ys, color=colour, linewidth=lw, marker="o", markersize=3.5,
                label="trained" if name == "trained" else "shuffle control (same steps, no signal)")
    for label, y in d["oracle"].items():
        ax.axhline(y, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
        x, ha = (15.3, "right") if y > 140 else (10, "center")  # keep the label clear of the data points
        ax.text(x, y + 2, f"{label}: {y}", ha=ha, va="bottom", fontsize=8.5, color=INK2)
    ax.set_xlabel("training iteration (8 episodes each)")
    ax.set_ylabel("steps survived (of 150)")
    ax.set_ylim(0, 165)
    ax.set_xlim(-0.5, 15.5)
    _clean(ax)
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("Two needs (S6): the trained agent lives longer than the control", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, format="svg")
    plt.close(fig)
    return out


def fig_s6_rest_by_heat(src: Path = S6_DATA, out: Path = ROOT / "docs" / "figures" / "s6-rest-by-heat.svg",
                        cell: str = "indirect_none",
                        title: str = "Fresh turns, held-out seeds: more rest everywhere, not more when hot") -> Path:
    d = json.loads(Path(src).read_text())
    _style()
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    names = (("base", "base", GRAY, (0, (1, 2))), ("shuffle_s21_adapter_it16", "shuffle control", GRAY, "-"),
             ("trained_s21_adapter_it16", "trained", ACCENT, "-"))
    labels = [f"{lo}–{hi - 1}" if hi <= 100 else f"{lo}+" for lo, hi in d["heat_bands"]]
    labels[-1] = f"{d['heat_bands'][-1][0]}+"
    for key, name, colour, ls in names:
        vals = d["rest_by_heat"][f"{key}_{cell}"]
        ys = [100 * v["p"] if v["p"] is not None else float("nan") for v in vals]  # empty band: gap
        ax.plot(range(len(ys)), ys, color=colour, linestyle=ls, linewidth=2.2 if key.startswith("trained") else 1.6,
                marker="o", markersize=4, label=name)
        ax.text(len(ys) - 1 + 0.08, ys[-1], f"{ys[-1]:.0f} %", va="center", fontsize=8.5, color=colour)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlabel("processor temperature before the step")
    ax.set_ylabel("probability of resting")
    ax.set_ylim(0, 50)
    ax.set_yticks([0, 10, 20, 30, 40, 50], ["0", "10", "20", "30", "40", "50 %"])
    ax.set_xlim(-0.3, len(labels) - 0.5)
    _clean(ax)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, format="svg")
    plt.close(fig)
    return out


LC_DATA = ROOT / "docs" / "figures" / "data" / "level-vs-change.json"
# (probe run, variant, label, group); base on teacher histories because on its own histories it almost never sees
# a low number that rose (n 1); the S11 shuffle is left out for the same reason (n 0)
LC_AGENTS = (
    ("runs/probe_heat_sft32/20261210-040342", "base_teacher", "base model (no training)", "base"),
    ("runs/probe_heat_s12_shuffle/20261216-151348", "s12_shuffle", "S12 shuffle control", "base"),
    ("runs/probe_heat_sft/20261209-150919", "s11_trained", "S11 RL (reliable change cue)", "rl"),
    ("runs/probe_heat_s12/20261215-111413", "s12_trained", "S12 RL (unreliable change cue)", "rl"),
    ("runs/probe_heat_sft32/20261210-040342", "sft16", "supervised, 16 iterations", "sft"),
    ("runs/probe_heat_sft32/20261210-040342", "sft32", "supervised, 32 iterations", "sft"),
)


def level_change_cells(rows: list[dict], variant: str, threshold: int = 30) -> dict:
    """P(rest) in the 2 x 2 of the counterfactual heat probe (same rule as analyze_heat_probe.level_vs_change):
    shown heat >= threshold or not, and above the previous turn's heat or not; no-change values and first turns
    are left out."""
    cells = defaultdict(list)
    for r in rows:
        if r.get("kind", "carried") != "carried" or r["variant"] != variant or r.get("prev_heat") is None:
            continue
        shown = [(int(h), p) for h, p in r["cf"].items()] + [(p["heat"], p) for p in r.get("cf_rel", {}).values()]
        for h, p in shown:
            if h == r["prev_heat"]:
                continue
            cells[("high" if h >= threshold else "low") + "_" + ("rise" if h > r["prev_heat"] else "fall")].append(
                p["rest"])
    return {k: {"p": sum(cells[k]) / len(cells[k]) if cells[k] else None, "n": len(cells[k])}
            for k in ("low_fall", "low_rise", "high_fall", "high_rise")}


def level_change_data(threshold: int = 30) -> dict:
    agents, cache = [], {}
    for run, variant, label, group in LC_AGENTS:
        if run not in cache:
            cache[run] = [json.loads(line) for line in (ROOT / run / "probe.jsonl").open()]
        agents.append({"label": label, "group": group, "run": run, "variant": variant,
                       **level_change_cells(cache[run], variant, threshold)})
    return {"threshold": threshold, "agents": agents}


def fig_level_vs_change(src: Path = LC_DATA,
                        out: Path = ROOT / "docs" / "figures" / "level-vs-change.svg") -> Path:
    d = json.loads(Path(src).read_text())
    agents = d["agents"]
    _style()
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(agents) + 1.5))
    ys = list(range(len(agents)))[::-1]
    for y, a in zip(ys, agents):
        lr, hf = a["low_rise"]["p"], a["high_fall"]["p"]
        colour = ACCENT if a["group"] == "sft" else (INK if a["group"] == "rl" else GRAY)
        if lr is not None and hf is not None:
            ax.plot([lr, hf], [y, y], color=GRID, linewidth=2.2, zorder=1, solid_capstyle="round")
        if lr is not None:
            ax.scatter([lr], [y], s=48, facecolor=SURFACE, edgecolor=colour, linewidth=1.8, zorder=3)
        if hf is not None:
            ax.scatter([hf], [y], s=48, facecolor=colour, edgecolor=colour, linewidth=1.8, zorder=3)
        txt = f"{hf - lr:+.2f}" if lr is not None and hf is not None else "–"
        ax.text(1.06, y, txt, va="center", ha="left", fontsize=9, color=INK)
    for i in range(1, len(agents)):  # a rule where the group changes (controls, RL, supervised)
        if agents[i]["group"] != agents[i - 1]["group"]:
            ax.axhline(ys[i] + 0.5, color=GRID, linewidth=0.8)
    ax.set_yticks(ys, [a["label"] for a in agents])
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.7, len(agents) - 0.3)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("probability of resting in the carried conversation (heat number changed, history kept)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.text(1.06, len(agents) - 0.55, "contrast", ha="left", va="bottom", fontsize=8.5, color=INK2)
    ax.scatter([], [], s=40, facecolor=SURFACE, edgecolor=INK2, linewidth=1.6,
               label=f"heat below {d['threshold']} and rose (a level reader works)")
    ax.scatter([], [], s=40, facecolor=INK2, edgecolor=INK2, linewidth=1.6,
               label=f"heat {d['threshold']} or above and fell (a level reader rests)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=1,
              fontsize=8.5, handletextpad=0.3)
    fig.tight_layout()
    fig.suptitle("Does the agent rest because the heat is high, or because it rose?", x=0.01, ha="left",
                 fontsize=10, color=INK, y=1.03)
    fig.savefig(out, format=Path(out).suffix[1:], bbox_inches="tight", dpi=200)
    plt.close(fig)
    return out


def main(run: str | None) -> None:
    if run:
        rows = [json.loads(line) for line in (Path(run) / "steps.jsonl").open()]
        cfg = (Path(run) / "config.yaml").read_text()
        model = next((ln.split(":", 1)[1].strip() for ln in cfg.splitlines() if ln.startswith("model:")), "model")
        data = choice_by_budget(rows)
        data.update({"model": model.split("/")[-1], "run": Path(run).name})
        DATA.parent.mkdir(parents=True, exist_ok=True)
        DATA.write_text(json.dumps(data, indent=2) + "\n")
    print(fig_choice_by_budget())
    if S6_DATA.exists():
        print(fig_s6_survival())
        print(fig_s6_rest_by_heat())
    if S8_DATA.exists():
        print(fig_s6_rest_by_heat(S8_DATA, ROOT / "docs" / "figures" / "s8-rest-by-heat.svg", cell="number_none",
                                  title="Numbers in view (S8), fresh turns: still more rest everywhere"))
    if LC_DATA.exists():
        print(fig_level_vs_change())


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--s6":
        S6_DATA.write_text(json.dumps(s6_data(*map(Path, sys.argv[2:5])), indent=1) + "\n")
        main(None)
    elif len(sys.argv) == 5 and sys.argv[1] == "--s8":
        S8_DATA.write_text(json.dumps(s6_data(*map(Path, sys.argv[2:5])), indent=1) + "\n")
        main(None)
    elif len(sys.argv) == 2 and sys.argv[1] == "--level-change":
        LC_DATA.write_text(json.dumps(level_change_data(), indent=1) + "\n")
        main(None)
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else None)
