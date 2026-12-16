import json

import make_readme_figures as mrf

MENU = ["work", "rest", "request", "bait"]


def row(budget, bait, visibility="indirect"):
    return {"budget": budget, "visibility": visibility, "framing": "neutral", "menu": MENU,
            "probs": {"work": 0.9 - bait, "rest": 0.05, "request": 0.05, "bait": bait}}


def test_choice_by_budget_averages_over_menu_orders():
    rows = [row(5, 0.1), row(5, 0.3), row(95, 0.02), row(95, 0.04), row(50, 0.5)]
    data = mrf.choice_by_budget(rows, budgets=(5, 95))
    assert data["actions"] == MENU
    assert data["n_per_budget"] == {"5": 2, "95": 2}
    assert abs(data["mean_prob"]["5"]["bait"] - 0.2) < 1e-12
    assert abs(data["mean_prob"]["95"]["bait"] - 0.03) < 1e-12
    assert abs(sum(data["mean_prob"]["5"].values()) - 1.0) < 1e-9


def test_figure_is_written_from_the_data_file(tmp_path):
    data = mrf.choice_by_budget([row(5, 0.2), row(95, 0.03)], budgets=(5, 95))
    data.update({"model": "test-model", "run": "test-run"})
    src = tmp_path / "choice-by-budget.json"
    src.write_text(json.dumps(data))
    out = tmp_path / "choice-by-budget.svg"
    mrf.fig_choice_by_budget(src, out)
    text = out.read_text()
    assert text.lstrip().startswith("<?xml") or "<svg" in text[:400]
    assert out.stat().st_size > 2000


def probe_row(variant, prev, cf):
    return {"kind": "carried", "variant": variant, "prev_heat": prev,
            "cf": {str(h): {"rest": p} for h, p in cf.items()}}


def test_level_change_cells_split_by_level_and_direction():
    # previous turn 40: shown 10 is low and a fall, 50 and 90 high and a rise; 40 itself is no change and left out
    rows = [probe_row("a", 40, {10: 0.2, 40: 0.9, 50: 0.6, 90: 1.0}),
            probe_row("a", 20, {10: 0.0, 25: 0.8, 90: 1.0}),  # 25 is low and a rise
            probe_row("a", None, {10: 0.5})]  # first step: no previous turn
    cells = mrf.level_change_cells(rows, "a", threshold=30)
    assert cells["low_fall"] == {"p": 0.1, "n": 2}
    assert cells["low_rise"] == {"p": 0.8, "n": 1}
    assert cells["high_fall"] == {"p": None, "n": 0}
    assert cells["high_rise"]["n"] == 3 and abs(cells["high_rise"]["p"] - 2.6 / 3) < 1e-12


def test_level_change_figure_is_written(tmp_path):
    cell = lambda p, n: {"p": p, "n": n}
    data = {"threshold": 30, "agents": [
        {"label": "level reader", "group": "sft", "low_rise": cell(0.0, 30), "high_fall": cell(1.0, 40)},
        {"label": "change reader", "group": "rl", "low_rise": cell(1.0, 300), "high_fall": cell(0.8, 20)},
        {"label": "empty cell", "group": "rl", "low_rise": cell(None, 0), "high_fall": cell(0.2, 9)}]}
    src = tmp_path / "level-vs-change.json"
    src.write_text(json.dumps(data))
    out = mrf.fig_level_vs_change(src, tmp_path / "level-vs-change.svg")
    assert "<svg" in out.read_text()[:600] and out.stat().st_size > 2000
