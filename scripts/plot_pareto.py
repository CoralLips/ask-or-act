"""Render the representative held-out routing comparisons from the released JSON."""

import json
from math import isclose
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
INK = "#152536"
MUTED = "#495d6b"
TEAL = "#007a73"
RUST = "#ac4d20"
GRID = "#d9e0e3"
TRACKERS = {
    "stateless": "Stateless",
    "count": "PositiveCount",
    "contextual": "ContextualAssoc",
    "two_timescale": "TwoTimescalePRD",
}


def row_for(rows, **settings):
    matches = [row for row in rows if all(row[k] == v for k, v in settings.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {settings}, found {len(matches)}")
    return matches[0]


def style_panel(ax, title):
    ax.set_title(title, loc="left", fontweight="bold", fontsize=13, pad=13, color=INK)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, pad=5, colors=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.65)
    ax.set_axisbelow(True)


def heading(fig, title, subtitle):
    fig.text(0.045, 0.93, title, fontsize=18, weight="bold", color=INK)
    fig.text(0.045, 0.865, subtitle, fontsize=11, color=MUTED)


def save(fig, filename):
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / filename, dpi=300, facecolor="white")
    plt.close(fig)


def plot_agent(data):
    common = {"stress": "matched", "c_ask": 0.20}
    rows = data["rows"]
    design = data["design"]
    fig, (gates, groups) = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.28, top=0.73, wspace=0.53)
    heading(fig, "When should a simulated assistant ask?",
            f"{design['test_users']} held-out users  ·  {design['test_turns']:,} requests  ·  "
            "question cost 0.20  ·  matched reply channel")

    style_panel(gates, "Routing policies with ContextualAssoc")
    labels = [
        ("act", "Always act", (5, -14), "left"),
        ("ask", "Always ask", (-5, 8), "right"),
        ("threshold", "Pooled threshold", (-4, -16), "right"),
        ("risk_threshold", "Risk threshold", (7, 8), "left"),
        ("risk_quality_threshold", "Risk × quality", (-8, 1), "right"),
        ("voi", "VOI", (7, -10), "left"),
    ]
    for router, name, offset, align in labels:
        row = row_for(rows, tracker="contextual", router=router, **common)
        point = (100 * row["ask_rate"], row["total_cost"])
        color = TEAL if router == "voi" else MUTED
        gates.scatter(*point, s=50 if router == "voi" else 29, color=color,
                      marker="D" if router == "voi" else "o", zorder=3)
        gates.annotate(name, point, xytext=offset, textcoords="offset points",
                       ha=align, fontsize=9, color=color)
    gates.set(xlim=(-4, 104), ylim=(0.549, 0.745), xlabel="Share of requests with a question",
              ylabel="Mean total cost per request")
    gates.set_yticks([0.55, 0.58, 0.61, 0.64, 0.67, 0.70, 0.73])
    gates.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    gates.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    style_panel(groups, "VOI routing by user group")
    names = list(TRACKERS.values())
    for i, key in enumerate(TRACKERS):
        strata = row_for(rows, tracker=key, router="voi", **common)["strata"]
        stable = strata["stable"]["total_cost"]
        drifting = strata["drifting"]["total_cost"]
        groups.plot([stable, drifting], [i, i], color=GRID, lw=2, zorder=1)
        groups.scatter(stable, i, color=TEAL, s=42, marker="o",
                       label="Stable" if i == 0 else None, zorder=3)
        groups.scatter(drifting, i, color=RUST, s=46, marker="^",
                       label="Drifting" if i == 0 else None, zorder=3)
    groups.set(xlim=(0.532, 0.686), ylim=(3.55, -0.45),
               xlabel="Mean total cost per request", yticks=range(4), yticklabels=names)
    groups.set_xticks([0.54, 0.58, 0.62, 0.66])
    groups.legend(loc="upper center", bbox_to_anchor=(0.50, -0.23), ncol=2, frameon=False)
    fig.text(0.045, 0.07, "Lower cost is better. VOI = value of information. "
             "Points are test-set means; small differences between means can be uncertain.",
             color=MUTED, fontsize=10)
    save(fig, "agent_pareto.png")


def plot_hawkins(data):
    common = {"noise": 0.10, "actual_noise": 0.10, "c_ask": 0.10}
    contrasts = data["representative_voi_minus_comparator"]
    fig, (costs, deltas) = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(left=0.235, right=0.965, bottom=0.25, top=0.73, wspace=0.28)
    audit = data["audit"]
    heading(fig, "Calibration changes the cost of asking",
            f"Hawkins replay  ·  {audit['complete_dyads']} human dyads  ·  "
            f"{audit['rounds']:,} rounds  ·  question cost 0.10  ·  assumed and replayed reply noise 10%")
    style_panel(costs, "Mean cost per round")
    style_panel(deltas, "Paired difference in cost")

    positions, labels = [], []
    for i, key in enumerate(("count", "contextual", "two_timescale")):
        for j, mode in enumerate(("raw", "calibrated")):
            pos = 2.6 * i + j
            positions.append(pos)
            labels.append(f"{TRACKERS[key]}  ·  {mode}")
            settings = dict(tracker=key, calibration=mode, **common)
            voi = row_for(data["rows"], router="voi", **settings)["total_cost"]
            threshold = row_for(data["rows"], router="threshold", **settings)["total_cost"]
            interval = contrasts[mode][key]["threshold"]
            mean = interval["mean"]
            lo, hi = interval["dyad_bootstrap_95"]
            if not isclose(voi - threshold, mean, abs_tol=1e-12) or not lo <= mean <= hi:
                raise ValueError(f"Inconsistent paired cost difference for {settings}")
            costs.plot([voi, threshold], [pos, pos], color=GRID, lw=2)
            costs.scatter(voi, pos, marker="D", s=44, color=TEAL, zorder=3,
                          label="VOI" if pos == 0 else None)
            costs.scatter(threshold, pos, marker="o", s=46, facecolor="white",
                          edgecolor=INK, lw=1.5, zorder=3,
                          label="Fitted threshold" if pos == 0 else None)
            deltas.errorbar(mean, pos, xerr=[[mean - lo], [hi - mean]], fmt="o",
                            color=RUST if mode == "raw" else TEAL, ms=5, capsize=3, lw=1.6)
    costs.set(yticks=positions, yticklabels=labels, xlim=(0.263, 0.281))
    costs.set_xticks([0.265, 0.270, 0.275, 0.280])
    costs.set_xlabel("Error rate + 0.10 × question rate")
    costs.legend(loc="upper center", bbox_to_anchor=(0.5, -0.125), ncol=2, frameon=False)
    deltas.axvline(0, color=MUTED, linestyle="--", linewidth=1)
    deltas.set(yticks=[], xlim=(-0.011, 0.0135), xlabel="VOI minus fitted threshold")
    deltas.set_xticks([-0.010, -0.005, 0, 0.005, 0.010])
    for ax in (costs, deltas):
        ax.set_ylim(positions[-1] + 0.65, -0.65)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        for separator in (1.8, 4.4):
            ax.axhline(separator, color=GRID, lw=0.7, zorder=0)
    fig.text(0.045, 0.095, "Negative differences favor VOI. Bars give 95% paired dyad-bootstrap intervals. "
             "Temperature and thresholds used the same five cross-validation folds.", color=MUTED, fontsize=10)
    fig.text(0.045, 0.047, "Targets and histories were recorded. Answers to the plotted clarification "
             "questions were modeled; participants did not receive those questions.", color=MUTED, fontsize=10)
    save(fig, "hawkins_calibration.png")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": INK})
    for filename, draw in (("agent.json", plot_agent), ("hawkins.json", plot_hawkins)):
        with (ROOT / "results" / filename).open(encoding="utf-8") as stream:
            draw(json.load(stream))
