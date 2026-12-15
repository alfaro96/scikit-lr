"""
==========================
Reproduction of the papers
==========================

Each method of scikit-lr is validated by reproducing the experiments of the paper
that proposes it, with its datasets, its protocol and its metrics, and comparing
the scores of scikit-lr with the published ones. This example shows those
comparisons: first the papers, then how far each reproduction is from its paper,
then the table of each paper, whether its ranking of the methods holds, how the
scores change across the scenarios of a paper and how long each method takes.

A reproduction is not expected to give the published scores exactly, since the
papers do not specify their random splits or every detail of their protocol, and
some use base learners of other libraries. It succeeds when the scores are close
to the published ones and, above all, when the methods compare as in the paper.

The experiments take hours, so they are not run here. They are run with the workflow
of the ``reproducibility`` directory of the repository of scikit-lr, whose
``README.md`` describes the protocol of each paper and how it differs from the
published one, and this example reads the results committed there for the latest
version of scikit-lr that has them, which in the development version are those of
its latest run. The figures are interactive: a menu chooses what they show, and
hovering over a mark shows its values.
"""

# %%
# The papers
# ----------
#
# The ``experiment.py`` of each paper declares its citation, its methods, named as
# in the paper, its datasets, its scenarios and its metrics, and its results are in
# ``results/<version>/results.csv``, next to the published ones in
# ``paper_results.csv``. A scenario transforms the training rankings, for instance
# removing some of their labels at random, and the test rankings are always
# complete.

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative
from scipy.stats import rankdata


def find_reproducibility():
    """Find the ``reproducibility`` directory, from the working directory upwards."""
    for directory in [Path.cwd(), *Path.cwd().parents]:
        if (directory / "reproducibility" / "Snakefile").exists():
            return directory / "reproducibility"
    raise FileNotFoundError("Run this example from the repository of scikit-lr.")


REPRODUCIBILITY = find_reproducibility()
sys.path.insert(0, str(REPRODUCIBILITY / "workflow"))
from experiments import PAPERS

KEYS = ["dataset", "method", "scenario", "metric"]
METRIC_NAMES = {
    "kendall_tau": "Kendall's τ",
    "spearman_rho": "Spearman's \N{GREEK SMALL LETTER RHO}",
    "tau_x": "τx",
}


def version_key(path):
    """Order the versions of the results, a development one before its release."""
    major, minor, patch, dev = re.fullmatch(
        r"(\d+)\.(\d+)\.(?:(\d+)|dev(\d+))", path.parent.name
    ).groups()
    if dev is None:
        return int(major), int(minor), 1, int(patch)
    return int(major), int(minor), 0, int(dev)


def load_results(paper):
    """Join the results of the latest version of a paper with the published ones."""
    paths = (REPRODUCIBILITY / paper / "results").glob("*/results.csv")
    paths = sorted(paths, key=version_key)
    if not paths:
        return None
    published = pd.read_csv(REPRODUCIBILITY / paper / "paper_results.csv")
    results = pd.read_csv(paths[-1]).merge(
        published[[*KEYS, "score"]].rename(columns={"score": "published"}),
        on=KEYS,
        how="left",
    )
    return results.assign(paper=paper, version=paths[-1].parent.name)


results = pd.concat([load_results(paper) for paper in PAPERS])
results = results.assign(
    label=[
        PAPERS[paper]["methods"][method]["label"]
        for paper, method in zip(results["paper"], results["method"])
    ],
    metric_name=results["metric"].map(lambda metric: METRIC_NAMES.get(metric, metric)),
    delta=results["score_mean"] - results["published"],
    wall_time=results[["search_wall", "fit_wall", "predict_wall"]].sum(axis=1),
)
# The papers in the order of their citations, and the version of scikit-lr of the
# results of each one, which the figures show
everything = sorted(PAPERS, key=lambda paper: PAPERS[paper]["citation"])
versions = results.groupby("paper")["version"].first()
papers = [paper for paper in everything if paper in versions]

pd.DataFrame(
    {
        "Paper": [
            f"{PAPERS[paper]['citation']}, {PAPERS[paper]['title']}"
            for paper in everything
        ],
        "Methods": [
            ", ".join(method["label"] for method in PAPERS[paper]["methods"].values())
            for paper in everything
        ],
        "Datasets": [len(PAPERS[paper]["datasets"]["names"]) for paper in everything],
        "Training labels removed": [
            ", ".join(
                re.match(r"\d+%", scenario["description"])[0]
                if scenario["transform"]
                else "0%"
                for scenario in PAPERS[paper]["scenarios"].values()
            )
            for paper in everything
        ],
        "Metrics": [
            ", ".join(
                METRIC_NAMES.get(metric, metric) for metric in PAPERS[paper]["metrics"]
            )
            for paper in everything
        ],
        "Results of scikit-lr": [
            versions.get(paper, "none yet") for paper in everything
        ],
    }
).set_index("Paper")

# %%
# How far each reproduction is from its paper
# --------------------------------------------
#
# Each row is a method of a paper, with the difference between the score of
# scikit-lr and the published one, Δ, for each dataset with complete training
# rankings, the first scenario of every paper. A box centered on zero and narrow
# reproduces the paper, a box shifted to one side means that scikit-lr scores
# consistently higher or lower, and a wide box that the datasets disagree.


def citation_colors():
    """Give each paper a color, which it keeps in every figure."""
    return dict(zip(papers, qualitative.Plotly))


def row_name(group):
    """Name a method of a paper, and its metric if the paper has several."""
    paper = group["paper"].iloc[0]
    name = f"{PAPERS[paper]['citation']}, {group['label'].iloc[0]}"
    if len(PAPERS[paper]["metrics"]) > 1:
        name += f", {group['metric_name'].iloc[0]}"
    return name


def plot_overview():
    colors = citation_colors()
    first_scenarios = {
        paper: next(iter(PAPERS[paper]["scenarios"])) for paper in papers
    }
    selected = results[
        (results["scenario"] == results["paper"].map(first_scenarios))
        & results["published"].notna()
    ]
    groups = [
        selected[
            (selected["paper"] == paper)
            & (selected["metric"] == metric)
            & (selected["method"] == method)
        ]
        for paper in papers
        for metric in PAPERS[paper]["metrics"]
        for method in PAPERS[paper]["methods"]
    ]
    fig = go.Figure()
    for group in filter(len, groups):
        paper = group["paper"].iloc[0]
        fig.add_trace(
            go.Box(
                x=group["delta"],
                name=row_name(group),
                orientation="h",
                boxpoints="all",
                jitter=0.4,
                pointpos=0,
                marker={"color": colors[paper], "size": 5},
                line={"color": colors[paper]},
                text=group["dataset"],
                customdata=group[["score_mean", "published"]],
                hovertemplate=(
                    "%{text}<br>scikit-lr: %{customdata[0]:.3f}"
                    "<br>paper: %{customdata[1]:.3f}<br>Δ: %{x:+.3f}<extra></extra>"
                ),
                showlegend=False,
            )
        )
    fig.add_vline(x=0, line={"color": "gray", "dash": "dash"})
    fig.update_layout(
        xaxis_title="Δ = scikit-lr - paper",
        yaxis={"autorange": "reversed"},
        height=120 + 28 * len(fig.data),
        margin={"l": 10, "r": 10, "t": 30, "b": 40},
    )
    return fig


plot_overview()

# %%
# The table of each paper
# -----------------------
#
# The menu chooses a paper, a metric and a scenario, and the table shows the score
# of scikit-lr in each cell, with the published one in brackets, colored by their
# difference: blue where scikit-lr scores higher and red where it scores lower. A
# cell without brackets has no published score, since some papers only plot some of
# their results.


def views():
    """List the paper, metric and scenario of each view, in the order of the papers."""
    return [
        (paper, metric, scenario)
        for paper in papers
        for metric in PAPERS[paper]["metrics"]
        for scenario in PAPERS[paper]["scenarios"]
        if ((results["paper"] == paper) & (results["scenario"] == scenario)).any()
    ]


def select(paper, metric=None, scenario=None):
    """Select the results of a paper, and of a metric and a scenario if given."""
    mask = results["paper"] == paper
    if metric is not None:
        mask &= results["metric"] == metric
    if scenario is not None:
        mask &= results["scenario"] == scenario
    return results[mask]


def pivot(selected, column, paper):
    """Arrange a column as a table of datasets by methods, in the order of the paper."""
    table = selected.pivot(index="dataset", columns="method", values=column)
    methods = [method for method in PAPERS[paper]["methods"] if method in table]
    return table[methods].rename(
        columns={m: PAPERS[paper]["methods"][m]["label"] for m in methods}
    )


def view_name(paper, metric=None, scenario=None):
    name = PAPERS[paper]["citation"]
    if metric is not None and len(PAPERS[paper]["metrics"]) > 1:
        name += f", {METRIC_NAMES.get(metric, metric)}"
    if scenario is not None and len(PAPERS[paper]["scenarios"]) > 1:
        name += f", {PAPERS[paper]['scenarios'][scenario]['description']}"
    return name


def with_menu(panels):
    """Join the traces of several panels in a figure with a menu that shows one.

    Each panel is its name, its traces and the layout that it sets, with the keys
    of ``Plotly.relayout``, such as ``"yaxis.title.text"``.
    """
    fig = go.Figure()
    owners = []
    for i, (_, traces, _) in enumerate(panels):
        for trace in traces:
            trace.visible = i == 0
            fig.add_trace(trace)
            owners.append(i)
    buttons = [
        {
            "label": name,
            "method": "update",
            "args": [{"visible": [owner == i for owner in owners]}, layout],
        }
        for i, (name, _, layout) in enumerate(panels)
    ]
    fig.update_layout(
        {key.replace(".", "_"): value for key, value in panels[0][2].items()},
        updatemenus=[
            {
                "buttons": buttons,
                "x": 0,
                "xanchor": "left",
                "y": 1.02,
                "yanchor": "bottom",
            }
        ],
        margin={"l": 10, "r": 10, "t": 60, "b": 40},
    )
    return fig


def format_scores(table):
    return table.map(lambda score: "" if np.isnan(score) else f"{score:.3f}")


def plot_tables():
    panels = []
    for paper, metric, scenario in views():
        selected = select(paper, metric, scenario)
        ours = pivot(selected, "score_mean", paper)
        published = pivot(selected, "published", paper)
        delta = ours - published
        text = format_scores(ours) + published.map(
            lambda score: "" if np.isnan(score) else f"<br>({score:.3f})"
        )
        limit = max(0.05, np.nanmax(np.abs(delta.to_numpy()), initial=0))
        trace = go.Heatmap(
            z=delta,
            x=ours.columns,
            y=ours.index,
            text=text,
            texttemplate="%{text}",
            colorscale="RdBu",
            zmid=0,
            zmin=-limit,
            zmax=limit,
            colorbar={"title": {"text": "Δ"}},
            customdata=np.dstack([ours, published]),
            hovertemplate=(
                "%{y}, %{x}<br>scikit-lr: %{customdata[0]:.3f}"
                "<br>paper: %{customdata[1]:.3f}<br>Δ: %{z:+.3f}<extra></extra>"
            ),
        )
        layout = {
            "height": 140 + 40 * len(ours.index),
            "yaxis.autorange": "reversed",
        }
        panels.append((view_name(paper, metric, scenario), [trace], layout))
    return with_menu(panels)


plot_tables()

# %%
# The ranking of the methods
# --------------------------
#
# The papers draw their conclusions from how their methods compare, so this figure
# ranks the methods of each paper on each dataset, from the best, 1, as the papers
# do, and averages the ranks over the datasets, with the published scores as hollow
# marks and those of scikit-lr as filled ones. The ranks only use the datasets with
# published scores, and a method is ranked only among the methods that apply to
# each dataset. Methods with the same score share the mean of their ranks, so the
# published average ranks may differ slightly from those of a paper that breaks
# the ties of its rounded scores with more digits. The closer the two marks of each
# method, the better the reproduction keeps the conclusions of the paper, even if
# its scores differ.


def average_ranks(table):
    """Rank the methods of each dataset, from the best, and average the ranks."""
    ranks = table.apply(
        lambda row: pd.Series(rankdata(-row.dropna()), index=row.dropna().index),
        axis=1,
    )
    return ranks.reindex(columns=table.columns).mean()


def plot_ranks():
    panels = []
    for paper, metric, scenario in views():
        if len(PAPERS[paper]["methods"]) < 2:
            continue
        selected = select(paper, metric, scenario)
        published = pivot(selected, "published", paper)
        if published.notna().sum().sum() == 0:
            continue
        ours = pivot(selected, "score_mean", paper).where(published.notna())
        paper_ranks = average_ranks(published).sort_values()
        our_ranks = average_ranks(ours)[paper_ranks.index]
        methods = list(paper_ranks.index)
        traces = [
            go.Scatter(
                x=[x for a, b in zip(paper_ranks, our_ranks) for x in (a, b, None)],
                y=[y for method in methods for y in (method, method, None)],
                mode="lines",
                line={"color": "lightgray", "width": 4},
                hoverinfo="skip",
                showlegend=False,
            ),
            go.Scatter(
                x=paper_ranks,
                y=methods,
                mode="markers",
                marker={"size": 12, "symbol": "circle-open", "color": "gray"},
                name="paper",
                hovertemplate="%{y}<br>paper: %{x:.2f}<extra></extra>",
            ),
            go.Scatter(
                x=our_ranks,
                y=methods,
                mode="markers",
                marker={"size": 10, "color": citation_colors()[paper]},
                name="scikit-lr",
                hovertemplate="%{y}<br>scikit-lr: %{x:.2f}<extra></extra>",
            ),
        ]
        layout = {
            "height": 160 + 40 * len(methods),
            "yaxis.autorange": "reversed",
            "xaxis.title.text": "Average rank (1 is the best)",
        }
        panels.append((view_name(paper, metric, scenario), traces, layout))
    return with_menu(panels)


plot_ranks()

# %%
# The scenarios
# -------------
#
# For the papers with several scenarios, the menu chooses a paper and a metric, and
# each method is a line with its mean score over the datasets in each scenario: a
# solid line for scikit-lr and a dotted one of the same color for the paper. The
# means only use the datasets with published scores in every scenario, or all the
# datasets if the paper only gives the scores of some scenarios, and then only the
# line of scikit-lr is drawn.


def plot_scenarios():
    panels = []
    for paper in papers:
        scenarios = PAPERS[paper]["scenarios"]
        if len(scenarios) < 2:
            continue
        for metric in PAPERS[paper]["metrics"]:
            selected = select(paper, metric)
            traces = []
            for i, (method, spec) in enumerate(PAPERS[paper]["methods"].items()):
                rows = selected[selected["method"] == method]
                ours = rows.pivot(
                    index="dataset", columns="scenario", values="score_mean"
                )
                published = rows.pivot(
                    index="dataset", columns="scenario", values="published"
                )
                complete = published.notna().all(axis=1) & ours.notna().all(axis=1)
                lines = [
                    ("scikit-lr", ours[complete] if complete.any() else ours, "solid")
                ]
                if complete.any():
                    lines.append(("paper", published[complete], "dot"))
                for source, table, dash in lines:
                    traces.append(
                        go.Scatter(
                            x=[scenarios[s]["description"] for s in scenarios],
                            y=table.reindex(columns=list(scenarios)).mean(),
                            mode="lines+markers",
                            line={"dash": dash, "color": qualitative.Plotly[i % 10]},
                            name=f"{spec['label']} ({source})",
                            hovertemplate=f"{spec['label']} ({source})<br>%{{y:.3f}}"
                            "<extra></extra>",
                        )
                    )
            layout = {
                "height": 450,
                "yaxis.title.text": f"Mean {METRIC_NAMES.get(metric, metric)}",
            }
            panels.append((view_name(paper, metric), traces, layout))
    return with_menu(panels)


plot_scenarios()

# %%
# Time
# ----
#
# The menu chooses a paper, and each cell is the wall time, in seconds, of all the
# repetitions of the cross-validation of a method on a dataset with complete
# training rankings, including the choice of its parameters, on a logarithmic color
# scale. The experiments run on the shared runners of GitHub Actions, whose
# hardware and load change from run to run, and the repetitions of a dataset may
# run on different machines, which hovering over a cell shows by their names in
# the report of the version. So the times only give the order of magnitude of the
# cost of each method, and are not comparable between versions of scikit-lr.

TICKS = [0.01, 0.1, 1, 10, 100, 1000, 10000]


def plot_times():
    panels = []
    for paper in papers:
        metric = PAPERS[paper]["metrics"][0]
        scenario = next(iter(PAPERS[paper]["scenarios"]))
        selected = select(paper, metric, scenario)
        times = pivot(selected, "wall_time", paper)
        machines = pivot(selected, "machines", paper)
        trace = go.Heatmap(
            z=np.log10(times),
            x=times.columns,
            y=times.index,
            text=times.map(lambda time: "" if np.isnan(time) else f"{time:.3g}"),
            texttemplate="%{text}",
            colorscale="Viridis",
            zmin=np.log10(TICKS[0]),
            zmax=np.log10(TICKS[-1]),
            colorbar={
                "title": {"text": "s"},
                "tickvals": np.log10(TICKS),
                "ticktext": [f"{tick:g}" for tick in TICKS],
            },
            customdata=machines,
            hovertemplate=(
                "%{y}, %{x}<br>%{text} s<br>machines: %{customdata}<extra></extra>"
            ),
        )
        layout = {
            "height": 140 + 40 * len(times.index),
            "yaxis.autorange": "reversed",
        }
        panels.append((PAPERS[paper]["citation"], [trace], layout))
    return with_menu(panels)


plot_times()
