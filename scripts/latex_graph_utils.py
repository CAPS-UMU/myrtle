import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
import numpy as np

def create_latex_diff_graph_FTO(
    df_sel_method, EXPERIMENT_LABELS, show_tiles=False
):
    """Creates the LaTeX publication-style reproduction of the diff graph omitting 'fastest observed'

    bars and legend entries, with FTO avg_ts displayed as a third line below the x-axis,
    and 'FTO' positioned outside the plot area without adding category whitespace.
    FTO and avg_ts labels are styled in italic text with color #00cc96.
    """
    # 1. Filter out 'fastest observed' from the selection methods
    all_methods = df_sel_method["sel_method"].unique().tolist()
    unique_methods = [
        m for m in all_methods if str(m).strip().lower() != "fastest observed"
    ]
    # ["naive mnk", "naive mnk, m | 8","naive mnk + myrtle pruning","deeploy","fastest observed","myrtle"]
    # Updated colors and hatch patterns omitting the fastest observed entries ('x' omitted)
    latex_colors = [
        "#636efa",#blue
        "#ef553b",#red
        "#ffa15a",#yellow/orange
        "#19d3f3",#cyan
        "#ab63fa",#purple
    ]
    hatch_patterns = ["/", "\\", "+", "-","."]

    # 2. Extract fastest observed avg_ts lookup per experiment
    df_fto = df_sel_method[
        df_sel_method["sel_method"].astype(str).str.strip().str.lower()
        == "fastest observed"
    ]
    fto_ts_map = {}
    for _, r in df_fto.iterrows():
        val = r.get("avg_ts")
        if pd.isna(val) or str(val).strip() == "" or str(val).strip().lower() == "n/a":
            val = r.get("min_ts", "")
        fto_ts_map[r["Experiment"]] = str(val) if pd.notna(val) else ""

    # 3. Format tick labels: Experiment name on top, colored italic FTO avg_ts underneath
    category_array = list(EXPERIMENT_LABELS)
    tick_labels = []
    for exp in EXPERIMENT_LABELS:
        ts_val = fto_ts_map.get(exp, "")
        if ts_val:
            styled_ts = f"<span style='color: #00cc96;'><i>{ts_val}</i></span>"
            tick_labels.append(f"{exp}<br>{styled_ts}")
        else:
            tick_labels.append(f"{exp}<br>")

    # 4. Compute global max across visible bars and whisker tops for y-axis headroom
    global_max = 0.0
    for _, row in df_sel_method.iterrows():
        if str(row.get("sel_method", "")).strip().lower() == "fastest observed":
            continue
        diff_val = row.get("diff", 0.0)
        max_diff_val = row.get("max_diff", diff_val)
        current_peak = max(
            diff_val if pd.notna(diff_val) else 0.0,
            max_diff_val if pd.notna(max_diff_val) else 0.0,
        )
        if current_peak > global_max:
            global_max = current_peak

    y_upper_limit = global_max * 1.08 if global_max > 0 else 10.0

    fig_latex = go.Figure()

    # 5. Populate bar traces for each method
    for i, method in enumerate(unique_methods):
        df_sub = df_sel_method[df_sel_method["sel_method"] == method].copy()
        df_sub = (
            df_sub.set_index("Experiment")
            .reindex(EXPERIMENT_LABELS)
            .reset_index()
        )

        bar_text = []
        whisker_tops = []

        for _, row in df_sub.iterrows():
            if pd.notna(row["diff"]):
                # pct = f"{row['diff_text']}"
                pct = f"<span style='font-size: 18px;'><b>{row['diff_text']}</b></span>"


                top_whisker = (
                    row["max_diff"]
                    if pd.notna(row.get("max_diff"))
                    else row["diff"]
                )
                whisker_tops.append(max(row["diff"], top_whisker))

                if show_tiles:
                    avg_val = row.get("avg_ts")
                    if (
                        pd.notna(avg_val)
                        and str(avg_val).strip() != ""
                        and str(avg_val).strip().lower() != "n/a"
                    ):
                        ts_val = str(avg_val)
                    else:
                        min_val = row.get("min_ts")
                        ts_val = str(min_val) if pd.notna(min_val) else ""

                    if ts_val:
                        bar_text.append(f"<b>{pct}</b><br>{ts_val}")
                    else:
                        bar_text.append(f"<b>{pct}</b>")
                else:
                    bar_text.append(f"<b>{pct}</b>")
            else:
                bar_text.append("")
                whisker_tops.append(0.0)

        error_plus = [
            max(0.0, row["max_diff"] - row["diff"])
            if pd.notna(row["diff"])
            else 0.0
            for _, row in df_sub.iterrows()
        ]
        error_minus = [
            max(0.0, row["diff"] - row["min_diff"])
            if pd.notna(row["diff"])
            else 0.0
            for _, row in df_sub.iterrows()
        ]

        pattern_shape = hatch_patterns[i % len(hatch_patterns)]
        bar_fill = latex_colors[i % len(latex_colors)]
        method_as_latex = f"{method}"

        # Trace 1: The visible colored bar with error whiskers
        fig_latex.add_trace(
            go.Bar(
                name=method_as_latex,
                x=df_sub["Experiment"],
                y=df_sub["diff"],
                offsetgroup=method,
                cliponaxis=False,
                marker=dict(
                    color=bar_fill,
                    pattern=dict(shape=pattern_shape, solidity=0.3, size=7),
                    line=dict(color="#111111", width=1.1),
                ),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=error_plus,
                    arrayminus=error_minus,
                    thickness=1.2,
                    width=4,
                    color="#111111",
                ),
                customdata=df_sub[
                    [
                        "min_ts",
                        "max_ts",
                        "diff_text",
                        "min_diff",
                        "max_diff",
                        "avg_ts",
                    ]
                ].to_numpy(),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Method: " + method + "<br>"
                    "Difference: %{customdata[2]}<br>"
                    "Avg TS: %{customdata[5]}<br>"
                    "Min Diff: %{customdata[3]:.2f}%<br>"
                    "Max Diff: %{customdata[4]:.2f}%<br>"
                    "Min TS: %{customdata[0]}<br>"
                    "Max TS: %{customdata[1]}<extra></extra>"
                ),
            )
        )

        # Trace 2: Invisible companion bar (border explicitly removed)
        fig_latex.add_trace(
            go.Bar(
                name=method_as_latex,
                x=df_sub["Experiment"],
                y=whisker_tops,
                offsetgroup=method,
                text=bar_text,
                textposition="outside",
                textfont=dict(size=13, color="#111111"),
                cliponaxis=False,
                marker=dict(
                    color="rgba(0,0,0,0)",
                    line=dict(color="rgba(0,0,0,0)", width=0),
                ),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # 6. Configure layout
    fig_latex.update_layout(
        barmode="group",
        bargap=0.02,
        bargroupgap=0,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(
            family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
            size=13,
            color="#111111",
        ),
        xaxis=dict(
            title=dict(
                text="Matrix Multiplication MxNxK",
                font=dict(size=14),
                standoff=12,
            ),
            type="category",
            categoryorder="array",
            categoryarray=category_array,
            tickmode="array",
            tickvals=category_array,
            ticktext=tick_labels,
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=False,
        ),
        yaxis=dict(
            title=dict(
                text="Percentage (%) Difference from Fastest Tile Observed (FTO)",
                font=dict(size=14),
            ),
            range=[0, y_upper_limit],
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=True,
            gridcolor="#E2E2E2",
            gridwidth=0.8,
            zeroline=True,
            zerolinecolor="#111111",
            zerolinewidth=1.0,
            automargin=False,
        ),
        annotations=[
            dict(
                text="<b>Tile Selection Methods</b>",
                xref="paper",
                yref="paper",
                x=0.0,
                y=1.06,
                xanchor="left",
                yanchor="middle",
                showarrow=False,
                font=dict(
                    family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                    size=14,
                    color="#111111",
                ),
            ),
            # FTO annotation styled in italic and colored #00cc96
            dict(
                text="<span style='color: #00cc96;'><i><b>FTO</b></i></span>",
                xref="paper",
                yref="paper",
                x=-0.015,
                y=-0.11,
                xanchor="right",
                yanchor="middle",
                showarrow=False,
                font=dict(
                    family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                    size=13,
                ),
            ),
        ],
        legend=dict(
            orientation="h",
            x=1.0,
            xanchor="right",
            y=1.06,
            yanchor="middle",
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor="#111111",
            borderwidth=1.0,
        ),
        margin=dict(t=55, b=90, l=75, r=40),
    )

    return fig_latex

def create_latex_diff_graph_whisker_above(
    df_sel_method, EXPERIMENT_LABELS, show_tiles=False
):
    """Creates the LaTeX publication-style reproduction of the diff graph using sans-serif typography.

    If show_tiles is True:
    - Displays 'avg_ts' (or 'min_ts' if 'avg_ts' is empty) directly beneath the percentage.
    - Sets the percentage to bold font and positions it higher.
    - Displays the tile size value at the same font size as the percentage.
    Percentage and ts labels are placed cleanly above the error whiskers without ghost outlines.
    """
    unique_methods = df_sel_method["sel_method"].unique().tolist()

# ["naive mnk", "naive mnk, m | 8","naive mnk + myrtle pruning","deeploy","fastest observed","myrtle"]
    # Updated colors and hatch patterns omitting the fastest observed entries ('x' omitted)
    latex_colors = [
        "#636efa",#blue
        "#ef553b",#red
        "#ffa15a",#yellow/orange
        "#19d3f3",#cyan
        "#ab63fa",#purple
    ]
    hatch_patterns = ["/", "\\", "+", "-","."]

    # Compute global max across all visible bars and whisker tops to set y-axis headroom
    global_max = 0.0
    for _, row in df_sel_method.iterrows():
        diff_val = row.get("diff", 0.0)
        max_diff_val = row.get("max_diff", diff_val)
        current_peak = max(
            diff_val if pd.notna(diff_val) else 0.0,
            max_diff_val if pd.notna(max_diff_val) else 0.0,
        )
        if current_peak > global_max:
            global_max = current_peak

    y_upper_limit = global_max * 1.05 if global_max > 0 else 10.0

    fig_latex = go.Figure()

    for i, method in enumerate(unique_methods):
        df_sub = df_sel_method[df_sel_method["sel_method"] == method].copy()
        df_sub = df_sub.set_index("Experiment").reindex(EXPERIMENT_LABELS).reset_index()

        bar_text = []
        whisker_tops = []

        for _, row in df_sub.iterrows():
            if pd.notna(row["diff"]):
                pct = f"{row['diff_text']}"

                top_whisker = (
                    row["max_diff"] if pd.notna(row.get("max_diff")) else row["diff"]
                )
                whisker_tops.append(max(row["diff"], top_whisker))

                if show_tiles:
                    avg_val = row.get("avg_ts")
                    if (
                        pd.notna(avg_val)
                        and str(avg_val).strip() != ""
                        and str(avg_val).strip().lower() != "n/a"
                    ):
                        ts_val = str(avg_val)
                    else:
                        min_val = row.get("min_ts")
                        ts_val = str(min_val) if pd.notna(min_val) else ""

                    if ts_val:
                        bar_text.append(f"<b>{pct}</b><br>{ts_val}")
                    else:
                        bar_text.append(f"<b>{pct}</b>")
                else:
                    bar_text.append(f"<b>{pct}</b>")
            else:
                bar_text.append("")
                whisker_tops.append(0.0)

        error_plus = [
            max(0.0, row["max_diff"] - row["diff"]) if pd.notna(row["diff"]) else 0.0
            for _, row in df_sub.iterrows()
        ]
        error_minus = [
            max(0.0, row["diff"] - row["min_diff"]) if pd.notna(row["diff"]) else 0.0
            for _, row in df_sub.iterrows()
        ]

        pattern_shape = hatch_patterns[i % len(hatch_patterns)]
        bar_fill = latex_colors[i % len(latex_colors)]
        method_as_latex = f"{method}"

        # Trace 1: The visible colored bar with error whiskers
        fig_latex.add_trace(
            go.Bar(
                name=method_as_latex,
                x=df_sub["Experiment"],
                y=df_sub["diff"],
                offsetgroup=method,
                cliponaxis=False,
                marker=dict(
                    color=bar_fill,
                    pattern=dict(shape=pattern_shape, solidity=0.3, size=7),
                    line=dict(color="#111111", width=1.1),
                ),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=error_plus,
                    arrayminus=error_minus,
                    thickness=1.2,
                    width=4,
                    color="#111111",
                ),
                customdata=df_sub[
                    [
                        "min_ts",
                        "max_ts",
                        "diff_text",
                        "min_diff",
                        "max_diff",
                        "avg_ts",
                    ]
                ].to_numpy(),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Method: " + method + "<br>"
                    "Difference: %{customdata[2]}<br>"
                    "Avg TS: %{customdata[5]}<br>"
                    "Min Diff: %{customdata[3]:.2f}%<br>"
                    "Max Diff: %{customdata[4]:.2f}%<br>"
                    "Min TS: %{customdata[0]}<br>"
                    "Max TS: %{customdata[1]}<extra></extra>"
                ),
            )
        )

        # Trace 2: Invisible companion bar (border explicitly removed)
        fig_latex.add_trace(
            go.Bar(
                name=method_as_latex,
                x=df_sub["Experiment"],
                y=whisker_tops,
                offsetgroup=method,
                text=bar_text,
                textposition="outside",
                textfont=dict(size=13, color="#111111"),
                cliponaxis=False,
                marker=dict(
                    color="rgba(0,0,0,0)",
                    line=dict(
                        color="rgba(0,0,0,0)", width=0
                    ),  # Eliminates the ghost outline
                ),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig_latex.update_layout(
        barmode="group",
        bargap=0.02,
        bargroupgap=0,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(
            family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
            size=13,
            color="#111111",
        ),
        xaxis=dict(
            title=dict(
                text="Matrix Multiplication MxNxK",
                font=dict(size=14),
            ),
            type="category",
            categoryorder="array",
            categoryarray=EXPERIMENT_LABELS,
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=False,
        ),
        yaxis=dict(
            title=dict(
                text="Percentage (%) Difference from Fastest Tile Observed (FTO)",
                font=dict(size=14),
            ),
            range=[0, y_upper_limit],
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=True,
            gridcolor="#E2E2E2",
            gridwidth=0.8,
            zeroline=True,
            zerolinecolor="#111111",
            zerolinewidth=1.0,
            automargin=True,
        ),
        annotations=[
            dict(
                text="<b>Tile Selection Methods</b>",
                xref="paper",
                yref="paper",
                x=0.0,
                y=1.06,
                xanchor="left",
                yanchor="middle",
                showarrow=False,
                font=dict(
                    family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                    size=14,
                    color="#111111",
                ),
            )
        ],
        legend=dict(
            orientation="h",
            x=1.0,
            xanchor="right",
            y=1.06,
            yanchor="middle",
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor="#111111",
            borderwidth=1.0,
        ),
        margin=dict(t=55, b=65, l=65, r=40),
    )

    return fig_latex


def create_latex_diff_graph_whisker_overlap(
    df_sel_method, EXPERIMENT_LABELS, show_tiles=False
):
    """Creates the LaTeX publication-style reproduction of the diff graph using sans-serif typography.

    If show_tiles is True:
    - Displays 'avg_ts' (or 'min_ts' if 'avg_ts' is empty) directly beneath the percentage.
    - Sets the percentage to bold font and positions it higher.
    - Displays the tile size value at the same font size as the percentage.
    Title and horizontal legend are placed side-by-side along the same horizontal line above the plot.
    """
    unique_methods = df_sel_method["sel_method"].unique().tolist()

    latex_colors = [
        "#636efa",
        "#ef553b",
        "#00cc96",
        "#ab63fa",
        "#ffa15a",
        "#19d3f3",
    ]
    hatch_patterns = ["/", "\\", "x", ".", "+", "-"]

    fig_latex = go.Figure()

    for i, method in enumerate(unique_methods):
        df_sub = df_sel_method[df_sel_method["sel_method"] == method].copy()
        df_sub = df_sub.set_index("Experiment").reindex(EXPERIMENT_LABELS).reset_index()

        bar_text = []
        for _, row in df_sub.iterrows():
            if pd.notna(row["diff"]):
                pct = f"{row['diff_text']}"
                if show_tiles:
                    # Resolve avg_ts with fallback to min_ts if empty/na/'n/a'
                    avg_val = row.get("avg_ts")
                    if (
                        pd.notna(avg_val)
                        and str(avg_val).strip() != ""
                        and str(avg_val).strip().lower() != "n/a"
                    ):
                        ts_val = str(avg_val)
                    else:
                        min_val = row.get("min_ts")
                        ts_val = str(min_val) if pd.notna(min_val) else ""

                    if ts_val:
                        bar_text.append(f"<b>{pct}</b><br>{ts_val}")
                    else:
                        bar_text.append(f"<b>{pct}</b>")
                else:
                    bar_text.append(f"<b>{pct}</b>")
            else:
                bar_text.append("")

        error_plus = [
            max(0.0, row["max_diff"] - row["diff"]) if pd.notna(row["diff"]) else 0.0
            for _, row in df_sub.iterrows()
        ]
        error_minus = [
            max(0.0, row["diff"] - row["min_diff"]) if pd.notna(row["diff"]) else 0.0
            for _, row in df_sub.iterrows()
        ]

        pattern_shape = hatch_patterns[i % len(hatch_patterns)]
        bar_fill = latex_colors[i % len(latex_colors)]
        method_as_latex = f"{method}"

        fig_latex.add_trace(
            go.Bar(
                name=method_as_latex,
                x=df_sub["Experiment"],
                y=df_sub["diff"],
                text=bar_text,
                textposition="outside",
                textfont=dict(size=13),
                cliponaxis=False,
                marker=dict(
                    color=bar_fill,
                    pattern=dict(shape=pattern_shape, solidity=0.3, size=7),
                    line=dict(color="#111111", width=1.1),
                ),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=error_plus,
                    arrayminus=error_minus,
                    thickness=1.2,
                    width=4,
                    color="#111111",
                ),
                customdata=df_sub[
                    [
                        "min_ts",
                        "max_ts",
                        "diff_text",
                        "min_diff",
                        "max_diff",
                        "avg_ts",
                    ]
                ].to_numpy(),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Method: " + method + "<br>"
                    "Difference: %{customdata[2]}<br>"
                    "Avg TS: %{customdata[5]}<br>"
                    "Min Diff: %{customdata[3]:.2f}%<br>"
                    "Max Diff: %{customdata[4]:.2f}%<br>"
                    "Min TS: %{customdata[0]}<br>"
                    "Max TS: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    fig_latex.update_layout(
        barmode="group",
        bargap=0.02,
        bargroupgap=0,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(
            family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
            size=13,
            color="#111111",
        ),
        xaxis=dict(
            title=dict(
                text="Matrix Multiplication MxNxK",
                font=dict(size=14),
            ),
            type="category",
            categoryorder="array",
            categoryarray=EXPERIMENT_LABELS,
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=False,
        ),
        yaxis=dict(
            title=dict(
                text="% Difference from Fastest Observed",
                font=dict(size=14),
            ),
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=True,
            gridcolor="#E2E2E2",
            gridwidth=0.8,
            zeroline=True,
            zerolinecolor="#111111",
            zerolinewidth=1.0,
            automargin=True,
        ),
        # Render the title as an annotation to bypass the [0, 1] range limit
        annotations=[
            dict(
                text="<b>Cycle Count Percentage Difference Across Tile Selection Methods</b>",
                xref="paper",
                yref="paper",
                x=0.0,
                y=1.06,
                xanchor="left",
                yanchor="middle",
                showarrow=False,
                font=dict(
                    family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                    size=14,
                    color="#111111",
                ),
            )
        ],
        legend=dict(
            orientation="h",
            x=1.0,
            xanchor="right",
            y=1.06,
            yanchor="middle",
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor="#111111",
            borderwidth=1.0,
        ),
        margin=dict(t=55, b=65, l=65, r=40),
    )

    return fig_latex


def create_latex_diff_graph_legend_above(
    df_sel_method, EXPERIMENT_LABELS, show_tiles=False
):
    """Creates the LaTeX publication-style reproduction of the diff graph using sans-serif typography.

    If show_tiles is True:
    - Displays 'avg_ts' (or 'min_ts' if 'avg_ts' is empty) directly beneath the percentage.
    - Sets the percentage to bold font and positions it higher.
    - Displays the tile size value at the same font size as the percentage.
    Legend is centered horizontally above the bar plot below the title.
    """
    unique_methods = df_sel_method["sel_method"].unique().tolist()

    latex_colors = [
        "#636efa",
        "#ef553b",
        "#00cc96",
        "#ab63fa",
        "#ffa15a",
        "#19d3f3",
    ]
    hatch_patterns = ["/", "\\", "x", ".", "+", "-"]

    fig_latex = go.Figure()

    for i, method in enumerate(unique_methods):
        df_sub = df_sel_method[df_sel_method["sel_method"] == method].copy()
        df_sub = df_sub.set_index("Experiment").reindex(EXPERIMENT_LABELS).reset_index()

        bar_text = []
        for _, row in df_sub.iterrows():
            if pd.notna(row["diff"]):
                pct = f"{row['diff_text']}"
                if show_tiles:
                    # Resolve avg_ts with fallback to min_ts if empty/na/'n/a'
                    avg_val = row.get("avg_ts")
                    if (
                        pd.notna(avg_val)
                        and str(avg_val).strip() != ""
                        and str(avg_val).strip().lower() != "n/a"
                    ):
                        ts_val = str(avg_val)
                    else:
                        min_val = row.get("min_ts")
                        ts_val = str(min_val) if pd.notna(min_val) else ""

                    if ts_val:
                        bar_text.append(f"<b>{pct}</b><br>{ts_val}")
                    else:
                        bar_text.append(f"<b>{pct}</b>")
                else:
                    bar_text.append(f"<b>{pct}</b>")
            else:
                bar_text.append("")

        error_plus = [
            max(0.0, row["max_diff"] - row["diff"]) if pd.notna(row["diff"]) else 0.0
            for _, row in df_sub.iterrows()
        ]
        error_minus = [
            max(0.0, row["diff"] - row["min_diff"]) if pd.notna(row["diff"]) else 0.0
            for _, row in df_sub.iterrows()
        ]

        pattern_shape = hatch_patterns[i % len(hatch_patterns)]
        bar_fill = latex_colors[i % len(latex_colors)]
        method_as_latex = f"{method}"

        fig_latex.add_trace(
            go.Bar(
                name=method_as_latex,
                x=df_sub["Experiment"],
                y=df_sub["diff"],
                text=bar_text,
                textposition="outside",
                textfont=dict(size=13),
                cliponaxis=False,
                marker=dict(
                    color=bar_fill,
                    pattern=dict(shape=pattern_shape, solidity=0.3, size=7),
                    line=dict(color="#111111", width=1.1),
                ),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=error_plus,
                    arrayminus=error_minus,
                    thickness=1.2,
                    width=4,
                    color="#111111",
                ),
                customdata=df_sub[
                    [
                        "min_ts",
                        "max_ts",
                        "diff_text",
                        "min_diff",
                        "max_diff",
                        "avg_ts",
                    ]
                ].to_numpy(),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Method: " + method + "<br>"
                    "Difference: %{customdata[2]}<br>"
                    "Avg TS: %{customdata[5]}<br>"
                    "Min Diff: %{customdata[3]:.2f}%<br>"
                    "Max Diff: %{customdata[4]:.2f}%<br>"
                    "Min TS: %{customdata[0]}<br>"
                    "Max TS: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    fig_latex.update_layout(
        barmode="group",
        bargap=0.06,
        bargroupgap=0.02,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(
            family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
            size=13,
            color="#111111",
        ),
        xaxis=dict(
            title=dict(
                text="Matrix Multiplication MxNxK",
                font=dict(size=14),
            ),
            type="category",
            categoryorder="array",
            categoryarray=EXPERIMENT_LABELS,
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=False,
        ),
        yaxis=dict(
            title=dict(
                text="% Difference from Fastest Observed",
                font=dict(size=14),
            ),
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=True,
            gridcolor="#E2E2E2",
            gridwidth=0.8,
            zeroline=True,
            zerolinecolor="#111111",
            zerolinewidth=1.0,
            automargin=True,
        ),
        # Horizontal legend centered above the graph and below the title
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.02,
            yanchor="bottom",
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor="#111111",
            borderwidth=1.0,
        ),
        # Increased top margin (t=115) for title + legend; reduced right margin (r=40)
        margin=dict(t=115, b=65, l=65, r=40),
        title=dict(
            text="Cycle Count Percentage Difference Across Tile Selection Methods",
            x=0.5,
            xanchor="center",
            y=0.98,
            yanchor="top",
            font=dict(size=16),
        ),
    )

    return fig_latex


def create_latex_diff_graph_legend_right(
    df_sel_method, EXPERIMENT_LABELS, show_tiles=False
):
    """Creates the LaTeX publication-style reproduction of the diff graph using sans-serif typography.

    If show_tiles is True:
    - Displays 'avg_ts' (or 'min_ts' if 'avg_ts' is empty) directly beneath the percentage.
    - Sets the percentage to bold font and positions it higher.
    - Displays the tile size value at the same font size as the percentage.
    """
    unique_methods = df_sel_method["sel_method"].unique().tolist()

    latex_colors = [
        "#636efa",
        "#ef553b",
        "#00cc96",
        "#ab63fa",
        "#ffa15a",
        "#19d3f3",
    ]
    hatch_patterns = ["/", "\\", "x", ".", "+", "-"]

    fig_latex = go.Figure()

    for i, method in enumerate(unique_methods):
        df_sub = df_sel_method[df_sel_method["sel_method"] == method].copy()
        df_sub = df_sub.set_index("Experiment").reindex(EXPERIMENT_LABELS).reset_index()

        bar_text = []
        for _, row in df_sub.iterrows():
            if pd.notna(row["diff"]):
                pct = f"{row['diff_text']}"
                if show_tiles:
                    # 1. Resolve avg_ts with fallback to min_ts if empty/na/'n/a'
                    avg_val = row.get("avg_ts")
                    if (
                        pd.notna(avg_val)
                        and str(avg_val).strip() != ""
                        and str(avg_val).strip().lower() != "n/a"
                    ):
                        ts_val = str(avg_val)
                    else:
                        min_val = row.get("min_ts")
                        ts_val = str(min_val) if pd.notna(min_val) else ""

                    # 2. Bold percentage placed higher via stacked line break, same font size for ts
                    if ts_val:
                        bar_text.append(f"<b>{pct}</b><br>{ts_val}")
                    else:
                        bar_text.append(f"<b>{pct}</b>")
                else:
                    bar_text.append(f"<b>{pct}</b>")
            else:
                bar_text.append("")

        error_plus = [
            max(0.0, row["max_diff"] - row["diff"]) if pd.notna(row["diff"]) else 0.0
            for _, row in df_sub.iterrows()
        ]
        error_minus = [
            max(0.0, row["diff"] - row["min_diff"]) if pd.notna(row["diff"]) else 0.0
            for _, row in df_sub.iterrows()
        ]

        pattern_shape = hatch_patterns[i % len(hatch_patterns)]
        bar_fill = latex_colors[i % len(latex_colors)]
        method_as_latex = f"{method}"

        fig_latex.add_trace(
            go.Bar(
                name=method_as_latex,
                x=df_sub["Experiment"],
                y=df_sub["diff"],
                text=bar_text,
                textposition="outside",
                textfont=dict(size=13),
                cliponaxis=False,
                marker=dict(
                    color=bar_fill,
                    pattern=dict(shape=pattern_shape, solidity=0.3, size=7),
                    line=dict(color="#111111", width=1.1),
                ),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=error_plus,
                    arrayminus=error_minus,
                    thickness=1.2,
                    width=4,
                    color="#111111",
                ),
                customdata=df_sub[
                    [
                        "min_ts",
                        "max_ts",
                        "diff_text",
                        "min_diff",
                        "max_diff",
                        "avg_ts",
                    ]
                ].to_numpy(),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Method: " + method + "<br>"
                    "Difference: %{customdata[2]}<br>"
                    "Avg TS: %{customdata[5]}<br>"
                    "Min Diff: %{customdata[3]:.2f}%<br>"
                    "Max Diff: %{customdata[4]:.2f}%<br>"
                    "Min TS: %{customdata[0]}<br>"
                    "Max TS: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    fig_latex.update_layout(
        barmode="group",
        bargap=0.06,
        bargroupgap=0,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(
            family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
            size=13,
            color="#111111",
        ),
        xaxis=dict(
            title=dict(
                text="Matrix Multiplication MxNxK",
                font=dict(size=14),
            ),
            type="category",
            categoryorder="array",
            categoryarray=EXPERIMENT_LABELS,
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=False,
        ),
        yaxis=dict(
            title=dict(
                text="% Difference from Fastest Observed",
                font=dict(size=14),
            ),
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=True,
            gridcolor="#E2E2E2",
            gridwidth=0.8,
            zeroline=True,
            zerolinecolor="#111111",
            zerolinewidth=1.0,
            automargin=True,
        ),
        legend=dict(
            title=dict(text="Tile Selection Method"),
            x=1.02,
            xanchor="left",
            y=1.0,
            yanchor="top",
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor="#111111",
            borderwidth=1.0,
        ),
        # Generous top margin (t=85) to accommodate two stacked full-sized labels above bars
        margin=dict(t=85, b=65, l=65, r=180),
        title=dict(
            text="Cycle Count Percentage Difference Across Tile Selection Methods",
            x=0.5,
            xanchor="center",
            font=dict(size=16),
        ),
    )

    return fig_latex


def create_latex_diff_graph2(df_sel_method, EXPERIMENT_LABELS):
    """Creates the LaTeX publication-style reproduction of the diff graph."""
    unique_methods = df_sel_method["sel_method"].unique().tolist()

    latex_colors = ["#636efa", "#ef553b", "#00cc96", "#ab63fa", "#ffa15a", "#19d3f3"]
    # latex_colors = ["#4A6FA5", "#C85A53", "#5C996B", "#8C6D9E", "#D9822B", "#4E9F9F"]
    hatch_patterns = ["/", "\\", "x", ".", "+", "-"]

    fig_latex = go.Figure()

    for i, method in enumerate(unique_methods):
        df_sub = df_sel_method[df_sel_method["sel_method"] == method].copy()
        df_sub = df_sub.set_index("Experiment").reindex(EXPERIMENT_LABELS).reset_index()

        pct_only = [
            f"{row['diff_text']}" if pd.notna(row["diff"]) else ""
            for _, row in df_sub.iterrows()
        ]

        error_plus = [
            max(0.0, row["max_diff"] - row["diff"]) if pd.notna(row["diff"]) else 0.0
            for _, row in df_sub.iterrows()
        ]
        error_minus = [
            max(0.0, row["diff"] - row["min_diff"]) if pd.notna(row["diff"]) else 0.0
            for _, row in df_sub.iterrows()
        ]

        pattern_shape = hatch_patterns[i % len(hatch_patterns)]
        bar_fill = latex_colors[i % len(latex_colors)]
        method_as_latex = f"{method}"
        fig_latex.add_trace(
            go.Bar(
                name=method_as_latex,  # f"\\text{{{method}}}",
                x=df_sub["Experiment"],
                y=df_sub["diff"],
                text=pct_only,
                textposition="outside",
                cliponaxis=False,
                marker=dict(
                    color=bar_fill,
                    pattern=dict(shape=pattern_shape, solidity=0.3, size=7),
                    line=dict(color="#111111", width=1.1),
                ),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=error_plus,
                    arrayminus=error_minus,
                    thickness=1.2,
                    width=4,
                    color="#111111",
                ),
                customdata=df_sub[
                    ["min_ts", "max_ts", "diff_text", "min_diff", "max_diff"]
                ].to_numpy(),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Method: " + method + "<br>"
                    "Difference: %{customdata[2]}<br>"
                    "Min Diff: %{customdata[3]:.2f}%<br>"
                    "Max Diff: %{customdata[4]:.2f}%<br>"
                    "Min TS: %{customdata[0]}<br>"
                    "Max TS: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    fig_latex.update_layout(
        barmode="group",
        bargap=0.06,
        bargroupgap=0,  # 0.03,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(
            family="CMU Serif, Computer Modern, Latin Modern Roman, Times New Roman, serif",
            size=13,
            color="#111111",
        ),
        xaxis=dict(
            title=dict(
                text="Matrix Multiplication MxNxK",  # "$\\text{Experiment } (M \\times N \\times K)$",
                font=dict(size=14),
            ),
            type="category",
            categoryorder="array",
            categoryarray=EXPERIMENT_LABELS,
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=False,
        ),
        yaxis=dict(
            title=dict(
                text="% Difference from Fastest Observed",
                font=dict(size=14),
            ),
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=True,
            gridcolor="#E2E2E2",
            gridwidth=0.8,
            zeroline=True,
            zerolinecolor="#111111",
            zerolinewidth=1.0,
            automargin=True,
        ),
        legend=dict(
            title=dict(text="Tile Selection Method"),
            x=1.02,
            xanchor="left",
            y=1.0,
            yanchor="top",
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor="#111111",
            borderwidth=1.0,
        ),
        margin=dict(t=70, b=65, l=65, r=180),
        title=dict(
            text="Cycle Count Percentage Difference Across Tile Selection Methods",
            x=0.5,
            xanchor="center",
            font=dict(size=16),
        ),
    )

    return fig_latex


def export_diff_graph_to_pdf(
    fig: go.Figure,
    out_dir: str | Path,
    filename: str = "comparison_plot.pdf",
    target_width_in: float = 7.0,
    target_height_in: float = 3.5,
) -> Path:
    """Adapts layout typography and margins of the diff graph for a 7-inch print width

    and exports it as a 1:1 vector PDF.

    Parameters:
    -----------
    fig : go.Figure
        The figure returned by create_latex_diff_graph_whisker_overlap.
    out_dir : str | Path
        Directory where the exported PDF will be saved.
    filename : str
        Name of the exported PDF file (default: "comparison_plot.pdf").
    target_width_in : float
        Target document width in inches (default: 7.0).
    target_height_in : float
        Target document height in inches (default: 3.5).

    Returns:
    --------
    Path:
        Path to the saved PDF file.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    out_pdf_file = out_path / filename

    # Standard PDF/PostScript conversion factor (72 pt per inch)
    dpi = 72
    target_w = int(target_width_in * dpi)  # 504 pt for 7.0 in
    target_h = int(target_height_in * dpi)  # 252 pt for 3.5 in

    # 1. Adapt layout proportions for 504x252 pt canvas
    fig.update_layout(
        width=target_w,
        height=target_h,
        font=dict(
            family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
            size=8,
            color="#111111",
        ),
        margin=dict(t=38, b=30, l=35, r=15),
        annotations=[
            dict(
                text="<b>Cycle Count % Difference Across Methods</b>",
                xref="paper",
                yref="paper",
                x=0.0,
                y=1.14,
                xanchor="left",
                yanchor="middle",
                showarrow=False,
                font=dict(size=8.5, color="#111111"),
            )
        ],
        legend=dict(
            orientation="h",
            x=1.0,
            xanchor="right",
            y=1.14,
            yanchor="middle",
            font=dict(size=7.5),
            traceorder="normal",
            itemwidth=30,
            bgcolor="rgba(255, 255, 255, 0.9)",
            bordercolor="#111111",
            borderwidth=0.8,
        ),
        xaxis=dict(
            title=dict(font=dict(size=9)),
            tickfont=dict(size=8),
            ticklen=3,
            tickwidth=0.8,
        ),
        yaxis=dict(
            title=dict(font=dict(size=9)),
            tickfont=dict(size=8),
            ticklen=3,
            tickwidth=0.8,
        ),
    )

    # 2. Proportionally scale labels above the bars
    fig.for_each_trace(
        lambda t: t.update(textfont=dict(size=7.5)) if hasattr(t, "textfont") else None
    )

    # 3. Write 1:1 vector PDF
    fig.write_image(
        str(out_pdf_file),
        width=target_w,
        height=target_h,
        scale=1,
    )

    return out_pdf_file

def create_latex_diff_graph(
    df_sel_method, EXPERIMENT_LABELS, show_tiles=False
):
    """Creates the LaTeX publication-style reproduction of the diff graph using sans-serif typography.

    If show_tiles is True:
    - Displays 'avg_ts' (or 'min_ts' if 'avg_ts' is empty) directly beneath the percentage.
    - Sets the percentage to bold font and positions it higher.
    - Displays the tile size value at the same font size as the percentage.
    Percentage and ts labels are placed cleanly above the error whiskers without ghost outlines.
    Horizontal legend is placed below the graph title and above the bars with a leading legend title.
    """
    unique_methods = df_sel_method["sel_method"].unique().tolist()

    latex_colors = [
        "#636efa",
        "#ef553b",
        "#00cc96",
        "#ab63fa",
        "#ffa15a",
        "#19d3f3",
    ]
    hatch_patterns = ["/", "\\", "x", ".", "+", "-"]

    # Compute global max across all visible bars and whisker tops to set y-axis headroom
    global_max = 0.0
    for _, row in df_sel_method.iterrows():
        diff_val = row.get("diff", 0.0)
        max_diff_val = row.get("max_diff", diff_val)
        current_peak = max(
            diff_val if pd.notna(diff_val) else 0.0,
            max_diff_val if pd.notna(max_diff_val) else 0.0,
        )
        if current_peak > global_max:
            global_max = current_peak

    y_upper_limit = global_max * 1.12 if global_max > 0 else 10.0

    fig_latex = go.Figure()

    for i, method in enumerate(unique_methods):
        df_sub = df_sel_method[df_sel_method["sel_method"] == method].copy()
        df_sub = df_sub.set_index("Experiment").reindex(EXPERIMENT_LABELS).reset_index()

        bar_text = []
        whisker_tops = []

        for _, row in df_sub.iterrows():
            if pd.notna(row["diff"]):
                pct = f"{row['diff_text']}"

                top_whisker = (
                    row["max_diff"] if pd.notna(row.get("max_diff")) else row["diff"]
                )
                whisker_tops.append(max(row["diff"], top_whisker))

                if show_tiles:
                    avg_val = row.get("avg_ts")
                    if (
                        pd.notna(avg_val)
                        and str(avg_val).strip() != ""
                        and str(avg_val).strip().lower() != "n/a"
                    ):
                        ts_val = str(avg_val)
                    else:
                        min_val = row.get("min_ts")
                        ts_val = str(min_val) if pd.notna(min_val) else ""

                    if ts_val:
                        bar_text.append(f"<b>{pct}</b><br>{ts_val}")
                    else:
                        bar_text.append(f"<b>{pct}</b>")
                else:
                    bar_text.append(f"<b>{pct}</b>")
            else:
                bar_text.append("")
                whisker_tops.append(0.0)

        error_plus = [
            max(0.0, row["max_diff"] - row["diff"]) if pd.notna(row["diff"]) else 0.0
            for _, row in df_sub.iterrows()
        ]
        error_minus = [
            max(0.0, row["diff"] - row["min_diff"]) if pd.notna(row["diff"]) else 0.0
            for _, row in df_sub.iterrows()
        ]

        pattern_shape = hatch_patterns[i % len(hatch_patterns)]
        bar_fill = latex_colors[i % len(latex_colors)]
        method_as_latex = f"{method}"

        # Trace 1: The visible colored bar with error whiskers
        fig_latex.add_trace(
            go.Bar(
                name=method_as_latex,
                x=df_sub["Experiment"],
                y=df_sub["diff"],
                offsetgroup=method,
                cliponaxis=False,
                marker=dict(
                    color=bar_fill,
                    pattern=dict(shape=pattern_shape, solidity=0.3, size=7),
                    line=dict(color="#111111", width=1.1),
                ),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=error_plus,
                    arrayminus=error_minus,
                    thickness=1.2,
                    width=4,
                    color="#111111",
                ),
                customdata=df_sub[
                    [
                        "min_ts",
                        "max_ts",
                        "diff_text",
                        "min_diff",
                        "max_diff",
                        "avg_ts",
                    ]
                ].to_numpy(),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Method: " + method + "<br>"
                    "Difference: %{customdata[2]}<br>"
                    "Avg TS: %{customdata[5]}<br>"
                    "Min Diff: %{customdata[3]:.2f}%<br>"
                    "Max Diff: %{customdata[4]:.2f}%<br>"
                    "Min TS: %{customdata[0]}<br>"
                    "Max TS: %{customdata[1]}<extra></extra>"
                ),
            )
        )

        # Trace 2: Invisible companion bar (border explicitly removed)
        fig_latex.add_trace(
            go.Bar(
                name=method_as_latex,
                x=df_sub["Experiment"],
                y=whisker_tops,
                offsetgroup=method,
                text=bar_text,
                textposition="outside",
                textfont=dict(size=13, color="#111111"),
                cliponaxis=False,
                marker=dict(
                    color="rgba(0,0,0,0)",
                    line=dict(
                        color="rgba(0,0,0,0)", width=0
                    ),  # Eliminates the ghost outline
                ),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig_latex.update_layout(
        barmode="group",
        bargap=0.02,
        bargroupgap=0,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(
            family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
            size=13,
            color="#111111",
        ),
        xaxis=dict(
            title=dict(
                text="Matrix Multiplication MxNxK",
                font=dict(size=14),
            ),
            type="category",
            categoryorder="array",
            categoryarray=EXPERIMENT_LABELS,
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=False,
        ),
        yaxis=dict(
            title=dict(
                text="% Difference from Fastest Observed",
                font=dict(size=14),
            ),
            range=[0, y_upper_limit],
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=True,
            gridcolor="#E2E2E2",
            gridwidth=0.8,
            zeroline=True,
            zerolinecolor="#111111",
            zerolinewidth=1.0,
            automargin=True,
        ),
        annotations=[
            dict(
                text="<b>Cycle Count Percentage Difference Across Tile Selection Methods</b>",
                xref="paper",
                yref="paper",
                x=0.0,
                y=1.14,
                xanchor="left",
                yanchor="bottom",
                showarrow=False,
                font=dict(
                    family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                    size=14,
                    color="#111111",
                ),
            )
        ],
        legend=dict(
            title=dict(
                text="<b>Tile Selection Method:</b>&nbsp;&nbsp;",
                font=dict(
                    size=13,
                    family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                ),
            ),
            orientation="h",
            x=0.0,
            xanchor="left",
            y=1.04,
            yanchor="bottom",
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor="#111111",
            borderwidth=1.0,
        ),
        margin=dict(t=75, b=65, l=65, r=40),
    )

    return fig_latex

def create_latex_diff_graph_whisker_above_continuous(
    df_sel_method, EXPERIMENT_LABELS, show_tiles=False
):
    """Creates a publication-style grouped bar graph with sans-serif typography.

    Features:
    - Tight continuous geometry packing with equal inter-group gaps.
    - Outer edge margin before group 1 and after the final group matched to half the inter-group gap.
    - Bold percentages and tile size text positioned cleanly above error whiskers using transparent companion bars without ghost outlines.
    - Header annotation and horizontal legend sharing the same horizontal baseline above the plot.
    """
    unique_methods = df_sel_method["sel_method"].unique().tolist()
    latex_colors = [
        "#636efa",
        "#ef553b",
        "#00cc96",
        "#ab63fa",
        "#ffa15a",
        "#19d3f3",
    ]
    hatch_patterns = ["/", "\\", "x", "+", "-","."]

    # 1. Count actual non-null bars present per experiment
    num_exps = len(EXPERIMENT_LABELS)
    bars_per_exp = []
    for exp in EXPERIMENT_LABELS:
        sub = df_sel_method[
            (df_sel_method["Experiment"] == exp) & (df_sel_method["diff"].notna())
        ]
        bars_per_exp.append(len(sub))

    # 2. Geometry calculations: allocate 95% to bars and 5% to inter-group gaps
    total_bars = sum(bars_per_exp)
    total_axis_span = 100.0

    bar_width = (total_axis_span * 0.98) / total_bars
    inter_group_gap = (total_axis_span * 0.02) / (num_exps - 1) if num_exps > 1 else 0.0

    # 3. Compute continuous x-coordinates for every bar and group center ticks
    exp_x_coords = {}
    exp_center_ticks = []
    current_left = 0.0

    for exp, n_bars in zip(EXPERIMENT_LABELS, bars_per_exp):
        group_width = n_bars * bar_width
        center_x = current_left + group_width / 2.0
        exp_center_ticks.append(center_x)

        sub = df_sel_method[df_sel_method["Experiment"] == exp]
        present_methods = [
            m
            for m in unique_methods
            if m in sub["sel_method"].values
            and pd.notna(sub.loc[sub["sel_method"] == m, "diff"].values[0])
        ]

        exp_x_coords[exp] = {}
        for bar_idx, m in enumerate(present_methods):
            bar_center = current_left + (bar_idx + 0.5) * bar_width
            exp_x_coords[exp][m] = bar_center

        current_left += group_width + inter_group_gap

    # Compute outer boundary and matching outer padding
    max_x = current_left - inter_group_gap
    edge_padding = inter_group_gap / 2.0

    # 4. Compute global max for y-axis headroom
    global_max = 0.0
    for _, row in df_sel_method.iterrows():
        diff_val = row.get("diff", 0.0)
        max_diff_val = row.get("max_diff", diff_val)
        current_peak = max(
            diff_val if pd.notna(diff_val) else 0.0,
            max_diff_val if pd.notna(max_diff_val) else 0.0,
        )
        if current_peak > global_max:
            global_max = current_peak

    y_upper_limit = global_max * 1.12 if global_max > 0 else 10.0

    fig_latex = go.Figure()

    # 5. Build bar traces
    for i, method in enumerate(unique_methods):
        df_sub = df_sel_method[df_sel_method["sel_method"] == method].copy()

        x_vals = []
        y_vals = []
        bar_text = []
        whisker_tops = []
        err_plus = []
        err_minus = []
        custom_data_list = []

        for exp in EXPERIMENT_LABELS:
            match = df_sub[df_sub["Experiment"] == exp]
            if not match.empty and pd.notna(match.iloc[0]["diff"]):
                row = match.iloc[0]
                pct = f"{row['diff_text']}"
                diff_val = row["diff"]
                max_diff_val = (
                    row["max_diff"] if pd.notna(row.get("max_diff")) else diff_val
                )
                min_diff_val = (
                    row["min_diff"] if pd.notna(row.get("min_diff")) else diff_val
                )

                x_pos = exp_x_coords[exp].get(method)
                if x_pos is None:
                    continue

                x_vals.append(x_pos)
                y_vals.append(diff_val)
                whisker_tops.append(max(diff_val, max_diff_val))
                err_plus.append(max(0.0, max_diff_val - diff_val))
                err_minus.append(max(0.0, diff_val - min_diff_val))

                if show_tiles:
                    # Resolve avg_ts with fallback to min_ts
                    avg_val = row.get("avg_ts")
                    if (
                        pd.notna(avg_val)
                        and str(avg_val).strip() != ""
                        and str(avg_val).strip().lower() != "n/a"
                    ):
                        ts_val = str(avg_val)
                    else:
                        min_val = row.get("min_ts")
                        ts_val = str(min_val) if pd.notna(min_val) else ""

                    if ts_val:
                        bar_text.append(f"<b>{pct}</b><br>{ts_val}")
                    else:
                        bar_text.append(f"<b>{pct}</b>")
                else:
                    bar_text.append(f"<b>{pct}</b>")

                custom_data_list.append(
                    [
                        row.get("min_ts", ""),
                        row.get("max_ts", ""),
                        row.get("diff_text", ""),
                        min_diff_val,
                        max_diff_val,
                        row.get("avg_ts", ""),
                        exp,
                    ]
                )

        if not x_vals:
            continue

        pattern_shape = hatch_patterns[i % len(hatch_patterns)]
        bar_fill = latex_colors[i % len(latex_colors)]
        method_as_latex = f"{method}"

        # Primary colored bar with error whiskers
        fig_latex.add_trace(
            go.Bar(
                name=method_as_latex,
                x=x_vals,
                y=y_vals,
                width=[bar_width] * len(x_vals),
                cliponaxis=False,
                marker=dict(
                    color=bar_fill,
                    pattern=dict(shape=pattern_shape, solidity=0.3, size=7),
                    line=dict(color="#111111", width=1.1),
                ),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=err_plus,
                    arrayminus=err_minus,
                    thickness=1.2,
                    width=4,
                    color="#111111",
                ),
                customdata=custom_data_list,
                hovertemplate=(
                    "<b>%{customdata[6]}</b><br>"
                    "Method: " + method + "<br>"
                    "Difference: %{customdata[2]}<br>"
                    "Avg TS: %{customdata[5]}<br>"
                    "Min Diff: %{customdata[3]:.2f}%<br>"
                    "Max Diff: %{customdata[4]:.2f}%<br>"
                    "Min TS: %{customdata[0]}<br>"
                    "Max TS: %{customdata[1]}<extra></extra>"
                ),
            )
        )

        # Transparent companion bar placing text above the whiskers (no ghost outlines)
        fig_latex.add_trace(
            go.Bar(
                name=method_as_latex,
                x=x_vals,
                y=whisker_tops,
                width=[bar_width] * len(x_vals),
                text=bar_text,
                textposition="outside",
                textfont=dict(size=13, color="#111111"),
                cliponaxis=False,
                marker=dict(
                    color="rgba(0,0,0,0)",
                    line=dict(color="rgba(0,0,0,0)", width=0),
                ),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # 6. Layout configuration
    fig_latex.update_layout(
        barmode="overlay",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(
            family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
            size=13,
            color="#111111",
        ),
        xaxis=dict(
            title=dict(
                text="Matrix Multiplication MxNxK",
                font=dict(size=14),
            ),
            range=[-edge_padding, max_x + edge_padding],
            tickmode="array",
            tickvals=exp_center_ticks,
            ticktext=EXPERIMENT_LABELS,
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=False,
        ),
        yaxis=dict(
            title=dict(
                text="% Difference from Fastest Observed",
                font=dict(size=14),
            ),
            range=[0, y_upper_limit],
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=True,
            gridcolor="#E2E2E2",
            gridwidth=0.8,
            zeroline=True,
            zerolinecolor="#111111",
            zerolinewidth=1.0,
            automargin=True,
        ),
        annotations=[
            dict(
                text="<b>Tile Selection Methods:</b>",
                xref="paper",
                yref="paper",
                x=0.0,
                y=1.06,
                xanchor="left",
                yanchor="middle",
                showarrow=False,
                font=dict(
                    family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                    size=14,
                    color="#111111",
                ),
            )
        ],
        legend=dict(
            orientation="h",
            x=1.0,
            xanchor="right",
            y=1.06,
            yanchor="middle",
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor="#111111",
            borderwidth=1.0,
        ),
        margin=dict(t=55, b=65, l=65, r=40),
    )

    return fig_latex

def create_latex_diff_graph_FTO_continuous(
    df_sel_method, EXPERIMENT_LABELS, show_tiles=False
):
    """Creates a publication-style reproduction of the diff graph omitting 'fastest observed'

    bars, placed on a continuous numeric x-axis.

    Whitespace from the missing bars in the final two groups is redistributed:
    - Equal inter-group whitespace gaps across all groups.
    - Uniformly widened bars across the entire canvas.
    - Labels and whisker annotations cleanly placed above the upper error tips.
    - FTO avg_ts displayed under the x-axis in italic (#00cc96), with the 'FTO'
      label anchored to the bottom-left outside the axis area.
    """
    # 1. Filter out 'fastest observed' from selection methods
    # all_methods = df_sel_method["sel_method"].unique().tolist()
    # unique_methods = [
    #     m for m in all_methods if ((str(m).strip().lower() != "fastest observed") and (str(m).strip().lower() != "↑mnk, myrtle"))
    # ]
    unique_methods=["↑mnk","↑mnk, m|8","deeploy*","myrtle"]

    latex_colors = [
        "#636efa",
        "#ef553b",
        "#19d3f3",
        # "#ffa15a",
        "#ab63fa",
    ]
    hatch_patterns = ["/", 
                      "+",
                      "\\",
                    #    "-",
                       "."]

    # 2. Extract fastest observed avg_ts lookup per experiment
    df_fto = df_sel_method[
        df_sel_method["sel_method"].astype(str).str.strip().str.lower()
        == "fastest observed"
    ]
    fto_ts_map = {}
    for _, r in df_fto.iterrows():
        val = r.get("avg_ts")
        if pd.isna(val) or str(val).strip() == "" or str(val).strip().lower() == "n/a":
            val = r.get("min_ts", "")
        fto_ts_map[r["Experiment"]] = str(val) if pd.notna(val) else ""

    # 3. Count non-null visible bars per experiment
    num_exps = len(EXPERIMENT_LABELS)
    bars_per_exp = []
    for exp in EXPERIMENT_LABELS:
        sub = df_sel_method[
            (df_sel_method["Experiment"] == exp)
            & (df_sel_method["sel_method"].isin(unique_methods))
            & (df_sel_method["diff"].notna())
        ]
        bars_per_exp.append(len(sub))

    # 4. Continuous geometry calculations:
    # Redistributes the missing bar width into wider bars and uniform inter-group gaps
    total_bars = sum(bars_per_exp)
    total_axis_span = 100.0

    bar_width = (total_axis_span * 0.95) / total_bars
    inter_group_gap = (
        (total_axis_span * 0.05) / (num_exps - 1) if num_exps > 1 else 0.0
    )

    # 5. Compute continuous x-coordinates for every bar and group center ticks
    exp_x_coords = {}
    exp_center_ticks = []
    current_left = 0.0

    for exp, n_bars in zip(EXPERIMENT_LABELS, bars_per_exp):
        group_width = n_bars * bar_width
        center_x = current_left + group_width / 2.0
        exp_center_ticks.append(center_x)

        sub = df_sel_method[df_sel_method["Experiment"] == exp]
        present_methods = [
            m
            for m in unique_methods
            if m in sub["sel_method"].values
            and pd.notna(sub.loc[sub["sel_method"] == m, "diff"].values[0])
        ]

        exp_x_coords[exp] = {}
        for bar_idx, m in enumerate(present_methods):
            bar_center = current_left + (bar_idx + 0.5) * bar_width
            exp_x_coords[exp][m] = bar_center

        current_left += group_width + inter_group_gap

    max_x = current_left - inter_group_gap
    edge_padding = 0#inter_group_gap / 2.0

    # 6. Format multi-line tick labels with colored italic FTO avg_ts
    tick_labels = []
    for exp in EXPERIMENT_LABELS:
        ts_val = fto_ts_map.get(exp, "")
        if ts_val:
            styled_ts = f"<span style='color: #00cc96;'><i>{ts_val}</i></span>"
            tick_labels.append(f"{exp}<br>{styled_ts}")
        else:
            tick_labels.append(f"{exp}<br>")

    # 7. Compute global peak height for y-axis headroom
    global_max = 0.0
    for _, row in df_sel_method.iterrows():
        if str(row.get("sel_method", "")).strip().lower() == "fastest observed":
            continue
        diff_val = row.get("diff", 0.0)
        max_diff_val = row.get("max_diff", diff_val)
        current_peak = max(
            diff_val if pd.notna(diff_val) else 0.0,
            max_diff_val if pd.notna(max_diff_val) else 0.0,
        )
        if current_peak > global_max:
            global_max = current_peak

    y_upper_limit = global_max * 1.10 if global_max > 0 else 10.0

    fig_latex = go.Figure()

    # 8. Build bar traces positioned at continuous numeric coordinates
    for i, method in enumerate(unique_methods):
        df_sub = df_sel_method[df_sel_method["sel_method"] == method].copy()

        x_vals = []
        y_vals = []
        bar_text = []
        whisker_tops = []
        err_plus = []
        err_minus = []
        custom_data_list = []

        for exp in EXPERIMENT_LABELS:
            match = df_sub[df_sub["Experiment"] == exp]
            if not match.empty and pd.notna(match.iloc[0]["diff"]):
                row = match.iloc[0]
                pct = f"<b>{row['diff_text']}</b>"
                diff_val = row["diff"]
                max_diff_val = (
                    row["max_diff"]
                    if pd.notna(row.get("max_diff"))
                    else diff_val
                )
                min_diff_val = (
                    row["min_diff"]
                    if pd.notna(row.get("min_diff"))
                    else diff_val
                )

                x_pos = exp_x_coords[exp].get(method)
                if x_pos is None:
                    continue

                x_vals.append(x_pos)
                y_vals.append(diff_val)
                whisker_tops.append(max(diff_val, max_diff_val))
                err_plus.append(max(0.0, max_diff_val - diff_val))
                err_minus.append(max(0.0, diff_val - min_diff_val))

                if show_tiles:
                    avg_val = row.get("avg_ts")
                    if (
                        pd.notna(avg_val)
                        and str(avg_val).strip() != ""
                        and str(avg_val).strip().lower() != "n/a"
                    ):
                        ts_val = str(avg_val)
                    else:
                        min_val = row.get("min_ts")
                        ts_val = str(min_val) if pd.notna(min_val) else ""

                    if ts_val:
                        bar_text.append(f"{pct}<br><sub>{ts_val}</sub>")
                    else:
                        bar_text.append(f"{pct}")
                else:
                    bar_text.append(f"{pct}")

                custom_data_list.append(
                    [
                        row.get("min_ts", ""),
                        row.get("max_ts", ""),
                        row.get("diff_text", ""),
                        min_diff_val,
                        max_diff_val,
                        row.get("avg_ts", ""),
                        exp,
                    ]
                )

        if not x_vals:
            continue

        pattern_shape = hatch_patterns[i % len(hatch_patterns)]
        bar_fill = latex_colors[i % len(latex_colors)]
        method_as_latex = f"{method}"

        # Trace 1: The visible colored bar with error whiskers
        fig_latex.add_trace(
            go.Bar(
                name=method_as_latex,
                x=x_vals,
                y=y_vals,
                width=[bar_width] * len(x_vals),
                cliponaxis=False,
                marker=dict(
                    color=bar_fill,
                    pattern=dict(shape=pattern_shape, solidity=0.3, size=7),
                    line=dict(color="#111111", width=1.1),
                ),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=err_plus,
                    arrayminus=err_minus,
                    thickness=1.2,
                    width=4,
                    color="#111111",
                ),
                customdata=custom_data_list,
                hovertemplate=(
                    "<b>%{customdata[6]}</b><br>"
                    "Method: " + method + "<br>"
                    "Difference: %{customdata[2]}<br>"
                    "Avg TS: %{customdata[5]}<br>"
                    "Min Diff: %{customdata[3]:.2f}%<br>"
                    "Max Diff: %{customdata[4]:.2f}%<br>"
                    "Min TS: %{customdata[0]}<br>"
                    "Max TS: %{customdata[1]}<extra></extra>"
                ),
            )
        )

        # Trace 2: Invisible companion bar positioning text above whiskers
        fig_latex.add_trace(
            go.Bar(
                name=method_as_latex,
                x=x_vals,
                y=whisker_tops,
                width=[bar_width] * len(x_vals),
                text=bar_text,
                textposition="outside",
                textfont=dict(size=14, color="#111111"),
                cliponaxis=False,
                marker=dict(
                    color="rgba(0,0,0,0)",
                    line=dict(color="rgba(0,0,0,0)", width=0),
                ),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # 9. Configure layout
    fig_latex.update_layout(
        barmode="overlay",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(
            family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
            size=13,
            color="#111111",
        ),
        xaxis=dict(
            title=dict(
                text="Matrix Multiplication MxNxK",
                font=dict(size=14),
                standoff=12,
            ),
            range=[-edge_padding, max_x + edge_padding],
            tickmode="array",
            tickvals=exp_center_ticks,
            ticktext=tick_labels,
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=False,
        ),
        yaxis=dict(
            title=dict(
                text="Percentage (%) Difference from Fastest Tile Observed (FTO)",
                font=dict(size=14),
            ),
            range=[0, y_upper_limit],
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=True,
            gridcolor="#E2E2E2",
            gridwidth=0.8,
            zeroline=True,
            zerolinecolor="#111111",
            zerolinewidth=1.0,
            automargin=False,
        ),
        annotations=[
            dict(
                text="<b>Comparison of Tile Selection Methods for Snitch</b>",
                xref="paper",
                yref="paper",
                x=0.0,
                y=1.06,
                xanchor="left",
                yanchor="middle",
                showarrow=False,
                font=dict(
                    family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                    size=14,
                    color="#111111",
                ),
            ),
            # FTO annotation positioned cleanly outside the lower-left corner
            dict(
                text="<span style='color: #00cc96;'><i><b>FTO</b></i></span>",
                xref="paper",
                yref="paper",
                x=-0.015,
                y=-0.11,
                xanchor="right",
                yanchor="middle",
                showarrow=False,
                font=dict(
                    family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                    size=13,
                ),
            ),
        ],
        legend=dict(
            orientation="h",
            x=1.0,
            xanchor="right",
            y=1.06,
            yanchor="middle",
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor="#111111",
            borderwidth=1.0,
        ),
        margin=dict(t=55, b=90, l=75, r=40),
    )

    return fig_latex

def create_latex_norm_graph(
    df_sel_method, EXPERIMENT_LABELS, show_tiles=False, THRESHOLD=1.0
):
    """Creates a publication-style normalized execution time graph on a continuous
    numeric x-axis, treating 'fastest observed' as a standard bar method ('FTO'
    in the legend), capping y-axis at [0, THRESHOLD], cutting off bars/whiskers
    above THRESHOLD, and displaying actual y-values above the graph (below the
    title/legend) for bars with y > THRESHOLD.
    """

    unique_methods=["↑mnk, m|8","↑mnk","deeploy*","myrtle","fastest observed"]
    method_legend_labels = {
        m: ("FTO" if str(m).strip().lower() == "fastest observed" else str(m))
        for m in unique_methods
    }

    latex_colors = [
        "#636efa",  # dark blue
        "#ef553b",  # red
        "#19d3f3",  # cyan / light blue
        "#ffa15a",  # orange
        "#ab63fa",  # purple
        "#00cc96",  # green
    ]
    hatch_patterns = ["/", "+", "\\", "-", ".", "x"]

    # 2. Count non-null visible bars per experiment
    num_exps = len(EXPERIMENT_LABELS)
    bars_per_exp = []
    for exp in EXPERIMENT_LABELS:
        sub = df_sel_method[
            (df_sel_method["Experiment"] == exp)
            & (df_sel_method["sel_method"].isin(unique_methods))
            & (df_sel_method["diff"].notna())
        ]
        bars_per_exp.append(len(sub))

    # 3. Continuous geometry calculations:
    # Redistributes missing bar width (e.g., missing deeploy bars in final two groups)
    # into wider bars and uniform inter-group gaps
    total_bars = sum(bars_per_exp)
    total_axis_span = 100.0

    bar_width = (total_axis_span * 0.95) / total_bars if total_bars > 0 else 1.0
    inter_group_gap = (
        (total_axis_span * 0.05) / (num_exps - 1) if num_exps > 1 else 0.0
    )

    # 4. Compute continuous x-coordinates for every bar and group center ticks
    exp_x_coords = {}
    exp_center_ticks = []
    current_left = 0.0

    for exp, n_bars in zip(EXPERIMENT_LABELS, bars_per_exp):
        group_width = n_bars * bar_width
        center_x = current_left + group_width / 2.0
        exp_center_ticks.append(center_x)

        sub = df_sel_method[df_sel_method["Experiment"] == exp]
        present_methods = [
            m
            for m in unique_methods
            if m in sub["sel_method"].values
            and pd.notna(sub.loc[sub["sel_method"] == m, "diff"].values[0])
        ]

        exp_x_coords[exp] = {}
        for bar_idx, m in enumerate(present_methods):
            bar_center = current_left + (bar_idx + 0.5) * bar_width
            exp_x_coords[exp][m] = bar_center

        current_left += group_width + inter_group_gap

    max_x = current_left - inter_group_gap if num_exps > 0 else 0.0
    edge_padding = 0.0

    y_upper_limit = float(THRESHOLD)

    fig_latex = go.Figure()
    overflow_annotations = []

    # 5. Build bar traces positioned at continuous numeric coordinates
    for i, method in enumerate(unique_methods):
        df_sub = df_sel_method[df_sel_method["sel_method"] == method].copy()

        x_vals = []
        y_vals = []
        err_plus = []
        err_minus = []
        custom_data_list = []

        for exp in EXPERIMENT_LABELS:
            match = df_sub[df_sub["Experiment"] == exp]
            if not match.empty and pd.notna(match.iloc[0]["diff"]):
                row = match.iloc[0]
                raw_diff_val = float(row["diff"])
                raw_max_diff_val = (
                    float(row["max_diff"])
                    if pd.notna(row.get("max_diff"))
                    else raw_diff_val
                )
                raw_min_diff_val = (
                    float(row["min_diff"])
                    if pd.notna(row.get("min_diff"))
                    else raw_diff_val
                )

                x_pos = exp_x_coords[exp].get(method)
                if x_pos is None:
                    continue

                # Display actual y-value above the graph (and below title/legend) if bar exceeds THRESHOLD
                if raw_diff_val > y_upper_limit:
                    overflow_annotations.append(
                        dict(
                            text=f"<b>{raw_diff_val:.2f}</b>",
                            xref="x",
                            yref="paper",
                            x=x_pos,
                            y=1.015,
                            xanchor="center",
                            yanchor="bottom",
                            showarrow=False,
                            font=dict(
                                family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                                size=11,
                                color="#111111",
                            ),
                        )
                    )

                # Clamp bar top and upper whisker at y = THRESHOLD
                clamped_y = min(raw_diff_val, y_upper_limit)
                clamped_max = min(raw_max_diff_val, y_upper_limit)
                clamped_min = min(raw_min_diff_val, y_upper_limit)

                x_vals.append(x_pos)
                y_vals.append(clamped_y)
                err_plus.append(max(0.0, clamped_max - clamped_y))
                err_minus.append(max(0.0, clamped_y - clamped_min))

                custom_data_list.append(
                    [
                        row.get("min_ts", ""),
                        row.get("max_ts", ""),
                        row.get("diff_text", ""),
                        raw_min_diff_val,
                        raw_max_diff_val,
                        row.get("avg_ts", ""),
                        exp,
                        raw_diff_val,
                    ]
                )

        if not x_vals:
            continue

        pattern_shape = hatch_patterns[i % len(hatch_patterns)]
        bar_fill = latex_colors[i % len(latex_colors)]
        legend_name = method_legend_labels[method]

        fig_latex.add_trace(
            go.Bar(
                name=legend_name,
                x=x_vals,
                y=y_vals,
                width=[bar_width] * len(x_vals),
                cliponaxis=True,
                marker=dict(
                    color=bar_fill,
                    pattern=dict(shape=pattern_shape, solidity=0.3, size=7),
                    line=dict(color="#111111", width=1.1),
                ),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=err_plus,
                    arrayminus=err_minus,
                    thickness=1.2,
                    width=4,
                    color="#111111",
                ),
                customdata=custom_data_list,
                hovertemplate=(
                    "<b>%{customdata[6]}</b><br>"
                    "Method: " + legend_name + "<br>"
                    "Value: %{customdata[7]:.4f}<br>"
                    "Avg TS: %{customdata[5]}<br>"
                    "Min: %{customdata[3]:.4f}<br>"
                    "Max: %{customdata[4]:.4f}<br>"
                    "Min TS: %{customdata[0]}<br>"
                    "Max TS: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    # 6. Configure layout with title & legend above overflow labels
    title_and_legend_y = 1.18

    annotations = [
        dict(
            text="<b>Comparison of Tile Selection Methods for Snitch</b>",
            xref="paper",
            yref="paper",
            x=0.0,
            y=title_and_legend_y,
            xanchor="left",
            yanchor="middle",
            showarrow=False,
            font=dict(
                family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                size=14,
                color="#111111",
            ),
        ),
    ] + overflow_annotations

    fig_latex.update_layout(
        barmode="overlay",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(
            family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
            size=13,
            color="#111111",
        ),
        xaxis=dict(
            title=dict(
                text="Matrix Multiplication MxNxK",
                font=dict(size=14),
                standoff=10,
            ),
            range=[-edge_padding, max_x + edge_padding],
            tickmode="array",
            tickvals=exp_center_ticks,
            ticktext=list(EXPERIMENT_LABELS),
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=False,
        ),
        yaxis=dict(
            title=dict(
                text="Normalized Execution Time",
                font=dict(size=14),
            ),
            range=[0, y_upper_limit],
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=True,
            gridcolor="#E2E2E2",
            gridwidth=0.8,
            zeroline=True,
            zerolinecolor="#111111",
            zerolinewidth=1.0,
            automargin=False,
        ),
        annotations=annotations,
        legend=dict(
            orientation="h",
            x=1.0,
            xanchor="right",
            y=title_and_legend_y,
            yanchor="middle",
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor="#111111",
            borderwidth=1.0,
        ),
        margin=dict(t=90, b=65, l=75, r=40),
    )

    return fig_latex

def create_latex_norm_graph2(
    df_sel_method, EXPERIMENT_LABELS, show_tiles=False, THRESHOLD=1.0
):
    """Creates a publication-style normalized execution time graph on a continuous
    numeric x-axis, treating 'fastest observed' as a standard bar method ('FTO'
    in the legend), capping y-axis at [0, THRESHOLD], cutting off bars/whiskers
    above THRESHOLD, and displaying actual y-values above the graph (below the
    title/legend) for bars with y > THRESHOLD.
    """

    unique_methods = ["↑mnk, m|8", "↑mnk", "deeploy*", "myrtle", "fastest observed"]
    method_legend_labels = {
        m: ("FTO" if str(m).strip().lower() == "fastest observed" else str(m))
        for m in unique_methods
    }

    latex_colors = [
        "#ef553b",  # red
        "#636efa",  # dark blue
        "#ffa15a",  # cyan / light blue
        "#ab63fa",  # purple
        "#00cc96",  # green
        # "#ffa15a",  # orange
    ]
    hatch_patterns = ["/", "+", "\\", ".", "x"]

    # 2. Count non-null visible bars per experiment
    num_exps = len(EXPERIMENT_LABELS)
    bars_per_exp = []
    for exp in EXPERIMENT_LABELS:
        sub = df_sel_method[
            (df_sel_method["Experiment"] == exp)
            & (df_sel_method["sel_method"].isin(unique_methods))
            & (df_sel_method["norm"].notna())
        ]
        bars_per_exp.append(len(sub))

    # 3. Continuous geometry calculations:
    # Redistributes missing bar width (e.g., missing deeploy bars in final two groups)
    # into wider bars and uniform inter-group gaps
    total_bars = sum(bars_per_exp)
    total_axis_span = 100.0

    bar_width = (total_axis_span * 0.95) / total_bars if total_bars > 0 else 1.0
    inter_group_gap = (
        (total_axis_span * 0.05) / (num_exps - 1) if num_exps > 1 else 0.0
    )

    # 4. Compute continuous x-coordinates for every bar and group center ticks
    exp_x_coords = {}
    exp_center_ticks = []
    current_left = 0.0

    for exp, n_bars in zip(EXPERIMENT_LABELS, bars_per_exp):
        group_width = n_bars * bar_width
        center_x = current_left + group_width / 2.0
        exp_center_ticks.append(center_x)

        sub = df_sel_method[df_sel_method["Experiment"] == exp]
        present_methods = [
            m
            for m in unique_methods
            if m in sub["sel_method"].values
            and pd.notna(sub.loc[sub["sel_method"] == m, "norm"].values[0])
        ]

        exp_x_coords[exp] = {}
        for bar_idx, m in enumerate(present_methods):
            bar_center = current_left + (bar_idx + 0.5) * bar_width
            exp_x_coords[exp][m] = bar_center

        current_left += group_width + inter_group_gap

    max_x = current_left - inter_group_gap if num_exps > 0 else 0.0
    edge_padding = 0.0

    y_upper_limit = float(THRESHOLD)

    fig_latex = go.Figure()
    overflow_annotations = []

    # 5. Build bar traces positioned at continuous numeric coordinates
    for i, method in enumerate(unique_methods):
        df_sub = df_sel_method[df_sel_method["sel_method"] == method].copy()

        x_vals = []
        y_vals = []
        err_plus = []
        err_minus = []
        custom_data_list = []

        for exp in EXPERIMENT_LABELS:
            match = df_sub[df_sub["Experiment"] == exp]
            if not match.empty and pd.notna(match.iloc[0]["norm"]):
                row = match.iloc[0]
                raw_norm_val = float(row["norm"])
                raw_max_norm_val = (
                    float(row["max_norm"])
                    if pd.notna(row.get("max_norm"))
                    else raw_norm_val
                )
                raw_min_norm_val = (
                    float(row["min_norm"])
                    if pd.notna(row.get("min_norm"))
                    else raw_norm_val
                )

                x_pos = exp_x_coords[exp].get(method)
                if x_pos is None:
                    continue

                # Display actual y-value above the graph (and below title/legend) if bar exceeds THRESHOLD
                if raw_norm_val > y_upper_limit:
                    overflow_annotations.append(
                        dict(
                            text=f"<b>{raw_norm_val:.2f}</b>",
                            xref="x",
                            yref="paper",
                            x=x_pos,
                            y=1.015,
                            xanchor="center",
                            yanchor="bottom",
                            showarrow=False,
                            font=dict(
                                family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                                size=11,
                                color="#111111",
                            ),
                        )
                    )

                # Clamp bar top and upper whisker at y = THRESHOLD
                clamped_y = min(raw_norm_val, y_upper_limit)
                clamped_max = min(raw_max_norm_val, y_upper_limit)
                clamped_min = min(raw_min_norm_val, y_upper_limit)

                x_vals.append(x_pos)
                y_vals.append(clamped_y)
                err_plus.append(max(0.0, clamped_max - clamped_y))
                err_minus.append(max(0.0, clamped_y - clamped_min))

                custom_data_list.append(
                    [
                        row.get("min_ts", ""),
                        row.get("max_ts", ""),
                        row.get("diff_text", ""),
                        raw_min_norm_val,
                        raw_max_norm_val,
                        row.get("avg_ts", ""),
                        exp,
                        raw_norm_val,
                    ]
                )

        if not x_vals:
            continue

        pattern_shape = hatch_patterns[i % len(hatch_patterns)]
        bar_fill = latex_colors[i % len(latex_colors)]
        legend_name = method_legend_labels[method]

        fig_latex.add_trace(
            go.Bar(
                name=legend_name,
                x=x_vals,
                y=y_vals,
                width=[bar_width] * len(x_vals),
                cliponaxis=True,
                marker=dict(
                    color=bar_fill,
                    pattern=dict(shape=pattern_shape, solidity=0.3, size=7),
                    line=dict(color="#111111", width=1.1),
                ),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=err_plus,
                    arrayminus=err_minus,
                    thickness=1.2,
                    width=4,
                    color="#111111",
                ),
                customdata=custom_data_list,
                hovertemplate=(
                    "<b>%{customdata[6]}</b><br>"
                    "Method: " + legend_name + "<br>"
                    "Value: %{customdata[7]:.4f}<br>"
                    "Avg TS: %{customdata[5]}<br>"
                    "Min: %{customdata[3]:.4f}<br>"
                    "Max: %{customdata[4]:.4f}<br>"
                    "Min TS: %{customdata[0]}<br>"
                    "Max TS: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    # 6. Configure layout with title & legend above overflow labels
    title_and_legend_y = 1.18

    annotations = [
        dict(
            text="<b>Comparison of Tile Selection Methods for Snitch</b>",
            xref="paper",
            yref="paper",
            x=0.0,
            y=title_and_legend_y,
            xanchor="left",
            yanchor="middle",
            showarrow=False,
            font=dict(
                family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                size=14,
                color="#111111",
            ),
        ),
    ] + overflow_annotations

    fig_latex.update_layout(
        barmode="overlay",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(
            family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
            size=13,
            color="#111111",
        ),
        xaxis=dict(
            title=dict(
                text="Matrix Multiplication MxNxK",
                font=dict(size=14),
                standoff=10,
            ),
            range=[-edge_padding, max_x + edge_padding],
            tickmode="array",
            tickvals=exp_center_ticks,
            ticktext=list(EXPERIMENT_LABELS),
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=False,
        ),
        yaxis=dict(
            title=dict(
                text="Normalized Execution Time",
                font=dict(size=14),
            ),
            range=[0, y_upper_limit],
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=True,
            gridcolor="#E2E2E2",
            gridwidth=0.8,
            zeroline=True,
            zerolinecolor="#111111",
            zerolinewidth=1.0,
            automargin=False,
        ),
        annotations=annotations,
        legend=dict(
            orientation="h",
            x=1.0,
            xanchor="right",
            y=title_and_legend_y,
            yanchor="middle",
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor="#111111",
            borderwidth=1.0,
        ),
        margin=dict(t=90, b=65, l=75, r=40),
    )

    return fig_latex

def create_latex_norm_graph_jagged(
    df_sel_method,
    EXPERIMENT_LABELS,
    show_tiles=False,
    THRESHOLD=1.0,
    newBottom=0.0,
):
    """Creates a publication-style normalized execution time graph on a continuous
    numeric x-axis, treating 'fastest observed' as a standard bar method ('FTO'
    in the legend), mapping the y-axis across [0, newBottom] U [newBottom, THRESHOLD]
    with [0, newBottom] occupying 10% of the y-axis height and stacked double
    squiggles ('~' over '~') as a break marker between 0 and newBottom, cutting
    off bars/whiskers above THRESHOLD, and displaying actual y-values above the
    graph (below the title/legend) for bars with y > THRESHOLD.
    """
    y_upper_limit = float(THRESHOLD)
    bottom_val = float(newBottom)
    use_broken_axis = 0.0 < bottom_val < y_upper_limit

    # Allocate 10% of the visual y-axis height to [0, newBottom]
    break_span = 0.10 * y_upper_limit if use_broken_axis else 0.0

    def map_y(val):
        v = float(val)
        if not use_broken_axis:
            return v
        if v <= bottom_val:
            return (v / bottom_val) * break_span
        denom = y_upper_limit - bottom_val
        if denom <= 0:
            return break_span
        return break_span + ((v - bottom_val) / denom) * (y_upper_limit - break_span)

    unique_methods = ["↑mnk, m|8", "↑mnk", "deeploy*", "myrtle", "fastest observed"]
    method_legend_labels = {
        m: ("FTO" if str(m).strip().lower() == "fastest observed" else str(m))
        for m in unique_methods
    }

    latex_colors = [
        "#ef553b",  # red
        "#636efa",  # dark blue
        "#ffa15a",  # orange / light
        "#ab63fa",  # purple
        "#00cc96",  # green
    ]
    hatch_patterns = ["/", "+", "\\", ".", "x"]

    # 2. Count non-null visible bars per experiment
    num_exps = len(EXPERIMENT_LABELS)
    bars_per_exp = []
    for exp in EXPERIMENT_LABELS:
        sub = df_sel_method[
            (df_sel_method["Experiment"] == exp)
            & (df_sel_method["sel_method"].isin(unique_methods))
            & (df_sel_method["norm"].notna())
        ]
        bars_per_exp.append(len(sub))

    # 3. Continuous geometry calculations:
    # Redistributes missing bar width into wider bars and uniform inter-group gaps
    total_bars = sum(bars_per_exp)
    total_axis_span = 100.0

    bar_width = (total_axis_span * 0.95) / total_bars if total_bars > 0 else 1.0
    inter_group_gap = (
        (total_axis_span * 0.05) / (num_exps - 1) if num_exps > 1 else 0.0
    )

    # 4. Compute continuous x-coordinates for every bar and group center ticks
    exp_x_coords = {}
    exp_center_ticks = []
    current_left = 0.0

    for exp, n_bars in zip(EXPERIMENT_LABELS, bars_per_exp):
        group_width = n_bars * bar_width
        center_x = current_left + group_width / 2.0
        exp_center_ticks.append(center_x)

        sub = df_sel_method[df_sel_method["Experiment"] == exp]
        present_methods = [
            m
            for m in unique_methods
            if m in sub["sel_method"].values
            and pd.notna(sub.loc[sub["sel_method"] == m, "norm"].values[0])
        ]

        exp_x_coords[exp] = {}
        for bar_idx, m in enumerate(present_methods):
            bar_center = current_left + (bar_idx + 0.5) * bar_width
            exp_x_coords[exp][m] = bar_center

        current_left += group_width + inter_group_gap

    max_x = current_left - inter_group_gap if num_exps > 0 else 0.0
    left_padding = bar_width * 0.55 if total_bars > 0 else 0.0
    right_padding = 0.0

    fig_latex = go.Figure()
    overflow_annotations = []

    # 5. Build bar traces positioned at continuous numeric coordinates
    for i, method in enumerate(unique_methods):
        df_sub = df_sel_method[df_sel_method["sel_method"] == method].copy()

        x_vals = []
        y_vals = []
        err_plus = []
        err_minus = []
        custom_data_list = []

        for exp in EXPERIMENT_LABELS:
            match = df_sub[df_sub["Experiment"] == exp]
            if not match.empty and pd.notna(match.iloc[0]["norm"]):
                row = match.iloc[0]
                raw_norm_val = float(row["norm"])
                raw_max_norm_val = (
                    float(row["max_norm"])
                    if pd.notna(row.get("max_norm"))
                    else raw_norm_val
                )
                raw_min_norm_val = (
                    float(row["min_norm"])
                    if pd.notna(row.get("min_norm"))
                    else raw_norm_val
                )

                x_pos = exp_x_coords[exp].get(method)
                if x_pos is None:
                    continue

                # Display actual y-value above the graph (and below title/legend) if bar exceeds THRESHOLD
                if raw_norm_val > y_upper_limit:
                    overflow_annotations.append(
                        dict(
                            text=f"<b>{raw_norm_val:.2f}</b>",
                            xref="x",
                            yref="paper",
                            x=x_pos,
                            y=1.015,
                            xanchor="center",
                            yanchor="bottom",
                            showarrow=False,
                            font=dict(
                                family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                                size=11,
                                color="#111111",
                            ),
                        )
                    )

                # Clamp bar top and whisker bounds at y = THRESHOLD, then map to axis space
                clamped_y = map_y(min(raw_norm_val, y_upper_limit))
                clamped_max = map_y(min(raw_max_norm_val, y_upper_limit))
                clamped_min = map_y(min(raw_min_norm_val, y_upper_limit))

                x_vals.append(x_pos)
                y_vals.append(clamped_y)
                err_plus.append(max(0.0, clamped_max - clamped_y))
                err_minus.append(max(0.0, clamped_y - clamped_min))

                custom_data_list.append(
                    [
                        row.get("min_ts", ""),
                        row.get("max_ts", ""),
                        row.get("diff_text", ""),
                        raw_min_norm_val,
                        raw_max_norm_val,
                        row.get("avg_ts", ""),
                        exp,
                        raw_norm_val,
                    ]
                )

        if not x_vals:
            continue

        pattern_shape = hatch_patterns[i % len(hatch_patterns)]
        bar_fill = latex_colors[i % len(latex_colors)]
        legend_name = method_legend_labels[method]

        fig_latex.add_trace(
            go.Bar(
                name=legend_name,
                x=x_vals,
                y=y_vals,
                width=[bar_width] * len(x_vals),
                cliponaxis=True,
                marker=dict(
                    color=bar_fill,
                    pattern=dict(shape=pattern_shape, solidity=0.3, size=7),
                    line=dict(color="#111111", width=1.1),
                ),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=err_plus,
                    arrayminus=err_minus,
                    thickness=1.2,
                    width=4,
                    color="#111111",
                ),
                customdata=custom_data_list,
                hovertemplate=(
                    "<b>%{customdata[6]}</b><br>"
                    "Method: " + legend_name + "<br>"
                    "Value: %{customdata[7]:.4f}<br>"
                    "Avg TS: %{customdata[5]}<br>"
                    "Min: %{customdata[3]:.4f}<br>"
                    "Max: %{customdata[4]:.4f}<br>"
                    "Min TS: %{customdata[0]}<br>"
                    "Max TS: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    # 6. Build y-axis ticks and stacked double-squiggle ('~' over '~') break marker
    if use_broken_axis:
        upper_ticks = np.linspace(bottom_val, y_upper_limit, 5)
        raw_tick_vals = [0.0] + [round(float(v), 4) for v in upper_ticks]
        seen = set()
        dedup_raw_ticks = []
        for tv in raw_tick_vals:
            if tv not in seen:
                seen.add(tv)
                dedup_raw_ticks.append(tv)

        yaxis_config = dict(
            title=dict(
                text="Normalized Execution Time",
                font=dict(size=14),
            ),
            range=[0.0, y_upper_limit],
            tickmode="array",
            tickvals=[map_y(v) for v in dedup_raw_ticks],
            ticktext=[f"{v:g}" for v in dedup_raw_ticks],
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=True,
            gridcolor="#E2E2E2",
            gridwidth=0.8,
            zeroline=True,
            zerolinecolor="#111111",
            zerolinewidth=1.0,
            automargin=False,
        )

        # Double squiggle ('~' stacked above '~') across the y-axis line between 0 and newBottom
        y_mid = break_span * 0.5
        dy = break_span * 0.18
        dx_paper = 0.0055

        # Centers for lower '~' and upper '~'
        y_lower = y_mid - dy * 0.55
        y_upper = y_mid + dy * 0.55
        wave_amp = dy * 0.24

        fig_latex.add_shape(
            type="rect",
            xref="paper",
            yref="y",
            x0=-dx_paper * 1.4,
            x1=dx_paper * 1.4,
            y0=y_mid - dy * 1.35,
            y1=y_mid + dy * 1.35,
            fillcolor="#FFFFFF",
            line=dict(width=0),
            layer="above",
        )

        def _tilde_subpath(yc):
            x_left = -dx_paper
            x_center = 0.0
            x_right = dx_paper
            return (
                f"M {x_left},{yc} "
                f"Q {x_left * 0.5},{yc + wave_amp} {x_center},{yc} "
                f"Q {x_right * 0.5},{yc - wave_amp} {x_right},{yc}"
            )

        double_squiggle_path = f"{_tilde_subpath(y_lower)} {_tilde_subpath(y_upper)}"
        fig_latex.add_shape(
            type="path",
            xref="paper",
            yref="y",
            path=double_squiggle_path,
            line=dict(color="#111111", width=1.4),
            layer="above",
        )
    else:
        yaxis_config = dict(
            title=dict(
                text="Normalized Execution Time",
                font=dict(size=14),
            ),
            range=[0.0, y_upper_limit],
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=True,
            gridcolor="#E2E2E2",
            gridwidth=0.8,
            zeroline=True,
            zerolinecolor="#111111",
            zerolinewidth=1.0,
            automargin=False,
        )

    # 7. Configure layout with title & legend above overflow labels
    title_and_legend_y = 1.18

    annotations = [
        dict(
            text="<b>Comparison of Tile Selection Methods for Snitch</b>",
            xref="paper",
            yref="paper",
            x=0.0,
            y=title_and_legend_y,
            xanchor="left",
            yanchor="middle",
            showarrow=False,
            font=dict(
                family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                size=14,
                color="#111111",
            ),
        ),
    ] + overflow_annotations

    fig_latex.update_layout(
        barmode="overlay",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(
            family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
            size=13,
            color="#111111",
        ),
        xaxis=dict(
            title=dict(
                text="Matrix Multiplication MxNxK",
                font=dict(size=14),
                standoff=10,
            ),
            range=[-left_padding, max_x + right_padding],
            tickmode="array",
            tickvals=exp_center_ticks,
            ticktext=list(EXPERIMENT_LABELS),
            showline=True,
            linecolor="#111111",
            linewidth=1.2,
            mirror=True,
            ticks="outside",
            ticklen=5,
            tickwidth=1.1,
            tickcolor="#111111",
            showgrid=False,
        ),
        yaxis=yaxis_config,
        annotations=annotations,
        legend=dict(
            orientation="h",
            x=1.0,
            xanchor="right",
            y=title_and_legend_y,
            yanchor="middle",
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor="#111111",
            borderwidth=1.0,
        ),
        margin=dict(t=90, b=65, l=75, r=40),
    )

    return fig_latex