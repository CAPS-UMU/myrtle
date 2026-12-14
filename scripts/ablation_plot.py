import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
import numpy as np
import re


def ablation_plot_skinny_subgroups(
    df_sel_method,
    EXPERIMENT_LABELS,
    show_tiles=False,
    THRESHOLD=1.0,
    newBottom=0.0,
    topWhisker=True,
    latex_colors=[
        "#636efa",
        "#ef553b",
        "#19d3f3",
        "#ab63fa",
        "#00cc96",
        "#ffa15a",
    ],
    hatch_patterns=["/", "+", "\\", ".", "x", "-"],
    unique_methods=[
        "↑mnk",
        "↑mnk, m|8",
        "deeploy*",
        "myrtle",
        "fastest observed",
        "extra_method",
    ],
    norm=True,
    subgroup_section_gap_ratio=0.12,
):
    if norm:
        norm_str = "norm"
        max_norm_str = "max_norm"
        min_norm_str = "min_norm"
        y_axis_text = "Normalized Execution Time"
    else:
        norm_str = "diff"
        max_norm_str = "max_diff"
        min_norm_str = "min_diff"
        y_axis_text = "% Difference from Fastest Tile Observed (FTO)"

    y_upper_limit = float(THRESHOLD)
    bottom_val = float(newBottom)
    use_broken_axis = 0.0 < bottom_val < y_upper_limit
    show_top_whisker = bool(topWhisker)

    break_span = 0.10 * y_upper_limit if use_broken_axis else 0.0

    def _extract_mxnxk(exp_label):
        s = str(exp_label).strip()
        match = re.search(r"\b\d+\s*x\s*\d+\s*x\s*\d+\b", s, flags=re.IGNORECASE)
        if match:
            return re.sub(r"\s+", "", match.group(0))
        return s.splitlines()[-1].strip() if "\n" in s else s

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

    def mapped_to_paper_y(mapped_val):
        if y_upper_limit <= 0:
            return 0.0
        return mapped_val / y_upper_limit

    def _clean_ts(row, col_name):
        val = row.get(col_name, "")
        if pd.isna(val):
            return ""
        s = str(val).strip()
        return "" if s.lower() in ("", "n/a", "nan", "none") else s

    method_legend_labels = {
        m: ("FTO" if str(m).strip().lower() == "fastest observed" else str(m))
        for m in unique_methods
    }
    # Use \substack inside MathJax so the two-line entry centers evenly
    custom_legend_names = {
        "↑mnk": r"$no \; pruning$",
        "↑mnk, m|8": r"$m | 8$",
        "↑mnk, myrtle": r"$\substack{\text{myrtle} \\ \text{pruning}}$",
        "deeploy*": "Custom Name 3",
        "myrtle": r"$\substack{\text{myrtle} \\ \text{selection}}$",
        "fastest observed": "FTO",
        "↑mnkPerCore, myrtle": r"$\uparrow\frac{\text{mnk}}{\text{core}}$",
        "↑FMADDsMULsPerCore, myrtle": r"$\uparrow\frac{\text{ArithOps}}{\text{core}}$",
    }
    method_legend_labels.update(custom_legend_names)

    # First 3 methods -> "prune" subgroup; last 3 methods -> "select" subgroup
    prune_methods = list(unique_methods[:3])
    select_methods = list(unique_methods[3:])
    subgroup_specs = [
        ("prune", prune_methods),
        ("select", select_methods),
    ]

    # Build ordered list of 12 subgroup keys: ("prune", exp_0..5), then ("select", exp_0..5)
    ordered_subgroups = []
    for sub_name, sub_methods in subgroup_specs:
        for exp in EXPERIMENT_LABELS:
            df_exp = df_sel_method[df_sel_method["Experiment"] == exp]
            present_methods = [
                m
                for m in sub_methods
                if m in df_exp["sel_method"].values
                and pd.notna(df_exp.loc[df_exp["sel_method"] == m, norm_str].values[0])
            ]
            ordered_subgroups.append(
                {
                    "key": (sub_name, exp),
                    "subgroup": sub_name,
                    "exp": exp,
                    "present_methods": present_methods,
                    "n_bars": len(present_methods),
                }
            )

    num_subgroups = len(ordered_subgroups)
    total_bars = sum(sg["n_bars"] for sg in ordered_subgroups)
    total_axis_span = 100.0

    # Allocate ~88% to bars, ~7% to intra-half subgroup gaps, and ~5% between prune and select halves
    bar_pool = total_axis_span * 0.88
    gap_pool = total_axis_span * 0.07
    section_gap_pool = total_axis_span * 0.05

    bar_width = (bar_pool / total_bars) if total_bars > 0 else 1.0
    intra_gap = (gap_pool / (num_subgroups - 2)) if num_subgroups > 2 and norm else 0.0
    section_gap = section_gap_pool if len(EXPERIMENT_LABELS) > 0 else 0.0

    subgroup_x_coords = {}
    subgroup_center_ticks = []
    subgroup_tick_labels = []
    prune_centers = []
    select_centers = []

    current_left = 0.0
    for idx, sg in enumerate(ordered_subgroups):
        if idx == len(EXPERIMENT_LABELS) and len(EXPERIMENT_LABELS) > 0:
            current_left += section_gap

        group_width = sg["n_bars"] * bar_width
        center_x = current_left + group_width / 2.0

        subgroup_center_ticks.append(center_x)
        subgroup_tick_labels.append(_extract_mxnxk(sg["exp"]))

        if sg["subgroup"] == "prune":
            prune_centers.append(center_x)
        else:
            select_centers.append(center_x)

        subgroup_x_coords[sg["key"]] = {}
        for bar_idx, m in enumerate(sg["present_methods"]):
            bar_center = current_left + (bar_idx + 0.5) * bar_width
            subgroup_x_coords[sg["key"]][m] = bar_center

        current_left += group_width
        if idx < num_subgroups - 1 and idx != len(EXPERIMENT_LABELS) - 1:
            current_left += intra_gap

    max_x = current_left if num_subgroups > 0 else 0.0
    left_padding = bar_width * 0.55 if total_bars > 0 else 0.0
    right_padding = bar_width * 0.55 if total_bars > 0 else 0.0

    fig_latex = go.Figure()
    overflow_annotations = []
    tile_annotations = []
    top_whisker_x = []
    top_whisker_y_paper = []
    bottom_whisker_x = []
    bottom_whisker_y_paper = []

    blue_color = latex_colors[0] if len(latex_colors) > 0 else "#636efa"
    red_color = latex_colors[1] if len(latex_colors) > 1 else "#ef553b"
    has_red_overflow = False

    for i, method in enumerate(unique_methods):
        method_subgroup = "prune" if i < 3 else "select"
        df_sub = df_sel_method[df_sel_method["sel_method"] == method].copy()

        pattern_shape = hatch_patterns[i % len(hatch_patterns)]
        bar_fill = latex_colors[i % len(latex_colors)]
        legend_name = method_legend_labels[method]

        x_vals = []
        y_vals = []
        err_plus = []
        err_minus = []
        custom_data_list = []

        for exp in EXPERIMENT_LABELS:
            sg_key = (method_subgroup, exp)
            x_pos = subgroup_x_coords.get(sg_key, {}).get(method)
            if x_pos is None:
                continue

            match = df_sub[df_sub["Experiment"] == exp]
            if not match.empty and pd.notna(match.iloc[0][norm_str]):
                row = match.iloc[0]
                raw_norm_val = float(row[norm_str])
                raw_max_norm_val = (
                    float(row[max_norm_str])
                    if pd.notna(row.get(max_norm_str))
                    else raw_norm_val
                )
                raw_min_norm_val = (
                    float(row[min_norm_str])
                    if pd.notna(row.get(min_norm_str))
                    else raw_norm_val
                )

                hits_top = raw_norm_val >= y_upper_limit

                # Two-tier colored overflow labels:
                # Tier 1 (closest to top border): blue bars
                # Tier 2 (above Tier 1): red bars
                if raw_norm_val > y_upper_limit:
                    is_red_bar = (bar_fill.lower() == red_color.lower()) or (i == 1)
                    if is_red_bar:
                        has_red_overflow = True
                        label_y = 1.055
                        label_color = red_color
                    else:
                        label_y = 1.012
                        label_color = blue_color

                    overflow_annotations.append(
                        dict(
                            text=f"<b>{raw_norm_val:.2f}</b>",
                            xref="x",
                            yref="paper",
                            x=x_pos,
                            y=label_y,
                            xanchor="center",
                            yanchor="bottom",
                            showarrow=False,
                            font=dict(
                                family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                                size=11,
                                color=label_color,
                            ),
                        )
                    )

                clamped_y = map_y(min(raw_norm_val, y_upper_limit))
                clamped_max = map_y(min(raw_max_norm_val, y_upper_limit))
                clamped_min = map_y(min(raw_min_norm_val, y_upper_limit))

                # Print bar and whisker y-values for FMADDsMULsPerCore
                if "fmaddsmulspercore" in str(method).lower():
                    plotted_top_whisker_y = (
                        map_y(raw_max_norm_val)
                        if (show_top_whisker and raw_max_norm_val > y_upper_limit)
                        else clamped_max
                    )
                    plotted_bottom_whisker_y = clamped_min
                    print(
                        f"[{method} | {_extract_mxnxk(exp)}] "
                        f"Bar y = {raw_norm_val:.6f} (plotted: {clamped_y:.6f}), "
                        f"Top whisker y = {raw_max_norm_val:.6f} (plotted: {plotted_top_whisker_y:.6f}), "
                        f"Bottom whisker y = {raw_min_norm_val:.6f} (plotted: {plotted_bottom_whisker_y:.6f})"
                    )

                has_whisker = raw_max_norm_val > raw_norm_val
                paper_top_for_label = None

                # Explicitly draw bottom whisker when the bar hits/exceeds THRESHOLD
                if hits_top and clamped_min < clamped_y:
                    paper_top_bar = mapped_to_paper_y(clamped_y)
                    paper_bottom_cap = mapped_to_paper_y(clamped_min)
                    cap_half_w = bar_width * 0.14
                    bottom_whisker_x.extend(
                        [
                            x_pos,
                            x_pos,
                            x_pos - cap_half_w,
                            x_pos + cap_half_w,
                            None,
                        ]
                    )
                    bottom_whisker_y_paper.extend(
                        [
                            paper_top_bar,
                            paper_bottom_cap,
                            paper_bottom_cap,
                            paper_bottom_cap,
                            None,
                        ]
                    )

                if show_top_whisker and raw_max_norm_val > y_upper_limit:
                    paper_top = mapped_to_paper_y(map_y(raw_max_norm_val))
                    paper_start = mapped_to_paper_y(map_y(y_upper_limit))
                    paper_top_for_label = paper_top
                    cap_half_w = bar_width * 0.12
                    top_whisker_x.extend(
                        [
                            x_pos,
                            x_pos,
                            x_pos - cap_half_w,
                            x_pos + cap_half_w,
                            None,
                        ]
                    )
                    top_whisker_y_paper.extend(
                        [
                            paper_start,
                            paper_top,
                            paper_top,
                            paper_top,
                            None,
                        ]
                    )

                if show_tiles and not hits_top:
                    min_ts_str = _clean_ts(row, "min_ts")
                    max_ts_str = _clean_ts(row, "max_ts")

                    if has_whisker:
                        label_lines = [
                            line for line in (min_ts_str, max_ts_str) if line
                        ]
                        label_text = "<br>".join(label_lines)
                        if paper_top_for_label is not None:
                            label_y_paper = paper_top_for_label + 0.006
                        else:
                            label_y_paper = mapped_to_paper_y(clamped_max) + 0.006
                    else:
                        label_text = min_ts_str
                        label_y_paper = mapped_to_paper_y(clamped_y) + 0.006

                    if label_text:
                        tile_annotations.append(
                            dict(
                                text=label_text,
                                xref="x",
                                yref="paper",
                                x=x_pos,
                                y=label_y_paper,
                                xanchor="center",
                                yanchor="bottom",
                                showarrow=False,
                                font=dict(
                                    family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                                    size=9.5,
                                    color="#111111",
                                ),
                            )
                        )

                x_vals.append(x_pos)
                y_vals.append(clamped_y)
                err_plus.append(max(0.0, clamped_max - clamped_y))
                err_minus.append(0.0 if hits_top else max(0.0, clamped_y - clamped_min))

                custom_data_list.append(
                    [
                        row.get("min_ts", ""),
                        row.get("max_ts", ""),
                        row.get("diff_text", ""),
                        raw_min_norm_val,
                        raw_max_norm_val,
                        row.get("avg_ts", ""),
                        f"{_extract_mxnxk(exp)} ({method_subgroup})",
                        raw_norm_val,
                    ]
                )

        if not x_vals:
            continue

        fig_latex.add_trace(
            go.Bar(
                name=legend_name,
                legend="legend",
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
                    "Method: " + str(method) + "<br>"
                    "Value: %{customdata[7]:.4f}<br>"
                    "Avg TS: %{customdata[5]}<br>"
                    "Min: %{customdata[3]:.4f}<br>"
                    "Max: %{customdata[4]:.4f}<br>"
                    "Min TS: %{customdata[0]}<br>"
                    "Max TS: %{customdata[1]}<extra></extra>"
                ),
            )
        )

    # Render bottom whiskers for threshold-clipped bars
    if bottom_whisker_x:
        for idx in range(0, len(bottom_whisker_x), 5):
            x0_stem, _, x_cap_l, x_cap_r, _ = bottom_whisker_x[idx : idx + 5]
            y0_p, y1_p, _, _, _ = bottom_whisker_y_paper[idx : idx + 5]
            fig_latex.add_shape(
                type="line",
                xref="x",
                yref="paper",
                x0=x0_stem,
                x1=x0_stem,
                y0=y0_p,
                y1=y1_p,
                line=dict(color="#111111", width=1.2),
                layer="above",
            )
            fig_latex.add_shape(
                type="line",
                xref="x",
                yref="paper",
                x0=x_cap_l,
                x1=x_cap_r,
                y0=y1_p,
                y1=y1_p,
                line=dict(color="#111111", width=1.2),
                layer="above",
            )

    if show_top_whisker and top_whisker_x:
        for idx in range(0, len(top_whisker_x), 5):
            x0_stem, _, x_cap_l, x_cap_r, _ = top_whisker_x[idx : idx + 5]
            y0_p, y1_p, _, _, _ = top_whisker_y_paper[idx : idx + 5]
            fig_latex.add_shape(
                type="line",
                xref="x",
                yref="paper",
                x0=x0_stem,
                x1=x0_stem,
                y0=y0_p,
                y1=y1_p,
                line=dict(color="#111111", width=1.2),
                layer="above",
            )
            fig_latex.add_shape(
                type="line",
                xref="x",
                yref="paper",
                x0=x_cap_l,
                x1=x_cap_r,
                y0=y1_p,
                y1=y1_p,
                line=dict(color="#111111", width=1.2),
                layer="above",
            )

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
                text=y_axis_text,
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

        y_mid = break_span * 0.5
        dy = break_span * 0.18
        dx_paper = 0.0055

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
                text=y_axis_text,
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

    # Vertical divider between the 6 "prune" subgroups and 6 "select" subgroups
    if len(EXPERIMENT_LABELS) > 0 and num_subgroups >= 2:
        last_prune_idx = len(EXPERIMENT_LABELS) - 1
        first_select_idx = len(EXPERIMENT_LABELS)
        last_prune_right = (
            subgroup_center_ticks[last_prune_idx]
            + (ordered_subgroups[last_prune_idx]["n_bars"] * bar_width) / 2.0
        )
        first_select_left = (
            subgroup_center_ticks[first_select_idx]
            - (ordered_subgroups[first_select_idx]["n_bars"] * bar_width) / 2.0
        )
        divider_x = (last_prune_right + first_select_left) / 2.0
        fig_latex.add_shape(
            type="line",
            xref="x",
            yref="paper",
            x0=divider_x,
            x1=divider_x,
            y0=0.0,
            y1=1.0,
            line=dict(color="#888888", width=1.2, dash="dash"),
            layer="above",
        )

    # Full-width legend box (x=0 to x=1) sized to accommodate larger font + two-line labels
    legend_box_height = 0.125
    has_overflow = bool(overflow_annotations)
    if norm:
        if has_red_overflow:
            title_y = 1.51
            legend_y = 1.14
            top_margin = 245
            subgraph_height = 1.28
        elif has_overflow:
            title_y = 1.45
            legend_y = 1.09
            top_margin = 225
            subgraph_height = 1.23
        else:
            title_y = 1.31
            legend_y = 1.03
            top_margin = 155
            subgraph_height = 1.17
        legend_bottom_y = legend_y
        legend_top_y = legend_y + legend_box_height
    else:
        if has_red_overflow:
            title_y = 1.36
            legend_y = 1.14
            top_margin = 155
            subgraph_height = 1.29
        elif has_overflow:
            title_y = 1.34
            legend_y = 1.09
            top_margin = 170
            subgraph_height = 1.24
        else:
            title_y = 1.01
            legend_y = 0.90
            top_margin = 105
            subgraph_height = 1.19
        legend_bottom_y = legend_y
        legend_top_y = legend_y + legend_box_height

    legend_mid_y = legend_bottom_y + (legend_box_height * 0.5)

    # Outer border snapped to exact graph width (x=0 to x=1 in paper coords)
    fig_latex.add_shape(
        type="rect",
        xref="paper",
        yref="paper",
        x0=0.0,
        x1=1.0,
        y0=legend_bottom_y,
        y1=legend_top_y,
        fillcolor="rgba(255, 255, 255, 0)",
        line=dict(color="#111111", width=1.0),
    )

    # Center vertical divider inside the full-width legend box
    fig_latex.add_shape(
        type="line",
        xref="paper",
        yref="paper",
        x0=0.5,
        x1=0.5,
        y0=legend_bottom_y,
        y1=legend_top_y,
        line=dict(color="#111111", width=1.0),
    )

    subgroup_banner_annotations = []
    if prune_centers:
        subgroup_banner_annotations.append(
            dict(
                text="<b>(Prune, ↑mnk)</b>",
                xref="x",
                yref="paper",
                x=float(np.mean(prune_centers)),
                y=subgraph_height,
                xanchor="center",
                yanchor="bottom",
                showarrow=False,
                font=dict(
                    family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                    size=11.5,
                    color="#111111",
                ),
            )
        )
    if select_centers:
        subgroup_banner_annotations.append(
            dict(
                text="<b>(myrtle, Select)</b>",
                xref="x",
                yref="paper",
                x=float(np.mean(select_centers)),
                y=subgraph_height,
                xanchor="center",
                yanchor="bottom",
                showarrow=False,
                font=dict(
                    family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                    size=11.5,
                    color="#111111",
                ),
            )
        )

    annotations = (
        [
            dict(
                text="<b>Comparison of (Prune, Selection) Combinations</b>",
                xref="paper",
                yref="paper",
                x=0.5,
                y=title_y,
                xanchor="center",
                yanchor="bottom",
                showarrow=False,
                font=dict(
                    family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
                    size=14,
                    color="#111111",
                ),
            ),
        ]
        + subgroup_banner_annotations
        + overflow_annotations
        + tile_annotations
    )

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
            tickvals=subgroup_center_ticks,
            ticktext=subgroup_tick_labels,
            tickangle=-35,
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
            x=0.5,
            xanchor="center",
            y=legend_mid_y,
            yanchor="middle",
            itemwidth=30,
            indentation=-4,
            entrywidth=0,
            entrywidthmode="pixels",
            font=dict(size=13),
            bgcolor="rgba(255, 255, 255, 0)",
            borderwidth=0,
        ),
        margin=dict(t=top_margin, b=80, l=75, r=40),
    )

    return fig_latex