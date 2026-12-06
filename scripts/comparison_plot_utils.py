
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
import numpy as np
import re

# def create_latex_diff_graph_FTO_continuous(
#     df_sel_method,
#     EXPERIMENT_LABELS,
#     show_tiles=False,
#     THRESHOLD=100.0,
#     newBottom=0.0,
#     topWhisker=True,
#     tile_table=True,
# ):
#     """Creates a publication-style reproduction of the diff graph omitting 'fastest observed'
#     bars, placed on a continuous numeric x-axis, mapping the y-axis across
#     [0, newBottom] U [newBottom, THRESHOLD] with [0, newBottom] occupying 10% of the
#     y-axis height and stacked double squiggles ('~' over '~') as a break marker
#     between 0 and newBottom, cutting off bars above THRESHOLD, optionally rendering
#     upper whiskers above THRESHOLD when topWhisker is True, and displaying actual
#     y-values above the graph (below the title/legend) for bars with y > THRESHOLD.

#     When tile_table is True, renders a 3-row ('m', 'n', 'k') table aligned with each
#     vertical bar below the graph, with light-gray outer and vertical column borders
#     (no horizontal row dividers), followed by the FTO row and experiment labels below.
#     """
#     y_upper_limit = float(THRESHOLD)
#     bottom_val = float(newBottom)
#     use_broken_axis = 0.0 < bottom_val < y_upper_limit
#     show_top_whisker = bool(topWhisker)
#     show_tile_table = bool(tile_table)

#     # Allocate 10% of the visual y-axis height to [0, newBottom]
#     break_span = 0.10 * y_upper_limit if use_broken_axis else 0.0

#     def map_y(val):
#         v = float(val)
#         if not use_broken_axis:
#             return v
#         if v <= bottom_val:
#             return (v / bottom_val) * break_span
#         denom = y_upper_limit - bottom_val
#         if denom <= 0:
#             return break_span
#         return break_span + ((v - bottom_val) / denom) * (y_upper_limit - break_span)

#     def mapped_to_paper_y(mapped_val):
#         if y_upper_limit <= 0:
#             return 0.0
#         return mapped_val / y_upper_limit

#     def _parse_mnk(ts_val):
#         if pd.isna(ts_val):
#             return None
#         parts = [p.strip() for p in str(ts_val).split("-")]
#         if len(parts) != 3:
#             return None
#         try:
#             return tuple(int(p) for p in parts)
#         except ValueError:
#             return None

#     def _format_bar_mnk(row):
#         avg_raw = row.get("avg_ts", "")
#         min_raw = row.get("min_ts", "")
#         max_raw = row.get("max_ts", "")

#         avg_str = "" if pd.isna(avg_raw) else str(avg_raw).strip()
#         min_str = "" if pd.isna(min_raw) else str(min_raw).strip()
#         max_str = "" if pd.isna(max_raw) else str(max_raw).strip()

#         if not min_str:
#             min_str = avg_str
#         if not max_str:
#             max_str = avg_str

#         avg_mnk = _parse_mnk(avg_str)
#         min_mnk = _parse_mnk(min_str)
#         max_mnk = _parse_mnk(max_str)

#         has_whisker = not (
#             max_str == min_str == avg_str
#             and avg_mnk is not None
#             and min_mnk == avg_mnk
#             and max_mnk == avg_mnk
#         )

#         if not has_whisker and avg_mnk is not None:
#             return str(avg_mnk[0]), str(avg_mnk[1]), str(avg_mnk[2])

#         if min_mnk is not None and max_mnk is not None:
#             return (
#                 f"{min_mnk[0]},{max_mnk[0]}",
#                 f"{min_mnk[1]},{max_mnk[1]}",
#                 f"{min_mnk[2]},{max_mnk[2]}",
#             )

#         base_str = avg_str or min_str or max_str
#         return base_str, base_str, base_str

#     # 1. Selection methods (excluding 'fastest observed')
#     unique_methods = ["↑mnk", "↑mnk, m|8", "deeploy*", "myrtle"]

#     latex_colors = [
#         "#636efa",
#         "#ef553b",
#         "#19d3f3",
#         "#ab63fa",
#     ]
#     hatch_patterns = ["/", "+", "\\", "."]

#     # 2. Extract fastest observed avg_ts lookup per experiment
#     df_fto = df_sel_method[
#         df_sel_method["sel_method"].astype(str).str.strip().str.lower()
#         == "fastest observed"
#     ]
#     fto_ts_map = {}
#     for _, r in df_fto.iterrows():
#         val = r.get("avg_ts")
#         if pd.isna(val) or str(val).strip() == "" or str(val).strip().lower() == "n/a":
#             val = r.get("min_ts", "")
#         fto_ts_map[r["Experiment"]] = str(val) if pd.notna(val) else ""

#     # 3. Count non-null visible bars per experiment
#     num_exps = len(EXPERIMENT_LABELS)
#     bars_per_exp = []
#     for exp in EXPERIMENT_LABELS:
#         sub = df_sel_method[
#             (df_sel_method["Experiment"] == exp)
#             & (df_sel_method["sel_method"].isin(unique_methods))
#             & (df_sel_method["diff"].notna())
#         ]
#         bars_per_exp.append(len(sub))

#     # 4. Continuous geometry calculations:
#     # Redistributes the missing bar width into wider bars and uniform inter-group gaps
#     total_bars = sum(bars_per_exp)
#     total_axis_span = 100.0

#     bar_width = (total_axis_span * 0.95) / total_bars if total_bars > 0 else 1.0
#     inter_group_gap = (
#         (total_axis_span * 0.05) / (num_exps - 1) if num_exps > 1 else 0.0
#     )

#     # 5. Compute continuous x-coordinates for every bar and group center ticks
#     exp_x_coords = {}
#     exp_center_ticks = []
#     all_bar_x_positions = []
#     current_left = 0.0

#     for exp, n_bars in zip(EXPERIMENT_LABELS, bars_per_exp):
#         group_width = n_bars * bar_width
#         center_x = current_left + group_width / 2.0
#         exp_center_ticks.append(center_x)

#         sub = df_sel_method[df_sel_method["Experiment"] == exp]
#         present_methods = [
#             m
#             for m in unique_methods
#             if m in sub["sel_method"].values
#             and pd.notna(sub.loc[sub["sel_method"] == m, "diff"].values[0])
#         ]

#         exp_x_coords[exp] = {}
#         for bar_idx, m in enumerate(present_methods):
#             bar_center = current_left + (bar_idx + 0.5) * bar_width
#             exp_x_coords[exp][m] = bar_center
#             all_bar_x_positions.append(bar_center)

#         current_left += group_width + inter_group_gap

#     max_x = current_left - inter_group_gap if num_exps > 0 else 0.0
#     left_padding = bar_width * 0.55 if (use_broken_axis and total_bars > 0) else 0.0
#     right_padding = 0.0

#     fig_latex = go.Figure()
#     overflow_annotations = []
#     below_plot_annotations = []
#     top_whisker_x = []
#     top_whisker_y_paper = []

#     # Align m, n, k and FTO label with the y-axis tick numbers (just left of the axis line)
#     label_x_paper = -0.012
#     label_anchor = "right"

#     if show_tile_table:
#         y_row_m = -0.045
#         y_row_n = -0.080
#         y_row_k = -0.115
#         y_fto_row = -0.165
#         y_exp_row = -0.215
#         xaxis_standoff = 120
#         bottom_margin = 185

#         table_top = -0.025
#         table_bottom = -0.135
#         border_color = "#D3D3D3"

#         # Left-most label column ("m", "n", "k") aligned with y-axis tick labels
#         for row_label, y_pos in [("m", y_row_m), ("n", y_row_n), ("k", y_row_k)]:
#             below_plot_annotations.append(
#                 dict(
#                     text=f"<b>{row_label}</b>",
#                     xref="paper",
#                     yref="paper",
#                     x=label_x_paper,
#                     y=y_pos,
#                     xanchor=label_anchor,
#                     yanchor="middle",
#                     showarrow=False,
#                     font=dict(
#                         family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
#                         size=12,
#                         color="#111111",
#                     ),
#                 )
#             )

#         # Outer top & bottom light-gray horizontal borders spanning the table
#         for y_edge in [table_top, table_bottom]:
#             fig_latex.add_shape(
#                 type="line",
#                 xref="x",
#                 yref="paper",
#                 x0=-left_padding,
#                 x1=max_x + right_padding,
#                 y0=y_edge,
#                 y1=y_edge,
#                 line=dict(color=border_color, width=1.0),
#                 layer="above",
#             )

#         # Left outer vertical border of the table
#         fig_latex.add_shape(
#             type="line",
#             xref="x",
#             yref="paper",
#             x0=-left_padding,
#             x1=-left_padding,
#             y0=table_top,
#             y1=table_bottom,
#             line=dict(color=border_color, width=1.0),
#             layer="above",
#         )

#         # Right outer vertical border of the table
#         fig_latex.add_shape(
#             type="line",
#             xref="x",
#             yref="paper",
#             x0=max_x + right_padding,
#             x1=max_x + right_padding,
#             y0=table_top,
#             y1=table_bottom,
#             line=dict(color=border_color, width=1.0),
#             layer="above",
#         )

#         # Vertical column dividers between bar columns (and separating the label column)
#         first_bar_left = (
#             min(all_bar_x_positions) - bar_width * 0.5
#             if all_bar_x_positions
#             else -left_padding
#         )
#         fig_latex.add_shape(
#             type="line",
#             xref="x",
#             yref="paper",
#             x0=first_bar_left,
#             x1=first_bar_left,
#             y0=table_top,
#             y1=table_bottom,
#             line=dict(color=border_color, width=1.0),
#             layer="above",
#         )

#         for x_center in sorted(all_bar_x_positions):
#             col_right = x_center + bar_width * 0.5
#             fig_latex.add_shape(
#                 type="line",
#                 xref="x",
#                 yref="paper",
#                 x0=col_right,
#                 x1=col_right,
#                 y0=table_top,
#                 y1=table_bottom,
#                 line=dict(color=border_color, width=1.0),
#                 layer="above",
#             )
#     else:
#         y_fto_row = -0.050
#         y_exp_row = -0.095
#         xaxis_standoff = 65
#         bottom_margin = 130

#     # FTO label aligned with y-axis tick numbers, below the table and above experiment names
#     below_plot_annotations.append(
#         dict(
#             text="<span style='color: #00cc96;'><i><b>FTO</b></i></span>",
#             xref="paper",
#             yref="paper",
#             x=label_x_paper,
#             y=y_fto_row,
#             xanchor=label_anchor,
#             yanchor="middle",
#             showarrow=False,
#             font=dict(
#                 family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
#                 size=13,
#             ),
#         )
#     )

#     # FTO avg_ts values and experiment labels below the table
#     for exp, center_x in zip(EXPERIMENT_LABELS, exp_center_ticks):
#         ts_val = fto_ts_map.get(exp, "")
#         if ts_val:
#             below_plot_annotations.append(
#                 dict(
#                     text=f"<span style='color: #00cc96;'><i>{ts_val}</i></span>",
#                     xref="x",
#                     yref="paper",
#                     x=center_x,
#                     y=y_fto_row,
#                     xanchor="center",
#                     yanchor="middle",
#                     showarrow=False,
#                     font=dict(
#                         family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
#                         size=12,
#                     ),
#                 )
#             )

#         below_plot_annotations.append(
#             dict(
#                 text=f"{exp}",
#                 xref="x",
#                 yref="paper",
#                 x=center_x,
#                 y=y_exp_row,
#                 xanchor="center",
#                 yanchor="middle",
#                 showarrow=False,
#                 font=dict(
#                     family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
#                     size=13,
#                     color="#111111",
#                 ),
#             )
#         )

#     # 7. Build bar traces positioned at continuous numeric coordinates
#     for i, method in enumerate(unique_methods):
#         df_sub = df_sel_method[df_sel_method["sel_method"] == method].copy()
#         pattern_shape = hatch_patterns[i % len(hatch_patterns)]
#         bar_fill = latex_colors[i % len(latex_colors)]
#         method_as_latex = f"{method}"

#         x_vals = []
#         y_vals = []
#         err_plus = []
#         err_minus = []
#         custom_data_list = []

#         for exp in EXPERIMENT_LABELS:
#             match = df_sub[df_sub["Experiment"] == exp]
#             if not match.empty and pd.notna(match.iloc[0]["diff"]):
#                 row = match.iloc[0]
#                 raw_diff_val = float(row["diff"])
#                 raw_max_diff_val = (
#                     float(row["max_diff"])
#                     if pd.notna(row.get("max_diff"))
#                     else raw_diff_val
#                 )
#                 raw_min_diff_val = (
#                     float(row["min_diff"])
#                     if pd.notna(row.get("min_diff"))
#                     else raw_diff_val
#                 )

#                 x_pos = exp_x_coords[exp].get(method)
#                 if x_pos is None:
#                     continue

#                 if show_tile_table:
#                     val_m, val_n, val_k = _format_bar_mnk(row)
#                     for cell_val, y_cell in [
#                         (val_m, y_row_m),
#                         (val_n, y_row_n),
#                         (val_k, y_row_k),
#                     ]:
#                         below_plot_annotations.append(
#                             dict(
#                                 text=f"<span style='color: {bar_fill};'>{cell_val}</span>",
#                                 xref="x",
#                                 yref="paper",
#                                 x=x_pos,
#                                 y=y_cell,
#                                 xanchor="center",
#                                 yanchor="middle",
#                                 showarrow=False,
#                                 font=dict(
#                                     family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
#                                     size=11,
#                                 ),
#                             )
#                         )

#                 # Display actual y-value above the graph (and below title/legend) if bar exceeds THRESHOLD
#                 if raw_diff_val > y_upper_limit:
#                     overflow_annotations.append(
#                         dict(
#                             text=f"<b>{raw_diff_val:.2f}</b>",
#                             xref="x",
#                             yref="paper",
#                             x=x_pos,
#                             y=1.015,
#                             xanchor="center",
#                             yanchor="bottom",
#                             showarrow=False,
#                             font=dict(
#                                 family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
#                                 size=11,
#                                 color="#111111",
#                             ),
#                         )
#                     )

#                 # Clamp bar and standard error_y within y_upper_limit
#                 clamped_y = map_y(min(raw_diff_val, y_upper_limit))
#                 clamped_max = map_y(min(raw_max_diff_val, y_upper_limit))
#                 clamped_min = map_y(min(raw_min_diff_val, y_upper_limit))

#                 # Draw unclipped upper whisker extension in paper y-space when topWhisker=True
#                 if show_top_whisker and raw_max_diff_val > y_upper_limit:
#                     paper_top = mapped_to_paper_y(map_y(raw_max_diff_val))
#                     paper_start = mapped_to_paper_y(map_y(y_upper_limit))
#                     cap_half_w = bar_width * 0.12
#                     top_whisker_x.extend(
#                         [
#                             x_pos,
#                             x_pos,
#                             x_pos - cap_half_w,
#                             x_pos + cap_half_w,
#                             None,
#                         ]
#                     )
#                     top_whisker_y_paper.extend(
#                         [
#                             paper_start,
#                             paper_top,
#                             paper_top,
#                             paper_top,
#                             None,
#                         ]
#                     )

#                 x_vals.append(x_pos)
#                 y_vals.append(clamped_y)
#                 err_plus.append(max(0.0, clamped_max - clamped_y))
#                 err_minus.append(max(0.0, clamped_y - clamped_min))

#                 custom_data_list.append(
#                     [
#                         row.get("min_ts", ""),
#                         row.get("max_ts", ""),
#                         row.get("diff_text", ""),
#                         raw_min_diff_val,
#                         raw_max_diff_val,
#                         row.get("avg_ts", ""),
#                         exp,
#                     ]
#                 )

#         if not x_vals:
#             continue

#         fig_latex.add_trace(
#             go.Bar(
#                 name=method_as_latex,
#                 x=x_vals,
#                 y=y_vals,
#                 width=[bar_width] * len(x_vals),
#                 cliponaxis=True,
#                 marker=dict(
#                     color=bar_fill,
#                     pattern=dict(shape=pattern_shape, solidity=0.3, size=7),
#                     line=dict(color="#111111", width=1.1),
#                 ),
#                 error_y=dict(
#                     type="data",
#                     symmetric=False,
#                     array=err_plus,
#                     arrayminus=err_minus,
#                     thickness=1.2,
#                     width=4,
#                     color="#111111",
#                 ),
#                 customdata=custom_data_list,
#                 hovertemplate=(
#                     "<b>%{customdata[6]}</b><br>"
#                     "Method: " + method + "<br>"
#                     "Difference: %{customdata[2]}<br>"
#                     "Avg TS: %{customdata[5]}<br>"
#                     "Min Diff: %{customdata[3]:.2f}%<br>"
#                     "Max Diff: %{customdata[4]:.2f}%<br>"
#                     "Min TS: %{customdata[0]}<br>"
#                     "Max TS: %{customdata[1]}<extra></extra>"
#                 ),
#             )
#         )

#     # Render unclipped above-axis whiskers as shapes in paper y-space
#     if show_top_whisker and top_whisker_x:
#         for idx in range(0, len(top_whisker_x), 5):
#             x0_stem, _, x_cap_l, x_cap_r, _ = top_whisker_x[idx : idx + 5]
#             y0_p, y1_p, _, _, _ = top_whisker_y_paper[idx : idx + 5]
#             fig_latex.add_shape(
#                 type="line",
#                 xref="x",
#                 yref="paper",
#                 x0=x0_stem,
#                 x1=x0_stem,
#                 y0=y0_p,
#                 y1=y1_p,
#                 line=dict(color="#111111", width=1.2),
#                 layer="above",
#             )
#             fig_latex.add_shape(
#                 type="line",
#                 xref="x",
#                 yref="paper",
#                 x0=x_cap_l,
#                 x1=x_cap_r,
#                 y0=y1_p,
#                 y1=y1_p,
#                 line=dict(color="#111111", width=1.2),
#                 layer="above",
#             )

#     # 8. Build y-axis ticks and stacked double-squiggle ('~' over '~') break marker
#     if use_broken_axis:
#         upper_ticks = np.linspace(bottom_val, y_upper_limit, 5)
#         raw_tick_vals = [0.0] + [round(float(v), 4) for v in upper_ticks]
#         seen = set()
#         dedup_raw_ticks = []
#         for tv in raw_tick_vals:
#             if tv not in seen:
#                 seen.add(tv)
#                 dedup_raw_ticks.append(tv)

#         yaxis_config = dict(
#             title=dict(
#                 text="Percentage (%) Difference from Fastest Tile Observed (FTO)",
#                 font=dict(size=14),
#             ),
#             range=[0.0, y_upper_limit],
#             tickmode="array",
#             tickvals=[map_y(v) for v in dedup_raw_ticks],
#             ticktext=[f"{v:g}" for v in dedup_raw_ticks],
#             showline=True,
#             linecolor="#111111",
#             linewidth=1.2,
#             mirror=True,
#             ticks="outside",
#             ticklen=5,
#             tickwidth=1.1,
#             tickcolor="#111111",
#             showgrid=True,
#             gridcolor="#E2E2E2",
#             gridwidth=0.8,
#             zeroline=True,
#             zerolinecolor="#111111",
#             zerolinewidth=1.0,
#             automargin=False,
#         )

#         # Double squiggle ('~' stacked above '~') across the y-axis line between 0 and newBottom
#         y_mid = break_span * 0.5
#         dy = break_span * 0.18
#         dx_paper = 0.0055

#         y_lower = y_mid - dy * 0.55
#         y_upper = y_mid + dy * 0.55
#         wave_amp = dy * 0.24

#         fig_latex.add_shape(
#             type="rect",
#             xref="paper",
#             yref="y",
#             x0=-dx_paper * 1.4,
#             x1=dx_paper * 1.4,
#             y0=y_mid - dy * 1.35,
#             y1=y_mid + dy * 1.35,
#             fillcolor="#FFFFFF",
#             line=dict(width=0),
#             layer="above",
#         )

#         def _tilde_subpath(yc):
#             x_left = -dx_paper
#             x_center = 0.0
#             x_right = dx_paper
#             return (
#                 f"M {x_left},{yc} "
#                 f"Q {x_left * 0.5},{yc + wave_amp} {x_center},{yc} "
#                 f"Q {x_right * 0.5},{yc - wave_amp} {x_right},{yc}"
#             )

#         double_squiggle_path = f"{_tilde_subpath(y_lower)} {_tilde_subpath(y_upper)}"
#         fig_latex.add_shape(
#             type="path",
#             xref="paper",
#             yref="y",
#             path=double_squiggle_path,
#             line=dict(color="#111111", width=1.4),
#             layer="above",
#         )
#     else:
#         yaxis_config = dict(
#             title=dict(
#                 text="Percentage (%) Difference from Fastest Tile Observed (FTO)",
#                 font=dict(size=14),
#             ),
#             range=[0.0, y_upper_limit],
#             showline=True,
#             linecolor="#111111",
#             linewidth=1.2,
#             mirror=True,
#             ticks="outside",
#             ticklen=5,
#             tickwidth=1.1,
#             tickcolor="#111111",
#             showgrid=True,
#             gridcolor="#E2E2E2",
#             gridwidth=0.8,
#             zeroline=True,
#             zerolinecolor="#111111",
#             zerolinewidth=1.0,
#             automargin=False,
#         )

#     # 9. Configure layout
#     title_and_legend_y = 1.18 if overflow_annotations else 1.06
#     top_margin = 90 if overflow_annotations else 55

#     annotations = (
#         [
#             dict(
#                 text="<b>Comparison of Tile Selection Methods for Snitch</b>",
#                 xref="paper",
#                 yref="paper",
#                 x=0.0,
#                 y=title_and_legend_y,
#                 xanchor="left",
#                 yanchor="middle",
#                 showarrow=False,
#                 font=dict(
#                     family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
#                     size=14,
#                     color="#111111",
#                 ),
#             ),
#         ]
#         + below_plot_annotations
#         + overflow_annotations
#     )

#     fig_latex.update_layout(
#         barmode="overlay",
#         plot_bgcolor="#FFFFFF",
#         paper_bgcolor="#FFFFFF",
#         font=dict(
#             family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
#             size=13,
#             color="#111111",
#         ),
#         xaxis=dict(
#             title=dict(
#                 text="Matrix Multiplication MxNxK",
#                 font=dict(size=14),
#                 standoff=xaxis_standoff,
#             ),
#             range=[-left_padding, max_x + right_padding],
#             showticklabels=False,
#             showline=True,
#             linecolor="#111111",
#             linewidth=1.2,
#             mirror=True,
#             ticks="outside",
#             ticklen=5,
#             tickwidth=1.1,
#             tickcolor="#111111",
#             showgrid=False,
#         ),
#         yaxis=yaxis_config,
#         annotations=annotations,
#         legend=dict(
#             orientation="h",
#             x=1.0,
#             xanchor="right",
#             y=title_and_legend_y,
#             yanchor="middle",
#             bgcolor="rgba(255, 255, 255, 0.95)",
#             bordercolor="#111111",
#             borderwidth=1.0,
#         ),
#         margin=dict(t=top_margin, b=bottom_margin, l=75, r=40),
#     )

#     return fig_latex
def create_latex_diff_graph_FTO_continuous2(
    df_sel_method,
    EXPERIMENT_LABELS,
    show_tiles=False,
    THRESHOLD=100.0,
    newBottom=0.0,
    topWhisker=True,
):
    """Creates a publication-style reproduction of the diff graph omitting 'fastest observed'
    bars, placed on a continuous numeric x-axis, mapping the y-axis across
    [0, newBottom] U [newBottom, THRESHOLD] with [0, newBottom] occupying 10% of the
    y-axis height and stacked double squiggles ('~' over '~') as a break marker
    between 0 and newBottom, cutting off bars above THRESHOLD, optionally rendering
    upper whiskers above THRESHOLD when topWhisker is True, and displaying actual
    y-values above the graph (below the title/legend) for bars with y > THRESHOLD.

    - Equal inter-group whitespace gaps across all groups.
    - Uniformly widened bars across the entire canvas.
    - FTO avg_ts displayed under the x-axis in italic (#00cc96), with the 'FTO'
      label anchored to the bottom-left outside the axis area.
    - When show_tiles is True, displays min_ts above non-clamped bars (or min_ts
      stacked above max_ts above the whisker when a bar has a whisker).
    """
    y_upper_limit = float(THRESHOLD)
    bottom_val = float(newBottom)
    use_broken_axis = 0.0 < bottom_val < y_upper_limit
    show_top_whisker = bool(topWhisker)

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

    # 1. Selection methods (excluding 'fastest observed')
    unique_methods = ["↑mnk", "↑mnk, m|8", "deeploy*", "myrtle"]

    latex_colors = [
        "#636efa",
        "#ef553b",
        "#19d3f3",
        "#ab63fa",
    ]
    hatch_patterns = ["/", "+", "\\", "."]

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
    # Increase inter-group spacing and add small gaps between adjacent bars in each group
    total_bars = sum(bars_per_exp)
    total_axis_span = 100.0

    slot_width = (total_axis_span * 0.84) / total_bars if total_bars > 0 else 1.0
    bar_width = slot_width * 0.80
    inter_group_gap = (
        (total_axis_span * 0.16) / (num_exps - 1) if num_exps > 1 else 0.0
    )

    # 5. Compute continuous x-coordinates for every bar and group center ticks
    exp_x_coords = {}
    exp_center_ticks = []
    current_left = 0.0

    for exp, n_bars in zip(EXPERIMENT_LABELS, bars_per_exp):
        group_width = n_bars * slot_width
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
            bar_center = current_left + (bar_idx + 0.5) * slot_width
            exp_x_coords[exp][m] = bar_center

        current_left += group_width + inter_group_gap

    max_x = current_left - inter_group_gap if num_exps > 0 else 0.0
    left_padding = slot_width * 0.55 if (use_broken_axis and total_bars > 0) else 0.0
    right_padding = 0.0

    # 6. Format multi-line tick labels with colored italic FTO avg_ts
    tick_labels = []
    for exp in EXPERIMENT_LABELS:
        ts_val = fto_ts_map.get(exp, "")
        if ts_val:
            styled_ts = f"<span style='color: #00cc96;'><i>{ts_val}</i></span>"
            tick_labels.append(f"{exp}<br>{styled_ts}")
        else:
            tick_labels.append(f"{exp}<br>")

    fig_latex = go.Figure()
    overflow_annotations = []
    tile_annotations = []
    top_whisker_x = []
    top_whisker_y_paper = []

    # 7. Build bar traces positioned at continuous numeric coordinates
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

                reaches_top = raw_diff_val > y_upper_limit

                # Display actual y-value above the graph (and below title/legend) if bar exceeds THRESHOLD
                if reaches_top:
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

                # Clamp bar and standard error_y within y_upper_limit
                clamped_y = map_y(min(raw_diff_val, y_upper_limit))
                clamped_max = map_y(min(raw_max_diff_val, y_upper_limit))
                clamped_min = map_y(min(raw_min_diff_val, y_upper_limit))

                has_whisker = raw_max_diff_val > raw_diff_val
                paper_top_for_label = None

                # Draw unclipped upper whisker extension in paper y-space when topWhisker=True
                if show_top_whisker and raw_max_diff_val > y_upper_limit:
                    paper_top = mapped_to_paper_y(map_y(raw_max_diff_val))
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

                # Display tile sizes above bar/whisker when show_tiles is True and bar does not reach top
                if show_tiles and not reaches_top:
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
                    ]
                )

        if not x_vals:
            continue

        pattern_shape = hatch_patterns[i % len(hatch_patterns)]
        bar_fill = latex_colors[i % len(latex_colors)]
        method_as_latex = f"{method}"

        fig_latex.add_trace(
            go.Bar(
                name=method_as_latex,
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

    # Render unclipped above-axis whiskers as shapes in paper y-space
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

    # 8. Build y-axis ticks and stacked double-squiggle ('~' over '~') break marker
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
                text="Percentage (%) Difference from Fastest Tile Observed (FTO)",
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
                text="Percentage (%) Difference from Fastest Tile Observed (FTO)",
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

    # 9. Configure layout
    title_and_legend_y = 1.18 if overflow_annotations else 1.06
    top_margin = 90 if overflow_annotations else 55

    annotations = (
        [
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
        ]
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
                standoff=12,
            ),
            range=[-left_padding, max_x + right_padding],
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
        margin=dict(t=top_margin, b=90, l=75, r=40),
    )

    return fig_latex
def create_latex_diff_graph_FTO_continuous(
    df_sel_method,
    EXPERIMENT_LABELS,
    show_tiles=False,
    THRESHOLD=100.0,
    newBottom=0.0,
    topWhisker=True,
    unique_methods = ["↑mnk", "↑mnk, m|8", "deeploy*", "myrtle"],
    latex_colors = [
        "#636efa",
        "#ef553b",
        "#19d3f3",
        "#ab63fa",
    ],
    hatch_patterns = ["/", "+", "\\", "."]
):
    """Creates a publication-style reproduction of the diff graph omitting 'fastest observed'
    bars, placed on a continuous numeric x-axis, mapping the y-axis across
    [0, newBottom] U [newBottom, THRESHOLD] with [0, newBottom] occupying 10% of the
    y-axis height and stacked double squiggles ('~' over '~') as a break marker
    between 0 and newBottom, cutting off bars above THRESHOLD, optionally rendering
    upper whiskers above THRESHOLD when topWhisker is True, and displaying actual
    y-values above the graph (below the title/legend) for bars with y > THRESHOLD.

    - Equal inter-group whitespace gaps across all groups.
    - Uniformly widened bars across the entire canvas.
    - FTO avg_ts displayed under the x-axis in italic (#00cc96), with an 'FTO:'
      x-axis tick label anchored at x = 0 while keeping the leftmost bar flush with the y-axis.
    - When show_tiles is True, displays min_ts above non-clamped bars (or min_ts
      stacked above max_ts above the whisker when a bar has a whisker).
    """
    y_upper_limit = float(THRESHOLD)
    bottom_val = float(newBottom)
    use_broken_axis = 0.0 < bottom_val < y_upper_limit
    show_top_whisker = bool(topWhisker)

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

    bar_width = (total_axis_span * 0.95) / total_bars if total_bars > 0 else 1.0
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

    max_x = current_left - inter_group_gap if num_exps > 0 else 0.0
    left_padding = 0.0
    right_padding = 0.0

    # 6. Format multi-line tick labels with colored italic FTO avg_ts and x=0 FTO label
    tick_vals = [0.0] + exp_center_ticks
    tick_labels = ["<br><br><span style='color: #00cc96;'><i>FTO</i></span>"]
    for exp in EXPERIMENT_LABELS:
        ts_val = fto_ts_map.get(exp, "")
        if ts_val:
            styled_ts = f"<span style='color: #00cc96;'><i>{ts_val}</i></span>"
            tick_labels.append(f"{exp}<br>{styled_ts}")
        else:
            tick_labels.append(f"{exp}<br>")

    fig_latex = go.Figure()
    overflow_annotations = []
    tile_annotations = []
    top_whisker_x = []
    top_whisker_y_paper = []

    # 7. Build bar traces positioned at continuous numeric coordinates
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

                reaches_top = raw_diff_val > y_upper_limit

                # Display actual y-value above the graph (and below title/legend) if bar exceeds THRESHOLD
                if reaches_top:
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

                # Clamp bar and standard error_y within y_upper_limit
                clamped_y = map_y(min(raw_diff_val, y_upper_limit))
                clamped_max = map_y(min(raw_max_diff_val, y_upper_limit))
                clamped_min = map_y(min(raw_min_diff_val, y_upper_limit))

                has_whisker = raw_max_diff_val > raw_diff_val
                paper_top_for_label = None

                # Draw unclipped upper whisker extension in paper y-space when topWhisker=True
                if show_top_whisker and raw_max_diff_val > y_upper_limit:
                    paper_top = mapped_to_paper_y(map_y(raw_max_diff_val))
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

                # Display tile sizes above bar/whisker when show_tiles is True and bar does not reach top
                if show_tiles and not reaches_top:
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
                    ]
                )

        if not x_vals:
            continue

        pattern_shape = hatch_patterns[i % len(hatch_patterns)]
        bar_fill = latex_colors[i % len(latex_colors)]
        method_as_latex = f"{method}"

        fig_latex.add_trace(
            go.Bar(
                name=method_as_latex,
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

    # Render unclipped above-axis whiskers as shapes in paper y-space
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

    # 8. Build y-axis ticks and stacked double-squiggle ('~' over '~') break marker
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
                text="Percentage (%) Difference from Fastest Tile Observed (FTO)",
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
                text="Percentage (%) Difference from Fastest Tile Observed (FTO)",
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

    # 9. Configure layout
    title_and_legend_y = 1.18 if overflow_annotations else 1.06
    top_margin = 90 if overflow_annotations else 55

    annotations = (
        [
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
        ]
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
                standoff=12,
            ),
            range=[-left_padding, max_x + right_padding],
            tickmode="array",
            tickvals=tick_vals,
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
        margin=dict(t=top_margin, b=90, l=75, r=40),
    )

    return fig_latex
def create_latex_norm_graph_jagged(
    df_sel_method,
    EXPERIMENT_LABELS,
    show_tiles=False,
    THRESHOLD=1.0,
    newBottom=0.0,
    topWhisker=True,
):
    """Creates a publication-style normalized execution time graph on a continuous
    numeric x-axis, treating 'fastest observed' as a standard bar method ('FTO'
    in the legend), mapping the y-axis across [0, newBottom] U [newBottom, THRESHOLD]
    with [0, newBottom] occupying 10% of the y-axis height and stacked double
    squiggles ('~' over '~') as a break marker between 0 and newBottom, cutting
    off bars above THRESHOLD, optionally rendering upper whiskers above THRESHOLD
    when topWhisker is True, displaying actual y-values above the graph (below
    the title/legend) for bars with y > THRESHOLD, and optionally displaying
    min_ts (or min_ts over max_ts when a whisker is present) above bars/whiskers
    that do not hit the top of the graph when show_tiles is True.
    """
    y_upper_limit = float(THRESHOLD)
    bottom_val = float(newBottom)
    use_broken_axis = 0.0 < bottom_val < y_upper_limit
    show_top_whisker = bool(topWhisker)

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

    unique_methods = ["↑mnk", "↑mnk, m|8", "deeploy*", "myrtle", "fastest observed"]
    method_legend_labels = {
        m: ("FTO" if str(m).strip().lower() == "fastest observed" else str(m))
        for m in unique_methods
    }

    latex_colors = [
        "#636efa",  # dark blue
        "#ef553b",  # red
        "#19d3f3",  # cyan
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
    tile_annotations = []
    top_whisker_x = []
    top_whisker_y_paper = []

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

                hits_top = raw_norm_val >= y_upper_limit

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

                # Clamp bar and standard error_y within y_upper_limit
                clamped_y = map_y(min(raw_norm_val, y_upper_limit))
                clamped_max = map_y(min(raw_max_norm_val, y_upper_limit))
                clamped_min = map_y(min(raw_min_norm_val, y_upper_limit))

                has_whisker = raw_max_norm_val > raw_norm_val
                paper_top_for_label = None

                # Draw unclipped upper whisker extension in paper y-space when topWhisker=True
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

                # Display tile sizes above bar/whisker when show_tiles is True and bar does not hit top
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

    if show_top_whisker and top_whisker_x:
        # Use shapes with xref="x", yref="paper" so y > 1.0 is never clipped.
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

    annotations = (
        [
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
        ]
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

def create_latex_norm_graph_jagged_skinny(
    df_sel_method,
    EXPERIMENT_LABELS,
    show_tiles=False,
    THRESHOLD=1.0,
    newBottom=0.0,
    topWhisker=True,
    latex_colors = [
        "#636efa",
        "#ef553b",
        "#19d3f3",
        "#ab63fa",
        "#00cc96",
    ],
    hatch_patterns = ["/", "+", "\\", ".", "x"],
    unique_methods = ["↑mnk", "↑mnk, m|8", "deeploy*", "myrtle", "fastest observed"]

):
    y_upper_limit = float(THRESHOLD)
    bottom_val = float(newBottom)
    use_broken_axis = 0.0 < bottom_val < y_upper_limit
    show_top_whisker = bool(topWhisker)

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



    num_exps = len(EXPERIMENT_LABELS)
    bars_per_exp = []
    for exp in EXPERIMENT_LABELS:
        sub = df_sel_method[
            (df_sel_method["Experiment"] == exp)
            & (df_sel_method["sel_method"].isin(unique_methods))
            & (df_sel_method["norm"].notna())
        ]
        bars_per_exp.append(len(sub))

    total_bars = sum(bars_per_exp)
    total_axis_span = 100.0

    slot_width = (total_axis_span * 0.95) / total_bars if total_bars > 0 else 1.0
    bar_width = slot_width * 0.5
    #inter_group_gap = 0.0
    inter_group_gap = (
        (total_axis_span * 0.05) / (num_exps - 1) if num_exps > 1 else 0.0
    )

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

    max_x = current_left if num_exps > 0 else 0.0
    left_padding = bar_width * 0.55 if total_bars > 0 else 0.0
    right_padding = 0.0

    fig_latex = go.Figure()
    overflow_annotations = []
    tile_annotations = []
    top_whisker_x = []
    top_whisker_y_paper = []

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

                hits_top = raw_norm_val >= y_upper_limit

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

                clamped_y = map_y(min(raw_norm_val, y_upper_limit))
                clamped_max = map_y(min(raw_max_norm_val, y_upper_limit))
                clamped_min = map_y(min(raw_min_norm_val, y_upper_limit))

                has_whisker = raw_max_norm_val > raw_norm_val
                paper_top_for_label = None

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

    # Stack vertically: Title (top) -> Legend (middle) -> Graph (bottom)
    has_overflow = bool(overflow_annotations)
    title_y = 1.22 if has_overflow else 1.12
    legend_y = 1.08 if has_overflow else 1.02
    top_margin = 140 if has_overflow else 120

    annotations = (
        [
            dict(
                text="<b>Comparison of Tile Selection Methods for Snitch</b>",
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
            x=0.5,
            xanchor="center",
            y=legend_y,
            yanchor="bottom",
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor="#111111",
            borderwidth=1.0,
        ),
        margin=dict(t=top_margin, b=65, l=75, r=40),
    )

    return fig_latex


def create_latex_diff_graph_FTO_continuous_skinny(
    df_sel_method,
    EXPERIMENT_LABELS,
    show_tiles=False,
    THRESHOLD=100.0,
    newBottom=0.0,
    topWhisker=True,
    unique_methods=["↑mnk", "↑mnk, m|8", "deeploy*", "myrtle"],
    latex_colors=[
        "#636efa",
        "#ef553b",
        "#19d3f3",
        "#ab63fa",
    ],
    hatch_patterns=["/", "+", "\\", "."],
):
    """Creates a publication-style reproduction of the diff graph omitting 'fastest observed'
    bars, placed on a continuous numeric x-axis with half-width ('skinny') bars and
    equal inter-group whitespace gaps across all groups, mapping the y-axis across
    [0, newBottom] U [newBottom, THRESHOLD] with [0, newBottom] occupying 10% of the
    y-axis height and stacked double squiggles ('~' over '~') as a break marker
    between 0 and newBottom, cutting off bars above THRESHOLD, optionally rendering
    upper whiskers above THRESHOLD when topWhisker is True, and displaying actual
    y-values above the graph (below the title/legend) for bars with y > THRESHOLD.

    - Equal inter-group whitespace gaps across all groups.
    - Half-width ('skinny') bars centered in each slot.
    - FTO avg_ts displayed under the x-axis in italic (#00cc96), with an 'FTO'
      x-axis tick label anchored at x = 0 while keeping the leftmost bar flush with the y-axis.
    - When show_tiles is True, displays min_ts above non-clamped bars (or min_ts
      stacked above max_ts above the whisker when a bar has a whisker).
    """
    y_upper_limit = float(THRESHOLD)
    bottom_val = float(newBottom)
    use_broken_axis = 0.0 < bottom_val < y_upper_limit
    show_top_whisker = bool(topWhisker)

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
    # Half-width bars with equal inter-group whitespace gaps across all groups
    total_bars = sum(bars_per_exp)
    total_axis_span = 100.0

    slot_width = (total_axis_span * 0.95) / total_bars if total_bars > 0 else 1.0
    bar_width = slot_width * 0.5
    inter_group_gap = (
        (total_axis_span * 0.05) / (num_exps - 1) if num_exps > 1 else 0.0
    )

    # 5. Compute continuous x-coordinates for every bar and group center ticks
    exp_x_coords = {}
    exp_center_ticks = []
    current_left = 0.0

    for exp, n_bars in zip(EXPERIMENT_LABELS, bars_per_exp):
        group_width = n_bars * slot_width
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
            bar_center = current_left + (bar_idx + 0.5) * slot_width
            exp_x_coords[exp][m] = bar_center

        current_left += group_width + inter_group_gap

    max_x = current_left - inter_group_gap if num_exps > 0 else 0.0
    left_padding = 0.0
    right_padding = 0.0

    # 6. Format multi-line tick labels with colored italic FTO avg_ts and x=0 FTO label
    tick_vals = [0.0] + exp_center_ticks
    tick_labels = ["<br><br><span style='color: #00cc96;'><i>FTO</i></span>"]
    for exp in EXPERIMENT_LABELS:
        ts_val = fto_ts_map.get(exp, "")
        if ts_val:
            styled_ts = f"<span style='color: #00cc96;'><i>{ts_val}</i></span>"
            tick_labels.append(f"{exp}<br>{styled_ts}")
        else:
            tick_labels.append(f"{exp}<br>")

    fig_latex = go.Figure()
    overflow_annotations = []
    tile_annotations = []
    top_whisker_x = []
    top_whisker_y_paper = []

    # 7. Build bar traces positioned at continuous numeric coordinates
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

                reaches_top = raw_diff_val > y_upper_limit

                # Display actual y-value above the graph (and below title/legend) if bar exceeds THRESHOLD
                if reaches_top:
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

                # Clamp bar and standard error_y within y_upper_limit
                clamped_y = map_y(min(raw_diff_val, y_upper_limit))
                clamped_max = map_y(min(raw_max_diff_val, y_upper_limit))
                clamped_min = map_y(min(raw_min_diff_val, y_upper_limit))

                has_whisker = raw_max_diff_val > raw_diff_val
                paper_top_for_label = None

                # Draw unclipped upper whisker extension in paper y-space when topWhisker=True
                if show_top_whisker and raw_max_diff_val > y_upper_limit:
                    paper_top = mapped_to_paper_y(map_y(raw_max_diff_val))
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

                # Display tile sizes above bar/whisker when show_tiles is True and bar does not reach top
                if show_tiles and not reaches_top:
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
                    ]
                )

        if not x_vals:
            continue

        pattern_shape = hatch_patterns[i % len(hatch_patterns)]
        bar_fill = latex_colors[i % len(latex_colors)]
        method_as_latex = f"{method}"

        fig_latex.add_trace(
            go.Bar(
                name=method_as_latex,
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

    # Render unclipped above-axis whiskers as shapes in paper y-space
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

    # 8. Build y-axis ticks and stacked double-squiggle ('~' over '~') break marker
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
                text="Percentage (%) Difference from Fastest Tile Observed (FTO)",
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
                text="Percentage (%) Difference from Fastest Tile Observed (FTO)",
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

    # 9. Configure layout
    title_and_legend_y = 1.18 if overflow_annotations else 1.06
    top_margin = 90 if overflow_annotations else 55

    annotations = (
        [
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
        ]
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
                standoff=12,
            ),
            range=[-left_padding, max_x + right_padding],
            tickmode="array",
            tickvals=tick_vals,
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
        margin=dict(t=top_margin, b=90, l=75, r=40),
    )

    return fig_latex

def ablation_plot_skinny(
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
):
    y_upper_limit = float(THRESHOLD)
    bottom_val = float(newBottom)
    use_broken_axis = 0.0 < bottom_val < y_upper_limit
    show_top_whisker = bool(topWhisker)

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
    # Hardcode custom legend labels here (keys must match df_sel_method["sel_method"])
    custom_legend_names = {
        "↑mnk": "<i>no pruning</i>",
        "↑mnk, m|8": "m|8",
        "↑mnk, myrtle": "myrtle",
        "deeploy*": "Custom Name 3",
        "myrtle": "myrtle",
        "fastest observed": "FTO",
        "↑mnkPerCore, myrtle":"↑mnk/core",
        "↑FMADDsMULsPerCore, myrtle":"↑ArithOps/core",
    }
    method_legend_labels.update(custom_legend_names)

    num_exps = len(EXPERIMENT_LABELS)
    bars_per_exp = []
    for exp in EXPERIMENT_LABELS:
        sub = df_sel_method[
            (df_sel_method["Experiment"] == exp)
            & (df_sel_method["sel_method"].isin(unique_methods))
            & (df_sel_method["norm"].notna())
        ]
        bars_per_exp.append(len(sub))

    total_bars = sum(bars_per_exp)
    total_axis_span = 100.0

    slot_width = (total_axis_span * 0.95) / total_bars if total_bars > 0 else 1.0
    bar_width = slot_width * 0.5
    inter_group_gap = (
        (total_axis_span * 0.05) / (num_exps - 1) if num_exps > 1 else 0.0
    )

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

    max_x = current_left if num_exps > 0 else 0.0
    left_padding = bar_width * 0.55 if total_bars > 0 else 0.0
    right_padding = 0.0

    fig_latex = go.Figure()
    overflow_annotations = []
    tile_annotations = []
    top_whisker_x = []
    top_whisker_y_paper = []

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

                hits_top = raw_norm_val >= y_upper_limit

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

                clamped_y = map_y(min(raw_norm_val, y_upper_limit))
                clamped_max = map_y(min(raw_max_norm_val, y_upper_limit))
                clamped_min = map_y(min(raw_min_norm_val, y_upper_limit))

                has_whisker = raw_max_norm_val > raw_norm_val
                paper_top_for_label = None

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
        target_legend = "legend" if i < 3 else "legend2"

        fig_latex.add_trace(
            go.Bar(
                name=legend_name,
                legend=target_legend,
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

    # Stack vertically: Title (top) -> Two-column Legend with headers (middle) -> Graph (bottom)
    has_overflow = bool(overflow_annotations)
    title_y = 1.38 if has_overflow else 1.35
    legend_y = 1.09 if has_overflow else 1.03
    top_margin = 205 if has_overflow else 180

    legend_title_font = dict(
        family="CMU Sans Serif, Computer Modern Sans, DejaVu Sans, Helvetica, Arial, sans-serif",
        size=12,
        color="#111111",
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
            title=dict(text="<span><b>   (Prune, ↑mnk)</b></span>", font=legend_title_font),
            orientation="v",
            x=0.48,
            xanchor="right",
            y=legend_y,
            yanchor="bottom",
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor="#111111",
            borderwidth=1.0,
        ),
        legend2=dict(
            title=dict(text="<b>   (myrtle, Select)</b>", font=legend_title_font),
            orientation="v",
            x=0.51,
            xanchor="left",
            y=legend_y,
            yanchor="bottom",
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor="#111111",
            borderwidth=1.0,
        ),
        margin=dict(t=top_margin, b=65, l=75, r=40),
    )

    return fig_latex
