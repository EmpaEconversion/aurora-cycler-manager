# Copyright © 2025-2026, Empa.
"""Batches tab layout and callbacks for the visualiser app."""

import textwrap

import dash_mantine_components as dmc
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objs as go
from dash import Dash, Input, Output, State, dcc, html
from dash import callback_context as ctx
from dash.exceptions import PreventUpdate
from plotly.colors import hex_to_rgb, label_rgb, sample_colorscale

from aurora_cycler_manager.config import get_config
from aurora_cycler_manager.visualiser.data_cache import get_frame, get_summary, prefetch
from aurora_cycler_manager.visualiser.funcs import SPLITTER_PROPS, correlation_matrix

CONFIG = get_config()

graph_template = "seaborn"
graph_margin = {"l": 75, "r": 20, "t": 50, "b": 75}

# Define available color scales
cont_color_dict = {}
cont_color_dict.update(px.colors.sequential.__dict__)
cont_color_dict.update(px.colors.diverging.__dict__)
cont_color_dict.update(px.colors.cyclical.__dict__)
cont_color_dict = {k: v for k, v in cont_color_dict.items() if isinstance(v, list) and not k.startswith("__")}
cont_color_options = [{"label": k, "value": k} for k in cont_color_dict]

discrete_color_dict = {}
discrete_color_dict.update(px.colors.qualitative.__dict__)
discrete_color_dict = {k: v for k, v in discrete_color_dict.items() if isinstance(v, list) and not k.startswith("__")}
discrete_color_options = [{"label": k, "value": k} for k in discrete_color_dict]

# Define line styles
line_styles = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]


def to_rgba(color_str: str, alpha: float = 0.2) -> str:
    """Convert color in rgb, rgba, hex, or named to rgba with transparency."""
    if color_str.startswith("rgba"):
        return color_str
    if color_str.startswith("rgb"):
        rgb_vals = color_str[color_str.find("(") + 1 : color_str.find(")")].split(",")
        return f"rgba({int(rgb_vals[0])}, {int(rgb_vals[1])}, {int(rgb_vals[2])}, {alpha})"
    if color_str.startswith("#"):
        r, g, b = hex_to_rgb(color_str)
        return f"rgba({r}, {g}, {b}, {alpha})"
    r, g, b = hex_to_rgb(label_rgb(color_str))
    return f"rgba({r}, {g}, {b}, {alpha})"


batches_menu = html.Div(
    style={"overflow": "auto", "height": "100%"},
    children=dmc.Stack(
        p="xs",
        children=[
            dmc.InputWrapper(
                dcc.Dropdown(
                    id="batch-batch-dropdown",
                    options=[],
                    value=[],
                    multi=True,
                    labels={"select_all": None, "deselect_all": None},
                    className="dmc",
                    maxHeight=250,
                    debounce=True,
                ),
                label="Select batches",
                className="dmc",
            ),
            dmc.InputWrapper(
                dcc.Dropdown(
                    id="batch-samples-dropdown",
                    options=[],
                    value=[],
                    multi=True,
                    labels={"select_all": None, "deselect_all": None},
                    className="dmc",
                    maxHeight=500,
                    debounce=True,
                ),
                label="Select individual samples",
                className="dmc",
            ),
            dmc.Fieldset(
                legend="Cycle graph",
                variant="default",
                children=[
                    dmc.Select(
                        label="X-axis",
                        id="batch-cycle-x",
                        data=["Cycle"],
                        value="Cycle",
                        disabled=True,  # X-axis is always cycle
                        checkIconPosition="right",
                        comboboxProps={"offset": 0},
                    ),
                    dmc.Select(
                        label="Y-axis",
                        id="batch-cycle-y",
                        data=["Specific discharge capacity (mAh/g)"],
                        value="Specific discharge capacity (mAh/g)",
                        searchable=True,
                        checkIconPosition="right",
                        comboboxProps={"offset": 0},
                    ),
                    dmc.Select(
                        label="Color by",
                        id="batch-cycle-color",
                        data=["Run ID"],
                        value="Run ID",
                        searchable=True,
                        clearable=True,
                        checkIconPosition="right",
                        comboboxProps={"offset": 0},
                    ),
                    dmc.Select(
                        label="Colormap",
                        id="batch-cycle-colormap",
                        data=cont_color_options,
                        value="Turbo",
                        searchable=True,
                        checkIconPosition="right",
                        comboboxProps={"offset": 0},
                    ),
                    dmc.Select(
                        label="Discrete colors",
                        id="batch-cycle-discrete-colormap",
                        data=discrete_color_options,
                        value="Plotly",
                        searchable=True,
                        checkIconPosition="right",
                        comboboxProps={"offset": 0},
                    ),
                    dmc.Select(
                        label="Style by",
                        id="batch-cycle-style",
                        data=[],
                        value=None,
                        clearable=True,
                        searchable=True,
                        checkIconPosition="right",
                        comboboxProps={"offset": 0},
                    ),
                    dmc.Select(
                        id="plot-style",
                        label="Plot style",
                        data=[
                            {"label": "Lines+markers", "value": "lines+markers"},
                            {"label": "Lines", "value": "lines"},
                            {"label": "Markers", "value": "markers"},
                        ],
                        value="lines+markers",
                        checkIconPosition="right",
                        comboboxProps={"offset": 0},
                    ),
                    dmc.Select(
                        id="plot-error-bars",
                        label="Error bars",
                        data=[
                            {"label": "Plot all", "value": "none"},
                            {"label": "Mean", "value": "hide"},
                            {"label": "Mean, fill stdev", "value": "fill"},
                            {"label": "Mean, bar stdev", "value": "bar"},
                            {"label": "Mean, fill+bar stdev", "value": "fill+bar"},
                            {"label": "Max", "value": "max-hide"},
                            {"label": "Max, fill mean", "value": "max-mean-fill"},
                            {"label": "Max, fill min", "value": "max-min-fill"},
                        ],
                        value="none",
                        checkIconPosition="right",
                        comboboxProps={"offset": 0},
                    ),
                ],
            ),
            dmc.Fieldset(
                legend="Correlation graph",
                children=[
                    dmc.Select(
                        label="X-axis",
                        id="batch-correlation-x",
                        data=[],
                        value=None,
                        searchable=True,
                        clearable=True,
                        checkIconPosition="right",
                        comboboxProps={"offset": 0},
                    ),
                    dmc.Select(
                        label="Y-axis",
                        id="batch-correlation-y",
                        data=[],
                        value=None,
                        searchable=True,
                        clearable=True,
                        checkIconPosition="right",
                        comboboxProps={"offset": 0},
                    ),
                    dmc.Checkbox(
                        id="batch-correlation-legend",
                        label="Show legend",
                        value=True,
                        checked=True,
                        style={"margin-top": "5px", "margin-bottom": "5px"},
                    ),
                ],
            ),
        ],
    ),
)

batch_cycle_graph = dcc.Graph(
    id="batch-cycle-graph",
    figure={
        "data": [],
        "layout": go.Layout(
            template=graph_template,
            margin=graph_margin,
            title="",
            xaxis={"title": "Cycle"},
            yaxis={"title": ""},
        ),
    },
    config={
        "scrollZoom": True,
        "displaylogo": False,
        "toImageButtonOptions": {"format": "svg", "width": None, "height": None},
    },
    style={"height": "100%"},
)

batch_correlation_map = dcc.Graph(
    id="batch-correlation-map",
    figure=px.imshow([[0]], color_continuous_scale="balance", aspect="auto", zmin=-1, zmax=1).update_layout(
        template=graph_template,
        margin=graph_margin,
        title="Correlation matrix",
        coloraxis_colorbar={"title": "Correlation", "tickvals": [-1, 0, 1], "ticktext": ["-1", "0", "1"]},
        xaxis={"tickfont": {"size": 8}, "title": "", "showticklabels": False},
        yaxis={"tickfont": {"size": 8}, "title": "", "showticklabels": False},
    ),
    config={
        "scrollZoom": False,
        "displaylogo": False,
        "modeBarButtonsToRemove": ["zoom2d", "pan2d", "zoomIn2d", "zoomOut2d", "autoScale2d", "resetScale2d"],
        "toImageButtonOptions": {"format": "png", "width": 1000, "height": 800},
    },
    style={"height": "100%"},
)

batch_correlation_graph = dcc.Graph(
    id="batch-correlation-graph",
    figure={
        "data": [],
        "layout": go.Layout(
            template=graph_template,
            margin=graph_margin,
            title="",
            xaxis={"title": ""},
            yaxis={"title": ""},
        ),
    },
    config={
        "scrollZoom": True,
        "displaylogo": False,
        "toImageButtonOptions": {"format": "svg"},
    },
    style={"height": "100%"},
)

batches_layout = html.Div(
    style={"height": "100%"},
    children=[
        dcc.Store(id="batches-data-store", data={}),
        dcc.Store(id="trace-style-store", data={}),
        dmc.Splitter(
            id="batches-panel-group",
            orientation="horizontal",
            h="100%",
            **SPLITTER_PROPS,
            children=[
                dmc.SplitterPane(
                    id="batches-menu",
                    children=batches_menu,
                    defaultSize=20,
                    min=10,
                    collapsible=True,
                ),
                dmc.SplitterPane(
                    id="batches-graphs",
                    style={"overflow": "hidden"},
                    defaultSize=80,
                    min=50,
                    children=dmc.Splitter(
                        id="batches-graph-group",
                        orientation="vertical",
                        h="100%",
                        **SPLITTER_PROPS,
                        children=[
                            dmc.SplitterPane(
                                batch_cycle_graph,
                                id="batches-top-graph",
                                style={"overflow": "hidden"},
                                defaultSize=50,
                            ),
                            dmc.SplitterPane(
                                id="batches-bottom-graphs",
                                style={"overflow": "hidden"},
                                defaultSize=50,
                                children=dmc.Splitter(
                                    id="batches-bottom-graph-group",
                                    orientation="horizontal",
                                    h="100%",
                                    **SPLITTER_PROPS,
                                    children=[
                                        dmc.SplitterPane(
                                            batch_correlation_map,
                                            id="batches-bottom-left-graph",
                                            style={"overflow": "hidden"},
                                            defaultSize=50,
                                        ),
                                        dmc.SplitterPane(
                                            batch_correlation_graph,
                                            id="batches-bottom-right-graph",
                                            style={"overflow": "hidden"},
                                            defaultSize=50,
                                        ),
                                    ],
                                ),
                            ),
                        ],
                    ),
                ),
            ],
        ),
    ],
)


# ----------------------------- USEFUL FUNCTIONS ----------------------------- #


def add_legend_colorbar(fig_dict: dict, sdata: dict, plot_style: str) -> go.Figure:
    """Add legend and/or colorbar to figure based on color/style data dict."""
    # Convert figure dict to graph object
    fig = go.Figure(fig_dict)

    # If there is a numerical color scale, add a colorbar
    if sdata["color_mode"] == "numerical":
        colorbar_trace = go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={
                "color": [sdata["cmin"], sdata["cmax"]],
                "colorscale": sdata["colormap"],
                "showscale": True,
                "colorbar": {"thickness": 20, "title": {"text": sdata["color_by"], "side": "right"}},
            },
            showlegend=False,
        )
        fig.add_trace(colorbar_trace)

    # If there is a categorical color scale, add a legend by adding fake traces
    elif sdata["color_mode"] != "none":
        title = "<br>".join(textwrap.wrap(sdata["color_by"], width=24))
        for uval, uind in zip(sdata["unique_color_labels"], sdata["unique_color_indices"], strict=True):
            if isinstance(uval, float):
                label = f"{uval:.6g}"
            elif isinstance(uval, int):
                label = f"{uval:d}"
            elif isinstance(uval, str):
                # wrap to prevent long strings from breaking the layout
                label = "<br>".join(textwrap.wrap(uval, width=24))
            else:
                label = str(uval)
            line = {"width": 3.0} if plot_style == "lines" else {"width": 1.5}
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode=plot_style,
                    line={"width": 1.5},
                    marker={"size": 8, "color": sdata["colors"][uind]},
                    legendgroup="color",
                    legendgrouptitle={"text": title},
                    name=label,
                    showlegend=True,
                ),
            )

    # If there markers are styled, add a legend by adding fake traces
    if sdata["symbols"]:
        title = "<br>".join(textwrap.wrap(sdata["style_by"], width=24))
        for ustyle, uind in zip(sdata["unique_style_labels"], sdata["unique_style_indices"], strict=True):
            if isinstance(ustyle, float):
                label = f"{ustyle:.6g}"
            elif isinstance(ustyle, int):
                label = f"{ustyle:d}"
            elif isinstance(ustyle, str):
                # wrap to prevent long strings from breaking the layout
                label = "<br>".join(textwrap.wrap(ustyle, width=24))
            else:
                label = str(ustyle)
            line = {"width": 3.0} if plot_style == "lines" else {"width": 1.5}
            if sdata["symbols"]:
                line["dash"] = sdata["lines"][uind]
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode=plot_style,
                    marker={"size": 8, "color": "rgb(0, 0, 0)", "symbol": sdata["symbols"][uind]},
                    line=line,
                    legendgroup="style",
                    legendgrouptitle={"text": title},
                    name=label,
                    showlegend=True,
                ),
            )

    # Adjust the layout to prevent overlap
    fig.update_layout(
        showlegend=True,
        legend={
            "x": 1,
            "y": 1,
            "xanchor": "right",
            "yanchor": "top",
            "bgcolor": "rgba(255, 255, 255, 0.5)",
            "font": {
                "family": "Open Sans, sans-serif",
                "size": 14,
                "color": "black",
            },
        },
        coloraxis_colorbar={
            "x": 1,
            "y": 1,
            "xanchor": "left",
            "yanchor": "top",
        },
    )

    return fig


# ---------------------------- BATCHES CALLBACKS ----------------------------- #


def register_batches_callbacks(app: Dash) -> None:
    """Register all callbacks for the batches tab."""

    # Batch list has updated, update dropdowns
    @app.callback(
        Output("batch-batch-dropdown", "options"),
        Output("batch-edit-batch", "data"),
        Input("batches-store", "data"),
        prevent_initial_call=True,
    )
    def update_batches_dropdown(batches: dict[str, dict]) -> tuple[list[dict], list[dict]]:
        data = [{"label": b, "value": b} for b in batches]
        return data, data

    # When selected samples change, load data
    @app.callback(
        Output("batches-data-store", "data"),
        Output("batch-cycle-y", "data"),
        Output("batch-cycle-y", "value"),
        Output("batch-cycle-color", "data"),
        Output("batch-cycle-style", "data"),
        Input("batch-samples-dropdown", "value"),
        Input("batch-batch-dropdown", "value"),
        State("batches-store", "data"),
        State("batch-cycle-y", "value"),
        running=[(Output("loading-message-store", "data"), "Loading data...", "")],
        prevent_initial_call=True,
    )
    def load_selected_samples(
        samples: list,
        batches: list,
        batch_defs: dict[str, dict],
        y_val: str,
    ) -> tuple:
        """Load the selected samples into the data store."""
        if not ctx.triggered:
            raise PreventUpdate

        # Add the samples from batches to samples
        samples = samples or []
        overall_summaries = {}
        sample_to_batch = {
            sample: batch for batch in batches for sample in batch_defs.get(batch, {}).get("samples", [])
        }
        working_set = set(samples) | sample_to_batch.keys()

        # y-axis options are df columns
        y_vars_set = set()

        # color options are keys in overall
        if batches:
            color_vars_set = {"Batch"}
        color_vars_set = set()

        # Read every sample's files concurrently, they are all small and latency bound
        prefetch(working_set, ("cycles", "overall"), working_set)

        # Go through samples and add to data
        for s in working_set:
            df = get_frame(s, "cycles", working_set)
            overall_dict = get_summary(s, "overall", working_set)
            if df is not None:
                y_vars_set.update(df.columns)
            if overall_dict is not None:
                color_vars_set.update(overall_dict.keys())
                overall_summaries[s] = {
                    **overall_dict,
                    "Batch": sample_to_batch.get(s),
                }

        y_vars = list(y_vars_set)
        color_vars = list(color_vars_set)

        # Set a default y choice if none is picked
        if y_vars and (not y_val or y_val not in y_vars):
            if "Specific discharge capacity (mAh/g)" in y_vars:
                y_val = "Specific discharge capacity (mAh/g)"
            elif "Discharge capacity (mAh)" in y_vars:
                y_val = "Discharge capacity (mAh)"
            else:
                y_val = y_vars[0]

        # return the new data
        return overall_summaries, y_vars, y_val, color_vars, color_vars

    # Create a list of styles and colors corresponding to the traces
    @app.callback(
        Output("trace-style-store", "data"),
        Input("batches-data-store", "data"),
        Input("batch-cycle-color", "value"),
        Input("batch-cycle-colormap", "value"),
        Input("batch-cycle-discrete-colormap", "value"),
        Input("batch-cycle-style", "value"),
        running=[(Output("loading-message-store", "data"), "Analysing data...", "")],
        prevent_initial_call=True,
    )
    def update_color_style_store(
        data: dict,
        color: str,
        colormap: list[str],
        discrete_colormap: list[str],
        style: str,
    ) -> dict:
        """Update the color and style data store based on the selected color and style."""
        # get the color for each trace

        color_values = [sample.get(color, None) for sample in data.values()]
        color_values_norm: list[float | None]
        cmin, cmax = 0, 1

        # Try to figure out the coloring mode
        color_mode = "none"
        if all(v is None for v in color_values):
            color_mode = "none"
        elif len(set(color_values)) == 1:
            color_mode = "single_value"
        elif not all(isinstance(v, (int, float)) or v is None for v in color_values):
            color_mode = "categorical"
        elif len(set(color_values)) < 5:
            color_mode = "numerical_categorical"
        else:
            color_mode = "numerical"

        if color_mode == "none":
            color_values_norm = [None] * len(color_values)
            unique_color_labels = ["None"]
            unique_color_indices = [0]
            colormap_list = discrete_color_dict.get(discrete_colormap, discrete_color_dict.get("Plotly"))
            colors = [colormap_list[0] for v in color_values]
        elif color_mode == "categorical":
            unique_valid_values = sorted({v for v in color_values if v is not None})
            assigned_values = {}
            for i, v in enumerate(unique_valid_values):
                assigned_values[v] = i / (len(unique_valid_values) - 1) if len(unique_valid_values) > 1 else 0
            color_values_norm = [assigned_values.get(v) if v is not None else None for v in color_values]
            color_values = [v if v is not None else "None" for v in color_values]
            unique_color_labels, unique_color_indices = np.unique(color_values, return_index=True)
            colormap_list = discrete_color_dict.get(discrete_colormap, discrete_color_dict.get("Plotly"))
            color_map: dict[str, str] = {
                label: colormap_list[i % len(colormap_list)] for i, label in enumerate(unique_color_labels)
            }
            colors = [color_map[str(v)] if v is not None else "rgb(150, 150, 150)" for v in color_values]
        elif color_mode == "numerical_categorical":
            cmin = min([v for v in color_values if v is not None])
            cmax = max([v for v in color_values if v is not None])
            if cmax == cmin:
                color_values_norm = [0.5 if v is not None else None for v in color_values]
            else:
                color_values_norm = [(v - cmin) / (cmax - cmin) if v else None for v in color_values]
            color_values = [v if v is not None else np.nan for v in color_values]
            unique_color_labels, unique_color_indices = np.unique(color_values, return_index=True)
        elif color_mode == "numerical":
            cmin = min([v for v in color_values if v is not None])
            cmax = max([v for v in color_values if v is not None])
            color_values_norm = [(v - cmin) / (cmax - cmin) if v else None for v in color_values]
            unique_color_labels = ["None"]
            unique_color_indices = [0]
        elif color_mode == "single_value":
            color_values_norm = [0.5] * len(color_values)
            unique_color_labels = [color_values[0]]
            unique_color_indices = [0]
            colormap_list = discrete_color_dict.get(discrete_colormap, discrete_color_dict.get("Plotly"))
            colors = [colormap_list[0] if v is not None else "rgb(150, 150, 150)" for v in color_values]

        if color_mode in ["numerical", "numerical_categorical"]:
            colormap_list = cont_color_dict.get(colormap, cont_color_dict.get("Viridis"))
            colors = [
                sample_colorscale(colormap_list, [v])[0]
                if (v is not None and not np.isnan(v))
                else "rgb(150, 150, 150)"
                for v in color_values_norm
            ]

        # If style, add a different style for each in the category
        if style:
            styles = [sample.get(style) for sample in data.values()]
            styles = [s if s is not None else "None" for s in styles]
            unique_style_labels, unique_style_indices = np.unique(styles, return_index=True)
            symbols = [list(set(styles)).index(v) for v in styles]
            # to keep symbol values in the ranges 0-32,100-132,200-224
            symbols = [(s % 88) % 32 + 100 * ((s % 88) // 32) for s in symbols]
            lines = [line_styles[s % len(line_styles)] for s in symbols]
        return {
            "colormap": colormap,
            "color_by": color or None,
            "color_mode": color_mode,
            "colors": colors,
            "color_values": color_values,
            "unique_color_labels": unique_color_labels,
            "unique_color_indices": unique_color_indices,
            "cmin": cmin if color else None,
            "cmax": cmax if color else None,
            "style_by": style or None,
            "symbols": symbols if style else None,
            "lines": lines if style else None,
            "unique_style_labels": unique_style_labels if style else None,
            "unique_style_indices": unique_style_indices if style else None,
        }

    # Update the batch cycle graph
    @app.callback(
        Output("batch-cycle-graph", "figure"),
        State("batch-cycle-graph", "figure"),
        State("batches-data-store", "data"),
        Input("plot-style", "value"),
        Input("plot-error-bars", "value"),
        Input("trace-style-store", "data"),
        Input("batch-cycle-y", "value"),
        running=[(Output("loading-message-store", "data"), "Plotting data...", "")],
        prevent_initial_call=True,
    )
    def update_batch_cycle_graph(
        fig: dict,
        data: dict,
        plot_style: str,
        plot_err: str,
        sdata: dict,
        yvar: str,
    ) -> go.Figure:
        # remove old data
        fig["data"] = []
        if not data:
            fig["layout"]["title"] = "No data..."
            return fig

        working_set = set(data.keys())

        fig["layout"]["yaxis"]["title"] = yvar
        fig["layout"]["title"] = f"{yvar} vs cycle"
        always_show_legend = False
        show_legend = not sdata["color_mode"] or always_show_legend
        if plot_err == "none":  # Plot a trace for every sample
            for i, (sample_id, overall) in enumerate(data.items()):
                cycles = get_frame(sample_id, "cycles", working_set)
                if cycles is None:
                    continue
                color_label = overall.get(sdata["color_by"], "") if sdata["color_by"] else ""
                if isinstance(color_label, float):
                    color_label = f"{color_label:.6g}"
                style_label = overall.get(sdata["style_by"], "") if sdata["style_by"] else ""
                if isinstance(style_label, float):
                    style_label = f"{style_label:.6g}"
                hovertemplate = "<br>".join(
                    [
                        f"<b>{overall['Sample ID']}</b>",
                        "Cycle: %{x}",
                        f"{yvar}: %{{y}}",
                    ]
                    + ([f"{sdata['color_by']}: {color_label}"] if sdata["color_by"] else [])
                    + ([f"{sdata['style_by']}: {style_label}"] if sdata["style_by"] else [])
                    + ["<extra></extra>"],
                )
                line = {"width": 3.0} if plot_style == "lines" else {"width": 1.5}
                if sdata["symbols"]:
                    line["dash"] = sdata["lines"][i]
                trace = go.Scattergl(
                    x=cycles["Cycle"].to_numpy(),
                    y=cycles[yvar].to_numpy() if yvar in cycles else [np.nan] * len(cycles),
                    mode=plot_style,
                    name=overall["Sample ID"],
                    line=line,
                    marker={
                        "size": 8,
                        "color": sdata["colors"][i] if sdata["colors"] else None,
                        "symbol": sdata["symbols"][i] if sdata["symbols"] else None,
                        "line": {"width": 0.5, "color": "black"},
                    },
                    showlegend=show_legend,
                    hovertemplate=hovertemplate,
                )
                fig["data"].append(trace)

        else:  # Plot averages with errors
            # Make groups by color and style
            groups: dict[tuple, dict] = {}
            for i, sample in enumerate(data.values()):
                color_label = sample.get(sdata["color_by"], "") if sdata["color_by"] else ""
                style_label = sample.get(sdata["style_by"], "") if sdata["style_by"] else ""
                key = (color_label, style_label)
                if key not in groups:
                    groups[key] = {"samples": [], "idx": i}
                groups[key]["samples"].append(sample)

            # Calculate averages for each group
            for key, group_data in groups.items():
                color_label, style_label = key
                samples = group_data["samples"]
                working_set = {s["Sample ID"] for s in samples}
                dfs = [get_frame(s, "cycles", working_set) for s in working_set]
                dfs = [df for df in dfs if df is not None]
                i = group_data["idx"]
                df = pd.concat(
                    [
                        pd.DataFrame({"x": df["Cycle"], "y": df[yvar] if yvar in df else None})  # noqa: SIM401
                        for df in dfs
                    ]
                )
                df = df.groupby("x")["y"].agg(["mean", "std", "max", "min", "count"]).reset_index()
                df = df.fillna(0)
                df = df.sort_values(by="x")
                # Add the average trace with error bars
                key_str_1 = f"{sdata['color_by']}: {color_label}" if sdata["color_by"] else None
                key_str_2 = f"{sdata['style_by']}: {style_label}" if sdata["style_by"] else None
                key_str = f"{key_str_1}<br>{key_str_2}" if key_str_1 and key_str_2 else key_str_1 or key_str_2
                hovertemplate = "<br>".join(
                    [
                        f"<b>{key_str}</b>",
                        yvar,
                        "Cycle: %{x}",
                        "Mean, stdev: %{customdata[1]:.5g} ± %{customdata[2]:.2g}",
                        "Range: %{customdata[3]:.5g} to %{customdata[4]:.5g}",
                        "Number of samples: %{customdata[0]}",
                        "<extra></extra>",
                    ],
                )
                line = {"width": 3.0} if plot_style == "lines" else {"width": 1.5}
                if sdata["symbols"]:
                    line["dash"] = sdata["lines"][i]
                trace = go.Scattergl(
                    x=df["x"],
                    y=df["max"] if plot_err.startswith("max") else df["mean"],
                    error_y={"type": "data", "array": df["std"]} if plot_err in {"bar", "fill+bar"} else None,
                    mode=plot_style,
                    name=f"{color_label} {style_label}",
                    line=line,
                    marker={
                        "size": 8,
                        "color": sdata["colors"][i] if sdata["colors"] else None,
                        "symbol": sdata["symbols"][i] if sdata["symbols"] else None,
                        "line": {"width": 0.5, "color": "black"},
                    },
                    showlegend=show_legend,
                    customdata=np.stack((df["count"], df["mean"], df["std"], df["min"], df["max"]), axis=-1),
                    hovertemplate=hovertemplate,
                )
                fig["data"].append(trace)

                if plot_err in {"fill", "fill+bar", "max-mean-fill", "max-min-fill"}:  # add fill between errors
                    color = to_rgba(sdata["colors"][i]) if sdata["colors"] else "rgba(0, 0, 0, 0.2)"
                    if plot_err == "max-min-fill":
                        y_fill = df["max"].tolist() + df["min"][::-1].tolist()
                    elif plot_err == "max-mean-fill":
                        y_fill = df["max"].tolist() + df["mean"][::-1].tolist()
                    else:  # standard deviations
                        y_fill = (df["mean"] + df["std"]).tolist() + (df["mean"] - df["std"])[::-1].tolist()
                    trace_fill = go.Scattergl(
                        x=df["x"].tolist() + df["x"][::-1].tolist(),
                        y=y_fill,
                        fill="toself",
                        fillcolor=color,
                        line={"width": 0},
                        mode="lines",
                        showlegend=False,
                        hoverinfo="none",
                    )
                    fig["data"].append(trace_fill)
        return add_legend_colorbar(fig, sdata, plot_style)

    # Update the correlation map
    @app.callback(
        Output("batch-correlation-map", "figure"),
        Output("batch-correlation-x", "data"),
        Output("batch-correlation-y", "data"),
        State("batch-correlation-map", "figure"),
        Input("batches-data-store", "data"),
        running=[(Output("loading-message-store", "data"), "Plotting correlations...", "")],
        prevent_initial_call=True,
    )
    def update_correlation_map(fig: dict, data: dict) -> tuple[dict, list[dict], list[dict]]:
        """Update correlation map when new data is loaded."""
        # data is a list of dicts
        fig["data"] = []
        if not data or len(data) < 3:
            return fig, [], []
        data_correlations = [{k: v for k, v in s.items() if v and not isinstance(v, list)} for s in data.values()]
        dfs = [pd.DataFrame(d, index=[0]) for d in data_correlations]
        if not dfs:
            return fig, [], []
        df = pd.concat(dfs, ignore_index=True)

        # Remove columns where all values are the same
        def is_constant(series: pd.Series) -> bool:
            """Check if a series is constant."""
            arr = series.to_numpy()
            return arr.shape[0] == 0 or (arr[0] == arr).all()

        df = df.loc[:, [not is_constant(df[col]) for col in df.columns]]

        # remove other unnecessary columns
        columns_not_needed = [
            "Sample ID",
            "Last efficiency (%)",
            "Last specific discharge capacity (mAh/g)",
            "Capacity loss (%)",
        ]
        df = df.drop(columns=columns_not_needed, errors="ignore")

        # sort columns reverse alphabetically
        df = df.reindex(sorted(df.columns), axis=1)
        options = list(df.columns)
        options += ["Sample ID"]
        df.columns = ["<br>".join(textwrap.wrap(col, width=24)) for col in df.columns]

        # Calculate the correlation matrix
        corr = correlation_matrix(df)

        # Use Plotly Express to create the heatmap
        fig["data"] = [
            go.Heatmap(
                z=corr,
                x=df.columns,
                y=df.columns,
                colorscale="balance",
                zmin=-1,
                zmax=1,
                hoverongaps=False,
                hoverinfo="x+y+z",
            ),
        ]

        return fig, options, options

    # On clicking the correlation map, update the X-axis and Y-axis dropdowns
    @app.callback(
        Output("batch-correlation-x", "value"),
        Output("batch-correlation-y", "value"),
        Input("batch-correlation-map", "clickData"),
        prevent_initial_call=True,
    )
    def update_correlation_vars(click_data: dict) -> tuple[str, str]:
        """Update the x and y variables based on the clicked data."""
        if not click_data:
            raise PreventUpdate
        point = click_data["points"][0]
        xvar = point["x"].replace("<br>", " ")
        yvar = point["y"].replace("<br>", " ")
        return xvar, yvar

    # On changing x and y axes, update the correlation graph
    @app.callback(
        Output("batch-correlation-graph", "figure"),
        State("batch-correlation-graph", "figure"),
        State("batches-data-store", "data"),
        Input("trace-style-store", "data"),
        Input("batch-correlation-x", "value"),
        Input("batch-correlation-y", "value"),
        Input("batch-correlation-legend", "checked"),
        prevent_initial_call=True,
    )
    def update_correlation_graph(
        fig: dict,
        data: dict,
        sdata: dict,
        xvar: str,
        yvar: str,
        show_legend: bool,
    ) -> go.Figure:
        """Update the correlation graph based on the selected x and y variables."""
        fig["data"] = []
        if not xvar or not yvar:
            return fig
        fig["layout"]["title"] = f"{xvar} vs {yvar}"
        fig["layout"]["xaxis"]["title"] = xvar
        fig["layout"]["yaxis"]["title"] = yvar
        x = [s.get(xvar) for s in data.values()]
        y = [s.get(yvar) for s in data.values()]

        # Check if axes are categorical or numerical
        x_categorical = any(isinstance(val, str) for val in x)
        y_categorical = any(isinstance(val, str) for val in y)

        if x_categorical:
            fig["layout"]["xaxis"]["type"] = "category"
            x = [s.get(xvar, "None") for s in data.values()]
            x = [v if v is not None else "None" for v in x]
            x_categories = sorted(set(x))
            fig["layout"]["xaxis"]["categoryorder"] = "array"
            fig["layout"]["xaxis"]["categoryarray"] = x_categories
            # put None at the end
            if "None" in x_categories:
                x_categories.remove("None")
                x_categories.append("None")
        else:
            fig["layout"]["xaxis"]["type"] = "linear"

        if y_categorical:
            fig["layout"]["yaxis"]["type"] = "category"
            y = [s.get(yvar, "None") for s in data.values()]
            y = [v if v is not None else "None" for v in y]
            y_categories = sorted(set(y))
            fig["layout"]["yaxis"]["categoryorder"] = "array"
            fig["layout"]["yaxis"]["categoryarray"] = y_categories
            # put None at the end
            if "None" in y_categories:
                y_categories.remove("None")
                y_categories.append("None")
        else:
            fig["layout"]["yaxis"]["type"] = "linear"

        hover_info = [
            "Sample ID",
            "N:P ratio",
            "Formation C",
            "Rack position",
            "Run ID",
        ]
        customdata = [[s.get(col, "") for col in hover_info] for s in data.values()]
        hovertemplate = "<br>".join(
            [
                "Sample ID: %{customdata[0]}",
                f"{xvar}: %{{x}}",
                f"{yvar}: %{{y}}",
            ]
            + [f"{col}: %{{customdata[{i + 1}]}}" for i, col in enumerate(hover_info[1:])]
            + ["<extra></extra>"],
        )
        trace = go.Scatter(
            x=x,
            y=y,
            mode="markers",
            marker={
                "size": 10,
                "color": sdata["colors"] or None,
                "symbol": sdata["symbols"] or None,
                "line": {"width": 1, "color": "black"},
            },
            showlegend=False,
            customdata=customdata,
            hovertemplate=hovertemplate,
        )
        gofig = go.Figure(fig)
        gofig.add_trace(trace)

        if show_legend:
            gofig = add_legend_colorbar(gofig, sdata, "markers")
        return gofig
