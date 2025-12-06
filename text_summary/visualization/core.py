from typing import Dict, List, Optional, Tuple, Union
from .style import with_style, PlotStyle
import matplotlib.pyplot as plt
import numpy as np

# TODO: Consider making palette and color selection a method of the PlotStyle class if we implement a lot of plot types
# TODO: Add functions for heatmaps or bar charts if we need them later.

@with_style()
def plot_line(
        title: str,
        x_label: str,
        y_label: str,
        data: Dict[str, Union[List[float], Tuple[List[float], List[float]]]],
        save_path: Optional[str] = None,
        _plot_style: PlotStyle = None,
) -> plt.Figure:
    """
    Plots a line chart with the given data and style. Unless a different style is needed, this will keep all of our
    plots consistent.

    title: str
    x_label: str
        Label for the x-axis.
    y_label: str
        Label for the y-axis.
    data: Dict[str, Union[List[float], Tuple[List[float], List[float]]]]
    save_path: Optional[str]
        If given, saves the plot to this path. Doesn't save if None.
    """

    fig, ax = plt.subplots(figsize=_plot_style.default_figsize, dpi=_plot_style.dpi)
    palette = [
        _plot_style.primary_color,
        _plot_style.secondary_color,
        _plot_style.accent_color,
        _plot_style.success_color,
        ]

    # Iterate over the provided lines, selecting a color from the palette and plotting them
    for i, (label, values) in enumerate(data.items()):
        if isinstance(values, tuple) and len(values) == 2:
            x, y = values
        else:
            x = np.arange(len(values))
            y = values
        color = palette[i % len(palette)]
        ax.plot(x, y, label=label, color=color, marker='o')

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=_plot_style.grid_alpha, linestyle=_plot_style.grid_linestyle)

    if _plot_style.tight_layout:
        fig.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=_plot_style.dpi, bbox_inches='tight')

    return fig


