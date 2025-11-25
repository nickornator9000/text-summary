from typing import Dict, Optional, Union
from dataclasses import dataclass
import matplotlib.pyplot as plt
from functools import wraps

@dataclass
class PlotStyle:
    """
    Style configuration for text summary visualizations.

    TODO: Update these when we start writing the report and see what looks best. Some of the defaults come from styles
          used on the notebooks provided in our class assignments, and others are just different color combos and line
          styles I've tried in various classes. This generates fairly large plots with comparatively small labels, so
          will probably need tweaking if we go with IEEE for the report format. Make sure we strip this before we submit.
    """

    # Colors
    primary_color: str = "#2E86AB"  # Blue
    secondary_color: str = "#A23B72"  # Purple
    accent_color: str = "#F18F01"  # Orange
    success_color: str = "#06A77D"  # Green
    warning_color: str = "#D4AF37"  # Gold
    error_color: str = "#C73E1D"  # Red

    # Typography
    font_family: str = "Arial, sans-serif"
    title_size: int = 14
    label_size: int = 12
    tick_size: int = 10
    legend_size: int = 10

    # Figure Dimensions
    default_figsize: tuple = (10, 6)
    small_figsize: tuple = (8, 5)
    large_figsize: tuple = (12, 7)
    wide_figsize: tuple = (14, 6)

    # Grid settings
    grid_alpha: float = 0.3
    grid_linestyle: str = "--"
    line_width: float = 2.0
    marker_size: float = 6.0

    # Layout
    dpi: int = 300
    tight_layout: bool = True

    def to_dict(self) -> Dict[str, str | bool | int | float | str | tuple]:
        """Converts to a dict of the values matplotlib recognizes (rcParams)."""
        return {
            'figure.autolayout': True,
            'figure.figsize': self.default_figsize,
            'figure.dpi': self.dpi,
            'font.family': self.font_family,
            'font.size': self.label_size,
            'axes.titlesize': self.title_size,
            'axes.labelsize': self.label_size,
            'xtick.labelsize': self.tick_size,
            'ytick.labelsize': self.tick_size,
            'legend.fontsize': self.legend_size,
            'lines.linewidth': self.line_width,
            'lines.markersize': self.marker_size,
            'grid.alpha': self.grid_alpha,
            'grid.linestyle': self.grid_linestyle,
            'savefig.dpi': self.dpi,
            'savefig.format': 'png',
            'savefig.bbox': 'tight' if self.tight_layout else 'standard',
        }

# Global default style
DEFAULT_STYLE = PlotStyle()

def with_style(style: Optional[PlotStyle] = None) -> callable:
    """
    Applies a style to a plotting function using a decorator. If no args are given, uses the PlotStyle defaults.

    Args:
        style: PlotStyle instance. If None, uses DEFAULT_STYLE.

    Example:
        @with_style()
        def my_plot(data, ax=None, _plot_style=None) -> plt.Figure:
            # Plotting code here. Apply values from _plot_style dict here.
            return fig
    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            _style = style or DEFAULT_STYLE

            with plt.style.context('seaborn-v0_8-paper'):
                old_params = plt.rcParams.copy()
                plt.rcParams.update(_style.to_dict())

                try:
                    result = func(*args, **kwargs, _plot_style=_style)
                    return result
                finally:
                    # Restore original params
                    plt.rcParams.update(old_params)

        return wrapper

    return decorator
