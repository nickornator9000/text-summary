"""
Util functions for loading and plotting training runs.

TODO: If you add something other than a line plot, please add the core plot type to visualization/core.py first, then
      build a specific implementation here.
"""

from typing import Dict, List, Optional, Union, Tuple
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import json

from .core import plot_line
from .style import with_style, PlotStyle

# TODO: We probably want dedicated plots for ROUGE scores

def load_training_history(log_path: Union[str, Path]) -> pd.DataFrame:
    """
    Loads history of a training run from a JSON file.

    Args:
        log_path: Path to the JSON log file. Must be a file, not a directory.

    Returns:
        pd.DataFrame: DataFrame containing the training history.
    """

    path = Path(log_path)
    if path.is_file():
        with open(path, 'r') as f:
            data = json.load(f)
        return pd.DataFrame(data)
    else :
        raise FileNotFoundError("Log file not found: {}", log_path)

@with_style()
def plot_training_curves(
    title: str,
    train_loss: Union[List[float], Tuple[List[int], List[float]]],
    validation_loss: Union[List[float], Tuple[List[int], List[float]]],
    save_path: Optional[str] = None,
    _plot_style: Optional[PlotStyle] = None
) -> plt.Figure:
    """
    Plots training and validation loss.

    Args:
        title: It's the title of the plot. Fancy!
        train_loss: Training loss over epochs.
        validation_loss: Validation loss over epochs.
        save_path: Optional path to save the plot. If None, the plot is not saved.

    Returns:
        plt.Figure: The generated plot.
    """
    data = {"Train Loss": train_loss, "Validation Loss": validation_loss}

    # Determine x-axis label based on input format
    x_label = "Step" if isinstance(train_loss, tuple) else "Epoch"

    return plot_line(
        title=title,
        data=data,
        x_label=x_label,
        y_label="Loss",
        save_path=save_path,
    )

@with_style()
def plot_lr_schedule(
    title: str,
    lrs: List[float],
    save_path: Optional[str] = None,
    _plot_style: Optional[PlotStyle] = None
) -> plt.Figure:
    """
    Plots learning rate over experiment run time.

    TODO: If we use manual LR scheduling, this will help find correlations between LR changes and loss/metric changes.
     Not sure that we need to submit this, but it may be helpful for debugging training runs.

    Args:
        title: It's the title of the plot. Fancy!
        lrs: Learning rates over epochs.
        save_path: Optional path to save the plot. If None, the plot is not saved.
    """
    data = {"Learning Rates": lrs}
    return plot_line(
        title=title,
        data=data,
        x_label="Epoch",
        y_label="Learning Rate",
        save_path=save_path,
    )
