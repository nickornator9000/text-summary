"""
Text summarization visualization utilities.

This module standardizes our plots to reduce boilerplate and create some visual consistency in the written report

Example usage:
    from text_summary.visualization import plot_training_curves, load_trainer_history

    # Load training history
    history = load_trainer_history("outputs/trainer_state.json")

    # Create a training curve plot
    plot_training_curves(
         train_loss=history['loss'].tolist(),
         val_loss=history['eval_loss'].tolist(),
         save_path="loss_curves.png"
    )
"""

# Style configuration
from .style import PlotStyle, DEFAULT_STYLE, with_style

# Core functions
from .core import plot_line

# Training plots
from .training import (
    load_training_history,
    plot_training_curves,
    plot_lr_schedule,
)

__all__ = [
    # Style
    'PlotStyle',
    'DEFAULT_STYLE',
    'with_style',

    # Core
    'plot_line',

    # Training
    'load_training_history',
    'plot_training_curves',
    'plot_lr_schedule',
]