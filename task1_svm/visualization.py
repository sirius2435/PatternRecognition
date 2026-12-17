from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def save_confusion_matrix(
    matrix: np.ndarray, class_names: list[str], title: str, path: Path
) -> None:
    figure = Figure(figsize=(9.0, 7.5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    image = axis.imshow(matrix, cmap="Blues", vmin=0)
    labels = [name.replace("_", " ") for name in class_names]
    ticks = np.arange(len(labels))
    axis.set_xticks(ticks, labels, rotation=45, ha="right", rotation_mode="anchor")
    axis.set_yticks(ticks, labels)
    axis.set(xlabel="Predicted class", ylabel="True class", title=title)
    for (row, col), value in np.ndenumerate(matrix):
        color = "white" if value > matrix.max() / 2 else "#162739"
        axis.text(col, row, str(value), ha="center", va="center", color=color)
    figure.colorbar(image, ax=axis, label="Samples", shrink=0.8)
    figure.savefig(path, dpi=180)
