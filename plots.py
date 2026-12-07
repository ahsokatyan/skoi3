from math import ceil

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator, PercentFormatter


TRAIN = "#25728c"
VALIDATION = "#bc541e"


def make_figure(size):
    figure = Figure(figsize=size, layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    return figure


def plot_history(directory, history, best_epoch):
    figure = make_figure((9, 3.7))
    loss, accuracy = figure.subplots(1, 2)
    epochs, train_loss, val_loss, train_accuracy, val_accuracy = np.asarray(history).T
    for axis, train, validation, title in (
        (loss, train_loss, val_loss, "Кросс-энтропия"),
        (accuracy, train_accuracy, val_accuracy, "Доля верных ответов"),
    ):
        axis.plot(epochs, train, color=TRAIN, linewidth=2, label="Обучение")
        axis.plot(epochs, validation, color=VALIDATION, linewidth=2, label="Валидация")
        axis.axvline(best_epoch, color="#666666", linestyle="--", linewidth=1,
                     label=f"Выбранная эпоха ({best_epoch})")
        axis.set(title=title, xlabel="Эпоха", xlim=(1, len(epochs)))
        axis.xaxis.set_major_locator(MultipleLocator(5))
        axis.grid(alpha=0.2)
    loss.legend(fontsize=8, loc="upper right")
    accuracy.yaxis.set_major_formatter(PercentFormatter(1))
    figure.savefig(directory / "learning_curves.png", dpi=170)


def plot_confusion(directory, validation, test):
    figure = make_figure((9, 4.4))
    for axis, matrix, title in zip(
        figure.subplots(1, 2), (validation, test), ("Валидация", "Независимый тест"),
        strict=True,
    ):
        maximum = matrix.max()
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum, interpolation="nearest")
        axis.set(title=title, xlabel="Предсказание", ylabel="Верная метка",
                 xticks=range(10), yticks=range(10))
        for row, column in np.ndindex(matrix.shape):
            value = matrix[row, column]
            if value:
                color = "white" if value > maximum * 0.55 else "#17324d"
                axis.text(column, row, str(value), ha="center", va="center",
                          fontsize=8, color=color)
    figure.savefig(directory / "confusion_matrices.png", dpi=170)


def plot_predictions(directory, originals, targets, predictions):
    columns = 10
    rows = ceil(len(originals) / columns)
    figure = make_figure((9, rows))
    axes = figure.subplots(rows, columns).ravel()
    for axis in axes:
        axis.set_axis_off()
    for number, (axis, original, label, prediction) in enumerate(
        zip(axes[:len(originals)], originals, targets, predictions, strict=True), start=1
    ):
        axis.imshow(original, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        color = "#175d40" if label == prediction else "#a82020"
        axis.set_title(f"{number:02d} · {label} → {prediction}", fontsize=8, color=color)
    figure.savefig(directory / "test_examples.png", dpi=170)


def save_plots(directory, history, best_epoch, validation, test, originals, targets,
               predictions):
    directory.mkdir(exist_ok=True)
    plot_history(directory, history, best_epoch)
    plot_confusion(directory, validation, test)
    plot_predictions(directory, originals, targets, predictions)
