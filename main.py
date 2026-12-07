import csv
import json
import platform
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from plots import save_plots


ROOT = Path(__file__).resolve().parent
SEED = 42
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
CLASSES = tuple(range(10))


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 2 * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, len(CLASSES)),
        )

    def forward(self, images):
        return self.layers(images)


def load_train_validation():
    digits = load_digits()
    images = torch.from_numpy(digits.images).float().unsqueeze(1) / 16
    labels = torch.from_numpy(digits.target).long()
    train, validation = train_test_split(
        np.arange(len(labels)),
        test_size=0.2,
        random_state=SEED,
        stratify=digits.target,
    )
    return TensorDataset(images[train], labels[train]), TensorDataset(
        images[validation], labels[validation]
    )


def load_independent_test(directory):
    with (directory / "labels.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    filenames = [row["file"] for row in rows]
    labels = torch.tensor([int(row["label"]) for row in rows])
    if len(set(filenames)) != len(filenames) or len(filenames) < 50:
        raise ValueError("The test manifest must contain at least 50 unique images.")
    if set(labels.tolist()) != set(CLASSES):
        raise ValueError("The test manifest must contain all ten digit classes.")

    inputs = []
    originals = []
    for filename in filenames:
        with Image.open(directory / filename) as image:
            grayscale = image.convert("L")
            originals.append(np.array(grayscale))
            resized = grayscale.resize((8, 8), Image.Resampling.BOX)
            inputs.append(np.array(resized, dtype=np.float32) / 255)
    images = torch.from_numpy(np.stack(inputs)).unsqueeze(1)
    return TensorDataset(images, labels), filenames, originals


def train_epoch(model, batches, optimizer, loss_fn):
    model.train()
    for images, labels in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()


@torch.inference_mode()
def evaluate(model, batches, loss_fn):
    model.eval()
    loss_sum = 0.0
    targets = []
    predictions = []
    for images, labels in batches:
        logits = model(images)
        loss_sum += loss_fn(logits, labels).item() * len(labels)
        targets.append(labels)
        predictions.append(logits.argmax(dim=1))
    targets = torch.cat(targets).numpy()
    predictions = torch.cat(predictions).numpy()
    correct = int(np.count_nonzero(targets == predictions))
    metrics = {
        "samples": len(targets),
        "correct": correct,
        "loss": loss_sum / len(targets),
        "accuracy": correct / len(targets),
        "macro_f1": float(f1_score(targets, predictions, labels=CLASSES, average="macro")),
    }
    return metrics, targets, predictions


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train, validation = load_train_validation()
    shuffled_train = DataLoader(
        train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    train_batches = DataLoader(train, batch_size=BATCH_SIZE)
    validation_batches = DataLoader(validation, batch_size=BATCH_SIZE)

    model = DigitCNN()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    history = []
    best_loss = float("inf")
    for epoch in range(1, EPOCHS + 1):
        train_epoch(model, shuffled_train, optimizer, loss_fn)
        train_stats, _, _ = evaluate(model, train_batches, loss_fn)
        validation_stats, _, _ = evaluate(model, validation_batches, loss_fn)
        history.append(
            (epoch, train_stats["loss"], validation_stats["loss"],
             train_stats["accuracy"], validation_stats["accuracy"])
        )
        if validation_stats["loss"] < best_loss:
            best_loss = validation_stats["loss"]
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        print(
            f"{epoch:02d}/{EPOCHS}  "
            f"train: loss={train_stats['loss']:.4f}, acc={train_stats['accuracy']:.2%}  "
            f"val: loss={validation_stats['loss']:.4f}, "
            f"acc={validation_stats['accuracy']:.2%}",
            flush=True,
        )

    model.load_state_dict(best_state)
    train_stats, _, _ = evaluate(model, train_batches, loss_fn)
    validation_stats, validation_true, validation_pred = evaluate(
        model, validation_batches, loss_fn
    )
    test, filenames, originals = load_independent_test(ROOT / "test_data")
    test_stats, test_true, test_pred = evaluate(
        model, DataLoader(test, batch_size=BATCH_SIZE), loss_fn
    )
    validation_cm = confusion_matrix(validation_true, validation_pred, labels=CLASSES)
    test_cm = confusion_matrix(test_true, test_pred, labels=CLASSES)
    summary = {
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "device": "cpu",
            "platform": platform.platform(),
        },
        "seed": SEED,
        "trainable_parameters": sum(param.numel() for param in model.parameters()),
        "best_epoch": best_epoch,
        "train": train_stats,
        "validation": {**validation_stats, "confusion_matrix": validation_cm.tolist()},
        "test": {**test_stats, "confusion_matrix": test_cm.tolist()},
    }
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    torch.save(best_state, results / "model.pt")
    (results / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(
        results / "history.csv",
        ("epoch", "train_loss", "validation_loss", "train_accuracy", "validation_accuracy"),
        history,
    )
    write_csv(
        results / "test_predictions.csv",
        ("file", "label", "prediction"),
        zip(filenames, test_true, test_pred, strict=True),
    )
    save_plots(ROOT / "assets", history, best_epoch, validation_cm, test_cm, originals,
               test_true, test_pred)
    print(f"Selected epoch: {best_epoch}. Independent test: {test_stats['accuracy']:.2%}.")


if __name__ == "__main__":
    main()
