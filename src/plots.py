import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from data import CLASSES

NAMES = {"custom_cnn": "Custom CNN", "resnet18": "ResNet-18 (transfer learning)"}


def plot_class_distribution(counts, path):
    x = np.arange(len(CLASSES))
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.27
    for i, split in enumerate(["train", "val", "test"]):
        ax.bar(x + (i - 1) * width, counts[split], width, label=split)
    ax.set_xticks(x, CLASSES)
    ax.set_ylabel("Number of images")
    ax.set_title("FER-2013 class distribution per split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curves(history, model_name, path):
    epochs = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(epochs, [h["train_loss"] for h in history], label="train")
    a1.plot(epochs, [h["val_loss"] for h in history], label="validation")
    a1.set_title("Loss")
    a2.plot(epochs, [h["train_acc"] for h in history], label="train")
    a2.plot(epochs, [h["val_acc"] for h in history], label="validation")
    a2.set_title("Accuracy")
    for a in (a1, a2):
        a.set_xlabel("Epoch")
        a.legend()
        a.grid(alpha=0.3)
    fig.suptitle(NAMES.get(model_name, model_name))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm, model_name, path):
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=CLASSES,
                yticklabels=CLASSES, ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Normalised confusion matrix - {NAMES.get(model_name, model_name)}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_examples(images, true, pred, conf, title, path):
    """images: list of 48x48 uint8 arrays."""
    n = len(images)
    cols = min(n, 6)
    rows = int(np.ceil(n / cols)) if n else 1
    fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2.7 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, ax in enumerate(axes.ravel()[:n]):
        ax.imshow(images[i], cmap="gray")
        color = "green" if true[i] == pred[i] else "red"
        ax.set_title(f"T: {CLASSES[true[i]]}\nP: {CLASSES[pred[i]]} ({conf[i]:.0%})", fontsize=9, color=color)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
