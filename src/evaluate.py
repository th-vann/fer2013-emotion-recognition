import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from data import CLASSES, DATA_DIR, get_loaders
from models import build_model
from plots import NAMES, plot_confusion, plot_examples

ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(device)), dim=1).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def pick_examples(probs, labels, correct, k=12, seed=0):
    """Pick k examples (correct or incorrect), spread across classes, most confident first."""
    preds, conf = probs.argmax(1), probs.max(1)
    mask = (preds == labels) if correct else (preds != labels)
    chosen = []
    per_class = max(1, k // len(CLASSES))
    for c in range(len(CLASSES)):
        idx = np.where(mask & (labels == c))[0]
        idx = idx[np.argsort(-conf[idx])][:per_class]
        chosen.extend(idx.tolist())
    if len(chosen) < k:  #fill up
        rest = [i for i in np.where(mask)[0][np.argsort(-conf[mask])] if i not in chosen]
        chosen.extend(rest[: k - len(chosen)])
    return chosen[:k]


def evaluate_model(name, batch_size, data_dir, device):
    loaders, counts, test_folder = get_loaders(name, batch_size, data_dir=data_dir, num_workers=2)
    model = build_model(name, pretrained=False).to(device)
    ckpt = ROOT / "checkpoints" / f"{name}_best.pt"
    model.load_state_dict(torch.load(ckpt, map_location=device))
    probs, labels = predict(model, loaders["test"], device)
    preds = probs.argmax(1)

    out = ROOT / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    report = classification_report(labels, preds, target_names=CLASSES, digits=4, output_dict=True)
    (out / "classification_report.txt").write_text(
        classification_report(labels, preds, target_names=CLASSES, digits=4))
    cm = confusion_matrix(labels, preds, labels=list(range(len(CLASSES))))
    plot_confusion(cm, name, out / "confusion_matrix.png")
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(out / "confusion_matrix.csv")

    # common confusion
    rows = []
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if i != j and cm[i, j] > 0:
                rows.append(dict(true=CLASSES[i], predicted=CLASSES[j], count=int(cm[i, j]),
                                 share_of_true_class=round(cm[i, j] / cm[i].sum(), 4)))
    conf_df = pd.DataFrame(rows).sort_values("count", ascending=False)
    conf_df.to_csv(out / "top_confusions.csv", index=False)

    #Example predictions
    def load(i):
        return np.array(Image.open(test_folder.samples[i][0]).convert("L"))

    conf = probs.max(1)
    for correct, fname, title in [(True, "correct_examples.png", "Correct predictions"),
                                  (False, "incorrect_examples.png", "Incorrect predictions")]:
        idx = pick_examples(probs, labels, correct)
        plot_examples([load(i) for i in idx], labels[idx], preds[idx], conf[idx],
                      f"{title} - {NAMES[name]}", out / fname)

    metrics = dict(model=name, test_accuracy=round(acc, 4), test_macro_f1=round(macro_f1, 4),
                   test_weighted_f1=round(report["weighted avg"]["f1-score"], 4),
                   per_class={c: {k: round(v, 4) for k, v in report[c].items()} for c in CLASSES},
                   top_confusions=conf_df.head(5).to_dict("records"))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\n=== {NAMES[name]} ===\nTest accuracy: {acc:.4f}   Macro-F1: {macro_f1:.4f}")
    print((out / "classification_report.txt").read_text())
    print("Top confusions:\n", conf_df.head(5).to_string(index=False))
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["custom_cnn", "resnet18"])
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--data-dir", default=str(DATA_DIR))
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_metrics = [evaluate_model(m, args.batch_size, args.data_dir, device) for m in args.models]

    lines = ["| Model | Params | Best val acc | Test accuracy | Test macro-F1 | Train time (min) |",
             "|---|---|---|---|---|---|"]
    for m in all_metrics:
        cfg_path = ROOT / "results" / m["model"] / "train_config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        lines.append(f"| {NAMES[m['model']]} | {cfg.get('parameters', 0):,} | "
                     f"{cfg.get('best_val_acc', float('nan')):.4f} | {m['test_accuracy']:.4f} | "
                     f"{m['test_macro_f1']:.4f} | {cfg.get('train_minutes', '-')} |")
    lines += ["", "Per-class F1 on the test set:", "",
              "| Class | " + " | ".join(NAMES[m["model"]] for m in all_metrics) + " |",
              "|---|" + "---|" * len(all_metrics)]
    for c in CLASSES:
        lines.append(f"| {c} | " + " | ".join(f"{m['per_class'][c]['f1-score']:.4f}" for m in all_metrics) + " |")
    (ROOT / "results" / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
