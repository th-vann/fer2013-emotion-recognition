import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from data import CLASSES, DATA_DIR, get_loaders
from models import build_model, count_parameters
from plots import plot_class_distribution, plot_curves

ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over the data. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, leave=False, desc="train" if training else "eval"):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += y.size(0)
    return total_loss / n, correct / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["custom_cnn", "resnet18"], required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--no-class-weights", action="store_true",
                   help="use plain cross-entropy instead of class-weighted cross-entropy")
    p.add_argument("--no-pretrained", action="store_true",
                   help="resnet18 only: start from random weights instead of ImageNet weights")
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--data-dir", default=str(DATA_DIR))
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    loaders, counts, _ = get_loaders(args.model, args.batch_size, args.val_fraction,
                                     args.seed, args.num_workers, args.data_dir)
    out_dir = ROOT / "results" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "checkpoints").mkdir(exist_ok=True)
    print("Class counts:", json.dumps(counts))
    plot_class_distribution(counts, ROOT / "results" / "class_distribution.png")

    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    print(f"{args.model}: {count_parameters(model):,} trainable parameters")

    #class imbalance: normalised to mean 1 so rare classes such as "disgust" are not ignored by the model tho
    if args.no_class_weights:
        weights = None
    else:
        train_counts = np.array(counts["train"], dtype=np.float64)
        w = train_counts.sum() / (len(CLASSES) * train_counts)
        weights = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
        print("Class weights:", dict(zip(CLASSES, np.round(w / w.mean(), 2).tolist())))
    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history, best_acc, best_epoch = [], 0.0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step()
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc))
        flag = ""
        if va_acc > best_acc:
            best_acc, best_epoch = va_acc, epoch
            torch.save(model.state_dict(), ROOT / "checkpoints" / f"{args.model}_best.pt")
            flag = "  <- best, saved"
        print(f"Epoch {epoch:2d}/{args.epochs}  train loss {tr_loss:.4f} acc {tr_acc:.4f}  "
              f"val loss {va_loss:.4f} acc {va_acc:.4f}{flag}")

    minutes = (time.time() - start) / 60
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    plot_curves(history, args.model, out_dir / "curves.png")
    config = vars(args) | dict(device=str(device), best_val_acc=best_acc, best_epoch=best_epoch,
                               train_minutes=round(minutes, 1), class_counts=counts,
                               parameters=count_parameters(model))
    (out_dir / "train_config.json").write_text(json.dumps(config, indent=2))
    print(f"Done in {minutes:.1f} min. Best val acc {best_acc:.4f} at epoch {best_epoch}.")


if __name__ == "__main__":
    main()
