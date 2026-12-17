
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "fer2013"


def get_transforms(model_name, train):
    """
    custom_cnn: 1 x 48 x 48 grayscale input (the native FER-2013 size).
    resnet18:   3 x 96 x 96 input, because the ImageNet-pretrained ResNet expects
                3 channels and works better on images larger than 48 x 48.
    """
    if model_name == "resnet18":

        size, channels = 96, 3
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics
    else:
        size, channels = 48, 1
        mean, std = [0.5], [0.5]

    steps = [transforms.Grayscale(num_output_channels=channels)]
    if train:

        #light augmentation
        steps += [
            transforms.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    else:
        steps += [transforms.Resize(size)]
    steps += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(steps)


class SubsetWithTransform(Dataset):
    """A subset of an ImageFolder that applies its own transform."""

    def __init__(self, base, indices, transform):
        self.base, self.indices, self.transform = base, list(indices), transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        path, label = self.base.samples[self.indices[i]]
        img = self.base.loader(path)
        return self.transform(img), label


def get_splits(val_fraction=0.15, seed=42, data_dir=DATA_DIR):

    #Split Kaggle's train folder into train/validation  

    full_train = datasets.ImageFolder(Path(data_dir) / "train")
    test = datasets.ImageFolder(Path(data_dir) / "test")
    assert full_train.classes == CLASSES, f"Unexpected classes: {full_train.classes}"
    labels = np.array(full_train.targets)
    train_idx, val_idx = train_test_split(
        np.arange(len(labels)), test_size=val_fraction, stratify=labels, random_state=seed
    )
    return full_train, train_idx, val_idx, test


def class_counts(labels):
    return np.bincount(np.asarray(labels), minlength=len(CLASSES))


def get_loaders(model_name, batch_size=64, val_fraction=0.15, seed=42, num_workers=2, data_dir=DATA_DIR):
    full_train, train_idx, val_idx, test = get_splits(val_fraction, seed, data_dir)
    train_ds = SubsetWithTransform(full_train, train_idx, get_transforms(model_name, True))
    val_ds = SubsetWithTransform(full_train, val_idx, get_transforms(model_name, False))
    test_ds = SubsetWithTransform(test, range(len(test)), get_transforms(model_name, False))

    pin = torch.cuda.is_available()
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin)
    loaders = {
        "train": DataLoader(train_ds, shuffle=True, **kw),
        "val": DataLoader(val_ds, shuffle=False, **kw),
        "test": DataLoader(test_ds, shuffle=False, **kw),
    }
    targets = np.array(full_train.targets)
    counts = {
        "train": class_counts(targets[train_idx]).tolist(),
        "val": class_counts(targets[val_idx]).tolist(),
        "test": class_counts(test.targets).tolist(),
    }
    return loaders, counts, test
