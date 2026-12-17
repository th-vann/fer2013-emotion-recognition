import torch.nn as nn
from torchvision import models


def conv_block(in_ch, out_ch, dropout):
    """Two 3x3 conv layers + BatchNorm + ReLU, then 2x2 max-pool and dropout."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout(dropout),
    )


class CustomCNN(nn.Module):
    """Input 1x48x48 -> 64x24x24 -> 128x12x12 -> 256x6x6 -> 512x3x3 -> 7 classes."""

    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 64, 0.1),
            conv_block(64, 128, 0.2),
            conv_block(128, 256, 0.3),
            conv_block(256, 512, 0.3),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_resnet18(num_classes=7, pretrained=True):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet18(weights=weights)
    net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.fc.in_features, num_classes))
    return net


def build_model(name, num_classes=7, pretrained=True):
    if name == "custom_cnn":
        return CustomCNN(num_classes)
    if name == "resnet18":
        return build_resnet18(num_classes, pretrained)
    raise ValueError(f"Unknown model: {name}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
