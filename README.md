# Facial Emotion Recognition on FER-2013

CECS 456 Machine Learning, Final Project (Project 2).

This project classifies 48×48 grayscale face images into seven emotions
(angry, disgust, fear, happy, neutral, sad, surprise). Two CNN-based models are
trained and compared on the same data split:

| Model | Idea | Input |
|---|---|---|
| **Custom CNN** | VGG-style CNN (4 conv blocks, BatchNorm, Dropout) trained from scratch | 1×48×48 |
| **ResNet-18** | ImageNet-pretrained ResNet-18, fully fine-tuned (transfer learning) | 3×96×96 (gray image copied to 3 channels, resized) |

Both are evaluated with accuracy, macro-F1, per-class F1, a confusion matrix,
and examples of correct and incorrect predictions.

## Results

After running the code, the final numbers are in [`results/summary.md`](results/summary.md)
and the figures are in `results/`.

## Repository layout

```
src/
  download_data.py   download FER-2013 from Kaggle into data/fer2013/
  data.py            train/validation split, preprocessing, augmentation
  models.py          Custom CNN and ResNet-18 definitions
  train.py           training loop (saves best checkpoint + curves)
  evaluate.py        test-set metrics, confusion matrix, example predictions
  plots.py           figure helpers
notebooks/
  FER2013_Colab.ipynb  runs everything on Google Colab (free GPU)
results/             metrics and figures produced by the code
```

## 1. Get the data

Dataset: **FER-2013** on Kaggle, <https://www.kaggle.com/datasets/msambare/fer2013>
(original source: Goodfellow et al., *Challenges in Representation Learning*, ICML 2013 workshop).

```bash
python src/download_data.py
```

This uses `kagglehub` to download the dataset into `data/fer2013/train` and
`data/fer2013/test`. If it fails, download the zip from the Kaggle page by hand
and unzip it so that the folders are `data/fer2013/train/<emotion>/*.png`
and `data/fer2013/test/<emotion>/*.png`.

## 2. Install dependencies

Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

A GPU is strongly recommended. On Google Colab (free T4 GPU), the whole
pipeline takes roughly 30 to 40 minutes. The easiest way is to open
`notebooks/FER2013_Colab.ipynb` in Colab and run all cells.

## 3. Train

```bash
python src/train.py --model custom_cnn --epochs 30 --lr 1e-3
python src/train.py --model resnet18   --epochs 15 --lr 3e-4
```

Settings used for the reported results (all other options are the defaults in `train.py`):

| Setting | Value |
|---|---|
| Split | Kaggle `train/` folder split 85% train / 15% validation (stratified, seed 42); Kaggle `test/` folder is the held-out test set |
| Optimizer | AdamW, weight decay 1e-4 |
| Learning-rate schedule | Cosine annealing over all epochs |
| Loss | Cross-entropy with inverse-frequency class weights (to handle class imbalance) |
| Batch size | 64 |
| Augmentation (train only) | Random resized crop (scale 0.85–1.0), horizontal flip, rotation ±10°, brightness/contrast jitter |
| Model selection | Checkpoint with the best validation accuracy |

## 4. Evaluate

```bash
python src/evaluate.py --models custom_cnn resnet18
```

This loads `checkpoints/<model>_best.pt`, runs it once on the test set, and writes
`results/<model>/metrics.json`, `confusion_matrix.png`, `top_confusions.csv`,
`correct_examples.png`, `incorrect_examples.png`, and `results/summary.md`.

## Contributions

- **Thuy Van**: all parts of the project (data pipeline, both models, training, evaluation, and report).

## References

- I. Goodfellow et al., "Challenges in Representation Learning: A report on three machine learning contests," ICONIP 2013. (FER-2013 dataset)
- K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," CVPR 2016. (ResNet)
- K. Simonyan, A. Zisserman, "Very Deep Convolutional Networks for Large-Scale Image Recognition," ICLR 2015. (VGG-style blocks)
- PyTorch and torchvision, <https://pytorch.org>. Pretrained ResNet-18 weights from `torchvision.models.ResNet18_Weights.IMAGENET1K_V1`.
