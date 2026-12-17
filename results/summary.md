| Model | Params | Best val acc | Test accuracy | Test macro-F1 | Train time (min) |
|---|---|---|---|---|---|
| Custom CNN | 4,819,271 | 0.5788 | 0.5800 | 0.5320 | 14.4 |
| ResNet-18 (transfer learning) | 11,180,103 | 0.6696 | 0.6715 | 0.6588 | 11.1 |

Per-class F1 on the test set:

| Class | Custom CNN | ResNet-18 (transfer learning) |
|---|---|---|
| angry | 0.4091 | 0.5895 |
| disgust | 0.4734 | 0.6701 |
| fear | 0.2398 | 0.5169 |
| happy | 0.8382 | 0.8614 |
| neutral | 0.5739 | 0.6337 |
| sad | 0.4429 | 0.5371 |
| surprise | 0.7469 | 0.8031 |
