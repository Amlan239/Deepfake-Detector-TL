# Deepfake Detector: MTCNN face crops + fine-tuned Vision Transformer

**Author:** Amlan Aryan · branch `feature/25117024-AmlanAryan`

This branch contains my image-level deepfake detector: every image goes through face detection (MTCNN), the face is cropped, and a pretrained Vision Transformer (ViT-B/16) fine-tuned on those crops predicts **Real** or **Fake**.

## Results so far

| | Run 1 (Colab) | Run 2 (Kaggle) |
|---|---|---|
| **Test accuracy** | 0.777 | **0.947** |
| **Test ROC-AUC** | 0.872 | **0.994** |
| Real faces called Fake (false alarms) | 1,633 / 4,909 | 484 / 4,909 |
| Fakes missed | 622 / 5,215 | 58 / 5,215 |
| Best validation accuracy / AUC | 0.889 / 0.956 | 0.989 / 0.999 |

The test set was used only once per final model, with the checkpoint chosen by validation AUC.

## Dataset

[Deepfake and Real Images](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images) (Kaggle), 256x256 JPEGs, already split into Train / Validation / Test. The dataset is **not** included in this repository.

| Split | Real | Fake | Faces kept after MTCNN |
|---|---|---|---|
| Train | 70,001 | 70,001 | 138,623 (1.0% had no face) |
| Validation | 19,787 | 19,641 | 38,473 (2.4% had no face) |
| Test | 5,413 | 5,492 | 10,124 (7.2% had no face) |

Labels follow `torchvision.datasets.ImageFolder` order: **Fake = 0, Real = 1**.

## Pipeline

1. **Face detection and cropping** (`facenet-pytorch` MTCNN, run once offline)
   - detect all faces, keep detections with confidence > 0.9;
   - keep the face **closest to the image centre** (the default MTCNN crop sometimes picked a person at the edge and stretched the crop);
   - cut a **square** box around it with a 30% margin, then resize to 224x224, so faces are never stretched;
   - images with no face (3,115 of 190,335, 1.6%) are skipped.
2. **Model:** `timm` `vit_base_patch16_224.augreg2_in21k_ft_in1k` (ImageNet-21k pretrained, ImageNet-1k fine-tuned), new 2-class head, all layers fine-tuned. Normalisation (mean/std 0.5) is taken from the model's own timm config.
3. **Training:** cross-entropy loss, mixed precision (fp16 autocast + GradScaler) on a Tesla T4, batch size 64, OneCycleLR (5% warm-up, then cosine decay). The best epoch is selected by **validation AUC**.
4. **Evaluation:** accuracy, ROC-AUC on P(real), per-class precision/recall, confusion matrix.

## Experiments

### Run 1 (Colab): baseline
- 5 epochs, learning rate 3e-5, `torch.optim.Adam` with `weight_decay=0.05`
- augmentation: `RandomResizedCrop(224, scale=(0.8, 1.0))` + horizontal flip
- Validation looked fine (acc 0.889), but **test accuracy dropped to 0.777**. Most errors were real faces called fake.

**Why the gap?** MTCNN found no face in 7.2% of test images vs 1.0% of training images. Looking at the misclassified real test faces showed they are heavily **degraded**: colour noise, pixelation, blur, compression and odd colours. The clean training faces never showed the model that real photos can look like that.

### Run 2 (Kaggle): robustness augmentation + longer training
- 10 epochs, learning rate 5e-5, `torch.optim.AdamW` (decoupled weight decay 0.05)
- augmentation (torchvision v2), each applied to only part of the images, so most stay clean:
  colour jitter (p=0.2), grayscale (p=0.05), Gaussian blur (p=0.2), pixelation by down/up-sampling (p=0.2), JPEG compression with quality 20-90 (p=0.2), Gaussian noise (p=0.2)
- validation and test use no augmentation

| Epoch | Train loss | Val acc | Val AUC |
|---|---|---|---|
| 1 | 0.1566 | 0.9682 | 0.9966 |
| 2 | 0.0850 | 0.9731 | 0.9964 |
| 3 | 0.0752 | 0.9792 | 0.9974 |
| 4 | 0.0639 | 0.9784 | 0.9976 |
| 5 | 0.0544 | 0.9849 | 0.9984 |
| 6 | 0.0441 | 0.9857 | 0.9987 |
| 7 | 0.0346 | 0.9877 | 0.9987 |
| 8 | 0.0257 | 0.9889 | 0.9987 (best, used for test) |
| 9 | 0.0195 | 0.9888 | 0.9987 |
| 10 | 0.0165 | 0.9892 | 0.9987 |

**Run 2 test results**

| | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Fake | 0.9142 | 0.9889 | 0.9501 | 5,215 |
| Real | 0.9871 | 0.9014 | 0.9423 | 4,909 |
| **Accuracy** | | | **0.9465** | 10,124 |

Confusion matrix (rows = true class, columns = predicted): Fake → [5157 Fake, 58 Real], Real → [484 Fake, 4425 Real].

![Run 2 confusion matrix](results/confusion_matrix_run2.png)

### Notes on honesty and limitations
- Run 2 changed several things at once (optimizer Adam → AdamW, augmentation, more epochs, higher learning rate), so the improvement cannot be credited to the augmentation alone.
- The augmentation types were chosen **after** inspecting run 1's test errors. No test image was used for training, but this is still a design decision informed by the test set, so the run 2 test score may be slightly optimistic.
- The remaining weakness is the same kind of error: **real faces called fake** (Real recall 0.90 vs Fake recall 0.99), mostly on degraded real photos.

## Repository structure

```
notebooks/
  01_colab_vit_run1.ipynb      # Colab: data download, MTCNN crop experiments, ViT run 1, test, error analysis
  02_kaggle_face_crop.ipynb    # Kaggle: MTCNN face cropping of the full dataset (saved as notebook output)
  03_kaggle_vit_run2.ipynb     # Kaggle: ViT run 2 (robustness augmentation, 10 epochs) + test
results/
  confusion_matrix_run2.png
requirements.txt
```

Model weights (`*.pt`, ~330 MB) and data are excluded by `.gitignore`. The trained run 2 weights are kept as the output of the Kaggle training notebook.

## How to reproduce (Kaggle, GPU T4)

1. Run `02_kaggle_face_crop.ipynb` with the Kaggle dataset attached (about 5 hours on one T4, since MTCNN processes images one by one). Its output (the `Faces/` crops) becomes `_output_.zip`.
2. In a new notebook, attach that notebook's output as input, enable GPU T4 and internet, and run `03_kaggle_vit_run2.ipynb` (it unzips the crops to `/tmp/crops`; about 3.8 hours for 10 epochs).

```bash
pip install -r requirements.txt
pip install facenet-pytorch --no-deps   # --no-deps: otherwise it downgrades PyTorch
```

With PyTorch >= 2.6, set `os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"` before creating `MTCNN`, because facenet-pytorch stores its weights in an older format.

Tested with torch 2.11, torchvision 0.26, timm 1.0.30 (Kaggle), Python 3.13.

## Next steps
- Compare with **EfficientNet-B0** and **ResNet-50** using the same crops, augmentation and schedule.
- Inference on a single uploaded photo: MTCNN crop (same `crop_face` settings) → same eval transform → model, with a Real/Fake score for every detected face.
- Short-video support: sample frames, detect and classify faces per frame, aggregate scores.
- Streamlit / Gradio web app and deployment (Hugging Face Spaces or Streamlit Cloud), plus a demo video.
