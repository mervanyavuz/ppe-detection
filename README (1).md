# Construction PPE Object Detection — Fine-Tuned YOLO11n + Streamlit

Lab Assignment 2 · **Mervan Yavuz (55961)**

A pretrained **YOLO11 Nano** model (COCO, 80 classes) was fine-tuned on the **Ultralytics Construction-PPE**
dataset to detect workers, their personal protective equipment and missing equipment. The fine-tuned weights
(`best.pt`) are served through a **Streamlit** web application.

**Live app:** https://ppe-mervan.streamlit.app/

## Repository contents

| File | Description |
|---|---|
| `YOLO_PPE_Lab.ipynb` | Dataset exploration, baseline (pretrained) predictions, fine-tuning, evaluation, comparison |
| `app.py` | Streamlit application (upload → original image → detections with boxes, labels, confidences → object count → download) |
| `best.pt` | Fine-tuned YOLO11n weights (~5 MB) used by the app |
| `requirements.txt` | Python dependencies (CPU-only PyTorch) |
| `packages.txt` | System libraries required by OpenCV on Streamlit Community Cloud |
| `*.png`, `results.json`, `per_class_metrics.csv` | Training curves, confusion matrix, evaluation results |

## Dataset

- **Source:** Ultralytics Construction-PPE — https://docs.ultralytics.com/datasets/detect/construction-ppe/
- **Licence:** Creative Commons Attribution 4.0 (CC BY 4.0)
- 1,000 images, 12 classes, 14,863 bounding boxes, YOLO format
  (`class x_center y_center width height`, normalized).
- Classes: helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift, no_vest
- The downloaded release has train (800) and val (200) only. A **held-out test set of 100 images** was moved
  out of train before training → **train 700 / val 200 / test 100**. Test images were not used for training or
  model selection.

## Model and training

- **Pretrained model:** `yolo11n.pt` (Ultralytics YOLO11, COCO) — https://docs.ultralytics.com/models/yolo11/ ·
  https://github.com/ultralytics/ultralytics
- **Fine-tuning:** epochs 30 · image size 640 · batch 16 · optimizer `auto` · default augmentation · seed 42 ·
  Google Colab Tesla T4 GPU, 11.4 min training. Best epoch selected on validation mAP → `best.pt`.

## Results (held-out test set, 100 images)

| Metric | Value |
|---|---|
| Precision | 0.888 |
| Recall | 0.709 |
| F1-score | 0.788 |
| mAP@0.5 | 0.774 |
| mAP@0.5:0.95 | 0.556 |
| Inference time / image | 12.2 ms (Colab Tesla T4, batch 1) |

Baseline vs fine-tuned (shared class *Person*, IoU ≥ 0.5): pretrained F1 0.921 → fine-tuned F1 0.950 (recall 0.872 → 0.946);
the pretrained COCO model cannot detect any PPE class.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment (Streamlit Community Cloud)

1. Push this repository to GitHub (public).
2. Sign in at https://share.streamlit.io with GitHub → **Create app** → choose this repo, branch `main`,
   main file `app.py` → **Deploy**.
3. The app reads `best.pt` from the repository (5 MB, no secrets needed).

## Acknowledgements and licences

- Construction-PPE dataset — Ultralytics, CC BY 4.0
- YOLO11 model and Ultralytics library — AGPL-3.0 (https://ultralytics.com/license)
- PyTorch, OpenCV, Streamlit, pandas, Pillow
