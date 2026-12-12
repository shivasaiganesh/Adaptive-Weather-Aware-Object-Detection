# Adaptive Weather-Aware Object Detection

A weather-aware visual enhancement and object detection pipeline that pairs a custom CNN weather classifier (**WeatherNet**), **Mamdani fuzzy channel attention**, **Grad-CAM spatial attention**, confidence-conditioned adaptive fusion, and **Ultralytics YOLO** detectors (`YOLOv8n`, `YOLO11n`, `YOLO11s`, `YOLO11m`) to analyze traffic scenes under adverse weather conditions.

---

## Repository Contents

| Notebook | Stage | Description |
| :--- | :--- | :--- |
| [`my-project (WeatherNet).ipynb`](./my-project%20(WeatherNet).ipynb) | Weather Classification | Trains custom `WeatherNet` (`7,887,906` parameters) on combined **BDD100K** + **ACDC** weather imagery (`17,872` images across 6 weather classes) for `10` epochs. |
| [`my-project(YOLO Models Training).ipynb`](./my-project(YOLO%20Models%20Training).ipynb) | Object Detection Training | Converts BDD100K JSON bounding boxes into 10-class YOLO format (`1,154` train / `10,000` val images) and trains/benchmarks `YOLOv8n`, `YOLO11n`, `YOLO11s`, and `YOLO11m` for `30` epochs at `640px`. |
| [`my-project (main).ipynb`](./my-project%20(main).ipynb) | End-to-End Adaptive Inference & Evaluation | Integrates `WeatherNet`, Mamdani fuzzy channel attention, Grad-CAM spatial attention, confidence-gated adaptive feature fusion (`get_fusion_weights`), RGB enhancement (`0.70 * original + 0.30 * feature_rgb`), and multi-YOLO evaluation on **ACDC** and **DAWN**. |

---

## Pipeline Architecture

```text
Input Image (224x224)
   │
   ▼
WeatherNet Classifier (Stem + 4 Residual-SE FeatureBlocks, 7.89M params)
   ├──► Predicted Weather Class + Confidence
   ├──► Normal vs. Adverse Weather Routing
   │
   ├──► Branch 1: Mamdani Fuzzy Channel Attention (512x14x14 layer4 stats)
   │        • Computes normalized per-channel mean, std, max
   │        • Triangular membership (low / medium / high) + 3 Mamdani rules
   │        • Produces channel-reweighted `enhanced_feature`
   │
   └──► Branch 2: Grad-CAM Spatial Attention (layer4 activations & gradients)
            • Bilinearly interpolated to 14x14 `heatmap_feature`
                     │
                     ▼
        Confidence-Gated Adaptive Fusion (`get_fusion_weights`)
            • Confidence clamped to [0.50, 1.00]
            • Higher Grad-CAM spatial weight under adverse weather
                     │
                     ▼
        RGB Reconstruction (0.70 * original + 0.30 * fused_feature_rgb)
                     │
                     ▼
        YOLO Object Detector (YOLOv8n / YOLO11n / YOLO11s / YOLO11m)
```

### WeatherNet Architecture
- **Stem**: `ConvBlock(3 -> 32)`
- **Backbone**: 4 `FeatureBlock` stages (`32 -> 64 -> 128 -> 256 -> 512`), each combining a stride-2 `ConvBlock`, a `ResidualBlock`, and a Squeeze-and-Excitation `SEBlock(reduction=16)`
- **Head**: `AdaptiveAvgPool2d(1)` -> `Dropout(0.30)` -> `Linear(512, 6)`

### Adaptive Fusion Weights (`get_fusion_weights`)
Confidence $c$ is clamped to $[0.50, 1.00]$, with `heatmap_weight` $w_h$ increasing for severe weather and `fuzzy_weight` $= 1 - w_h$:
- `clear`: $w_h = 0.10 \cdot c$
- `rainy`: $w_h = 0.45 + 0.40 \cdot c$
- `foggy`: $w_h = 0.50 + 0.40 \cdot c$
- `snowy`: $w_h = 0.55 + 0.35 \cdot c$
- `night`: $w_h = 0.60 + 0.35 \cdot c$ (capped at `0.95`)

---

## Datasets

| Dataset | Usage | Breakdown Observed in Notebooks |
| :--- | :--- | :--- |
| **BDD100K** | `WeatherNet` training & YOLO object detection training/validation | `9,860` weather-labeled images (`WeatherNet.ipynb`); `1,154` train images (`21,061` boxes) / `10,000` val images (`185,526` boxes) across 10 object classes (`YOLO Models Training.ipynb`). |
| **ACDC** | `WeatherNet` training & adverse-weather routing evaluation | `8,012` images combined into the `17,872`-image `WeatherNet` split (`14,297` train / `3,575` val stratified 80/20); routed `5,690` adverse (`71.0%`) vs. `2,322` normal (`29.0%`) in `main.ipynb`. |
| **DAWN** | Adverse-weather object detection benchmarking | `1,027` images across `Fog` (`300`), `Rain` (`200`), `Sand` (`323`), and `Snow` (`204`). |

---

## Experimental Results (Tesla T4)

### 1. WeatherNet Classification (`my-project (WeatherNet).ipynb`)
Trained for `10` epochs at `224x224` with `AdamW(lr=1e-4, weight_decay=1e-4)` and `ReduceLROnPlateau` on `14,297` train / `3,575` validation images:
- **Best Validation Accuracy**: **`79.55%`** (Epoch 8)
- **Final Validation Report (`3,575` images)**: `79%` overall accuracy, `0.78` weighted F1
  - Per-class F1: `foggy` (`0.94`), `clear` (`0.88`), `rainy` (`0.73`), `snowy` (`0.65`), `overcast` (`0.56`), `partly cloudy` (`0.43`)

### 2. YOLO Baseline Training on BDD100K (`30` epochs, `640px`, Tesla T4)
| Model | Params | Size (MB) | mAP@50 | mAP@50-95 | Precision | Recall | F1 | Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLOv8n` | `3.14M` | `6.18` | `0.2712` | `0.1413` | `0.4934` | `0.2835` | `0.3601` | **`115.81 FPS`** (`8.63 ms`) |
| `YOLO11n` | `2.61M` | `5.23` | `0.2682` | `0.1368` | `0.3872` | `0.2924` | `0.3332` | `89.52 FPS` (`11.17 ms`) |
| `YOLO11s` | `9.43M` | `18.27` | `0.3313` | `0.1724` | `0.4524` | `0.3347` | `0.3848` | `89.72 FPS` (`11.15 ms`) |
| **`YOLO11m`** | `20.06M` | `38.63` | **`0.3640`** | **`0.1870`** | **`0.5796`** | **`0.3570`** | **`0.4418`** | `44.96 FPS` (`22.24 ms`) |

### 3. DAWN Adverse-Weather Evaluation (`1,027` images in `my-project (main).ipynb`)
- **YOLO Model Throughput & Average Detections on Enhanced DAWN Images**:
  - `YOLOv8n`: `4.28` avg objects/image (`16.93 FPS`)
  - `YOLO11n`: `4.71` avg objects/image (`16.51 FPS`)
  - `YOLO11s`: `5.72` avg objects/image (`16.28 FPS`, max `40`)
  - `YOLO11m`: **`5.76`** avg objects/image (`13.94 FPS`)
- **`YOLO11m` Quantitative Evaluation (`IoU >= 0.5`, remapped DAWN ground truth)**:
  - `TP = 3,793` | `FP = 1,276` | `FN = 4,053`
  - **Precision**: `0.7483` | **Recall**: `0.4834` | **F1**: `0.5874`

---

## Known Notes & Limitations Observed in the Notebooks

- **Label-Index Mismatch (`WeatherNet.ipynb` vs. `main.ipynb`)**: `WeatherNet` was trained with `{'clear': 0, 'partly cloudy': 1, 'overcast': 2, 'foggy': 3, 'rainy': 4, 'snowy': 5}`, whereas `CLASS_NAMES` in `main.ipynb` uses `['clear', 'rainy', 'snowy', 'foggy', 'night', 'dust']`. Aligning those indices would resolve the low raw cross-label accuracy reported in `main.ipynb` (`24.35%` on ACDC and `23.66%` on DAWN).
- **Enhancement Blending Ablation**: Direct RGB alpha blending (`0.70 * original + 0.30 * feature_rgb`) of channel-mean Grad-CAM/fuzzy feature maps lowered raw detection counts on DAWN compared to unmodified images (`YOLO11n`: `4,980` original vs. `4,207` enhanced detections; `YOLO11m`: `5.8793` original vs. `4.0964` enhanced avg detections/image).
- **YOLO Class-Order Note**: Check the class list in `dataset.yaml` vs. `CLASSES` inside [`my-project(YOLO Models Training).ipynb`](./my-project(YOLO%20Models%20Training).ipynb) before reusing trained weights across external benchmarks.
- **Notebook Execution**: Built for Kaggle (`/kaggle/input/`) with GPU acceleration; note that the final two cells of `main.ipynb` reference `comparison_df` / `weather_summary` variables from an earlier session state.
