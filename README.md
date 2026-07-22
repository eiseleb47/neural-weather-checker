# Weather Classification from Webcam Images

Focus project for the Data Science course, SS2026 (Universität Wien).

Classifies weather conditions from a fixed-position webcam at Vienna International Airport (LOWW) using a custom 2D CNN trained in TensorFlow/Keras.

## Task

Given a single webcam frame, predict one of eight weather classes:

| Class | Description |
|---|---|
| `clear` | No clouds |
| `partly_cloudy` | Some clouds |
| `cloudy` | Mostly cloudy |
| `overcast` | Fully overcast |
| `fog` | Fog or mist |
| `rain` | Precipitation |
| `snow` | Snow |
| `thunderstorm` | Thunderstorm |

The dataset is heavily imbalanced — `clear` accounts for ~68% of samples while `thunderstorm` has only 12 examples. The training pipeline addresses this with a stratified 70/15/15 split and sqrt-softened class weights.

## Data

Images and labels are assembled by `get_images.py`, which:

1. Downloads hourly webcam frames from foto-webcam.eu (Vienna/LOWW camera).
2. Loads METAR observations from `LOWW.csv` (downloaded from the Iowa Environmental Mesonet).
3. Matches each image to the nearest METAR report and maps sky condition codes to the eight-class vocabulary above.
4. Writes `data/labels.csv` (columns: `image_path`, `utc_time`, `label`).

The current dataset covers 4 093 labeled images at native 1080×1920 resolution. The plan is to add roughly one more year of data and pull supplementary labeled images from a second source to boost rare classes.

```
LOWW.csv           # METAR observations used for training/validation
LOWW_test.csv      # METAR observations for a held-out time period
data/labels.csv    # assembled labels (image_path, utc_time, label)
data/images/       # raw JPEG frames — not tracked in git (regenerate with get_images.py)
```

## Model

`build_cnn_2d` in `weather_modeling.ipynb`:

- Input shape `(None, None, 3)` — fully convolutional, so the same weights work at any resolution.
- Strided stem (stride-2 Conv2D) → three conv-conv-pool blocks (64→128→256 filters) → one 512-filter conv → `GlobalAveragePooling2D` → Dense(128) + Dropout(0.3) → softmax over 8 classes.
- BatchNorm after every conv (without it the loss collapses to ln(8)).
- Light augmentation at training time only: horizontal flip + 10% random zoom. Brightness/contrast jitter is deliberately skipped because luminance carries class signal.
- ~2.4 M trainable parameters.

## Training

```python
optimizer = Adam(lr=1e-3)
loss      = sparse_categorical_crossentropy
callbacks = EarlyStopping(patience=10) + ReduceLROnPlateau(factor=0.5, patience=4) + ModelCheckpoint
epochs    = 50 (early stop fires around epoch 38)
```

Best validation accuracy reached ~79% (val_loss ≈ 0.70). The trained model is saved to `best_weather_cnn.keras` (not tracked in git; too large — share via cloud storage or use git-lfs).

## Transfer-learning model (second approach)

`weather_modeling_transfer.ipynb` builds a second classifier via transfer learning, to compare against the from-scratch CNN.

- **Backbone:** ImageNet-pretrained EfficientNetV2-B0 (`include_top=False`), used as a fixed feature extractor. A small head (`Dropout → Dense(8, softmax)`) maps its 1280-d embedding to the 8 classes.
- **Same everything else** as the from-scratch model — `data/labels.csv`, the stratified split with `random_state=42` (so the *test* set is identical), class weights, and `IMG_H, IMG_W = 135, 240` — so the only variable is scratch-vs-transfer.
- **Preprocessing differs:** EfficientNetV2 normalizes internally, so images are fed raw `[0, 255]` (no `/255`).
- **Phase 1** freezes the backbone and precomputes each image's embedding once (cached to `data/*.npz`), then trains the head on the cached vectors — fast on CPU. **Phase 2** unfreezes the top backbone block(s) (BatchNorm kept frozen) and fine-tunes end-to-end at `lr=1e-5` with light augmentation.
- Saved to `best_weather_transfer.keras`, with `Resizing` + normalization baked in, so it accepts a raw decoded frame at any resolution. Both models are scored against METAR in `compare_evaluation.ipynb` and logged live by `log_comparison.py`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install tensorflow pandas scikit-learn pillow requests astral matplotlib
```

**GPU note:** the machine has an AMD Radeon RX 9070 XT (RDNA4, gfx1201) with ROCm 7.2.4. The standard `tensorflow` PyPI wheel is a CUDA build and will not see the GPU (`cuInit` error). To use the GPU, install `tensorflow-rocm` instead.

## Files

| File | Purpose |
|---|---|
| `weather_modeling.ipynb` | Data loading, from-scratch CNN definition, training, evaluation |
| `weather_modeling_transfer.ipynb` | Transfer-learning model (EfficientNetV2-B0): frozen-backbone embeddings + fine-tuning |
| `get_images.py` | Scraper: downloads webcam frames and merges with METAR data |
| `LOWW.csv` | METAR observations (training period) |
| `LOWW_test.csv` | METAR observations (test period) |
| `data/labels.csv` | Assembled image labels |
