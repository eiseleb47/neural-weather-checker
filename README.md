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
| `weather_modeling.ipynb` | Data loading, model definition, training, evaluation |
| `get_images.py` | Scraper: downloads webcam frames and merges with METAR data |
| `LOWW.csv` | METAR observations (training period) |
| `LOWW_test.csv` | METAR observations (test period) |
| `data/labels.csv` | Assembled image labels |
