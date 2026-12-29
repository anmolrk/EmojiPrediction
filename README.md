# Emoji Prediction

A CNN trained on facial expression data that classifies a face image into one of three emotion categories — happiness, sadness, or neutral — and maps the result to a corresponding emoji. The model runs in real time through a webcam feed using OpenCV. This project covers the full pipeline from raw pixel data to live inference.

---

## Motivation

Facial expression recognition is a well-studied problem, but most implementations stop at a classification output. The gap this project addresses is the step between a predicted label and something a user can actually see: an emoji that reflects the detected emotion. Beyond the interface, the more interesting engineering problem is building a model that generalises well enough to run on live webcam input when it was trained on a relatively small, acted-expression dataset. The constraints imposed by that gap — low resolution, class imbalance, distribution shift between training data and real-world faces — are the actual problems this project engages with.

---

## How It Works

The model is a Sequential CNN trained on the FER2013 dataset (48×48 grayscale pixel CSVs). The dataset contains 7 emotion classes; 4 were dropped (angry, disgust, fear, surprise) due to severe class imbalance — disgust has roughly 600 samples versus happiness at ~8,989. Retaining only happiness, sadness, and neutral produced a more tractable 3-class problem with ~19,137 training images and a mild 1.5:1 class ratio, preserved across splits via stratified sampling.

**Architecture decisions:**

The CNN uses three conv blocks with doubling filter sizes (64 → 128 → 256), `kernel_size=(5,5)` in the first and third blocks and `(3,3)` in the second. The choice of 5×5 kernels in the first layer is deliberate — at the 48×48 input scale, larger kernels are needed to capture coarse facial structure (mouth width, face boundary) before spatial resolution is reduced. BatchNormalization follows each Conv2D layer to stabilise the internal covariate shift across the wide filter count range. Dropout rates escalate progressively (0.4 on conv blocks → 0.6 on the dense layer) to apply the strongest regularisation at the point of highest parameter density.

The model is compiled with Adam at `lr=0.0001` and categorical cross-entropy loss. `to_categorical` one-hot encodes the labels to match. Two callbacks run during training: `EarlyStopping(patience=7, restore_best_weights=True)` and `ReduceLROnPlateau(factor=0.5, patience=7)`. Both share the same patience, which means the LR reduction and early stop can fire in the same epoch — staggering the values (e.g., 5 and 10) would allow LR reduction to act before stopping is triggered.

**Why not a pretrained backbone:** FER2013 images are grayscale at 48×48. ImageNet-pretrained models (ResNet, EfficientNet) expect 3-channel RGB input at higher resolution. Adapting the first layer is possible but the low-level ImageNet features (colour gradients, natural textures) do not transfer meaningfully to monochrome 48×48 face patches. Training from scratch on FER2013 avoids this domain mismatch.

**Model Architecture**

The diagram below shows the full layer stack with input/output dimensions at each stage. The spatial resolution shrinks from 48×48 → 20×20 → 8×8 → 1×1 through three MaxPooling steps, while the filter depth grows 1 → 64 → 128 → 256, converging to a 256-dimensional feature vector before the final 3-class softmax.

<img src="https://github.com/anmolrk/EmojiPrediction/blob/main/PPT%20PIC/ML_project/Slide6.JPG">

---

## Project Structure

```
EmojiPrediction/
├── data_process_model.ipynb # Full training pipeline: data loading, preprocessing, model definition, training, evaluation
├── project_em_predict.py # Real-time inference: webcam capture, face detection, emoji display via tkinter
├── final_trained_model.h5 # Saved model weights
├── requirements.txt # Python dependencies
├── images_f/ # Sample test images used in the notebook
├── Alternate_Models/ # Earlier model checkpoints with different class configs and architectures
└── PPT PIC/ # Presentation slides from the original project submission
```

---

## Setup and Installation

**Python version:** 3.8 (trained with TensorFlow 2.7 on GPU)

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**To run the notebook** (training and evaluation):
```bash
jupyter notebook data_process_model.ipynb
```
Note: `fer2013.csv` is required but not included in the repository due to file size. Download it from [Kaggle](https://www.kaggle.com/gauravsharma99/facial-emotion-recognition/data) and place it in the project root.

**To run real-time prediction:**
```bash
python project_em_predict.py
```
Press `SPACE` to capture a frame and run prediction. Press `ESC` to exit.

A webcam is required. The script will open a window showing the live feed.

---

## Results

- **Test accuracy:** 76.49% (model.evaluate on the test split with the best weights restored; the same split was used for validation, see Limitations)
- **Validation accuracy at the last epoch:** 75.46%
- **Training accuracy at final epoch:** ~89.98%
- **Training stopped at:** epoch 37 (best weights from epoch 30 restored)
- **Test set size:** 2,127 images (10% stratified split)

Per-class correct predictions on the test set:
- Happiness (class 0): 779 correct
- Sadness (class 1): 388 correct
- Neutral (class 2): 460 correct

The ~14 percentage point gap between training and validation accuracy indicates overfitting. The model generalises reasonably for happiness but performs weaker on sadness, which is also the class with the fewest training examples.

**Training Curves**

Validation loss plateaus around epoch 15 while training loss continues to fall — the classic signature of overfitting in the absence of data augmentation. `EarlyStopping` halts training at epoch 37 and restores weights from epoch 30.

<img src="https://github.com/anmolrk/EmojiPrediction/blob/main/PPT%20PIC/ML_project/Slide8.JPG">

**Confusion Matrix**

Rows are true labels, columns are predicted labels (0 = Happiness, 1 = Sadness, 2 = Neutral). The highest off-diagonal count is sadness predicted as neutral (168 samples), consistent with the resolution constraint — subtle sadness cues are only a few pixels wide at 48×48.

<img src="https://github.com/anmolrk/EmojiPrediction/blob/main/PPT%20PIC/ML_project/Slide9.JPG">

---

## Known Issue: Inference Pipeline Mismatch

The training notebook preprocesses every image as a pre-cropped 48×48 face patch. The inference script (`project_em_predict.py`) captures the full webcam frame and passes it directly to `load_and_prepare_image`, which resizes the entire frame — background, shoulders, and all — down to 48×48 before prediction. There is no face detection or ROI crop in the inference path.

This means the model never actually receives a face at inference time. It receives a thumbnail of the entire scene. The reported 76.49% test accuracy was computed on correctly cropped face patches; that number does not apply to the current inference script. This is the primary reason live demo results are noticeably weaker than training metrics suggest.

The fix is a single `detectMultiScale` call before prediction: crop the detected face ROI, resize to 48×48, then predict. Without it, accuracy metrics and live behaviour measure different things entirely.

---

## Limitations

- **Test set is not fully held out.** `EarlyStopping` and `ReduceLROnPlateau` both monitor `val_accuracy` on the same split used for final evaluation. Training decisions (when to stop, when to reduce LR) were influenced by this split throughout training. The reported 76.49% is an optimistic estimate; a proper three-way split or cross-validation is required for a valid generalisation estimate.
- **FER2013 has significant label noise.** The dataset was collected via web scraping and crowd-sourcing with estimated ~20% label noise. The model is fitting a noisy proxy for emotion — the practical ceiling on valid accuracy is lower than the dataset split implies.
- **Sadness/neutral confusion is the dominant failure mode.** At 48×48 grayscale, the discriminating features between sadness and neutral — subtle lip depression, slightly lowered brow — are only a few pixels wide. The confusion matrix confirms sadness (recall ~64%) as the weakest class, not because of class imbalance alone but because of the resolution constraint.
- **No confidence thresholding.** The model always produces a prediction regardless of softmax entropy. A blank wall, a sideways face, or a picture of a dog all receive a happy/sad/neutral label silently.
- **No data augmentation.** The ~14 percentage point gap between training accuracy (89.98%) and validation accuracy (75.46%) is directly attributable to the absence of augmentation. Horizontal flips and brightness jitter would double effective dataset size and directly address the lighting variation in real webcam environments.

---

## What I Would Do Differently

**Fix the inference pipeline first.** Adding the missing face detection step before model prediction is the highest-priority change — it closes the gap between what the accuracy metric measures and what the live script actually does. No model improvement matters until the preprocessing at inference matches the preprocessing at training.

**Three-way split.** Separate the validation set used by callbacks from the test set used for final evaluation. The current setup uses one split for both. This is a methodological error that cannot be corrected post-hoc without retraining.

**Add data augmentation.** The ~14pp train/val gap traces directly to overfitting on static training images. `RandomFlip('horizontal')`, `RandomBrightness(0.2)`, and `RandomRotation(0.1)` as preprocessing layers inside the model would reduce this gap without changing any other architectural decision. Horizontal flip is particularly cheap — it doubles effective dataset size with a single line of code.

**Stagger callback patience.** With both `EarlyStopping` and `ReduceLROnPlateau` set to `patience=7`, both can fire in the same epoch, preventing LR reduction from having any effect before training stops. Setting `ReduceLROnPlateau(patience=4)` and `EarlyStopping(patience=9)` ensures LR reduction acts first.

**Add a confidence gate.** Only display an emoji when `max(softmax_output) > 0.60`. Below this threshold, display a neutral indicator or nothing. This makes uncertainty visible to the user instead of emitting a silent wrong prediction.

---

## References

- **Dataset:** FER2013 — [Kaggle / Gaurav Sharma](https://www.kaggle.com/gauravsharma99/facial-emotion-recognition/data)
- **Base architecture reference:** [Kaggle notebook by gauravsharma99](https://www.kaggle.com/gauravsharma99/facial-emotion-recognition) — adapted with modifications
- **CNN layer visualisation:** [CNN Explainer, Polo Club of Data Science](https://poloclub.github.io/cnn-explainer/)
- **TensorFlow / Keras:** Abadi et al., TensorFlow: Large-Scale Machine Learning on Heterogeneous Systems, 2015
- **OpenCV:** Bradski, G. (2000). The OpenCV Library. Dr. Dobb's Journal of Software Tools