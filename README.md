# Music Genre Classification with a CNN Built from Scratch

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![librosa](https://img.shields.io/badge/librosa-0.10-4B8BBE)
![Gradio](https://img.shields.io/badge/Gradio-demo-F97316)

A convolutional neural network that predicts a song's genre from audio alone. Audio is turned into log-mel spectrograms, classified in 3-second segments, and the segment probabilities are averaged into one prediction per track. The network was designed and trained from scratch, with no pretrained weights, and comes with a web demo that shows what the model looks at.

<p align="center">
  <img src="assets/gradcam.png" width="95%" alt="Grad-CAM heatmap on a classical music segment">
</p>
<p align="center"><em>Left: the 3-second log-mel spectrogram the model receives. Right: Grad-CAM, showing the regions that drove the "classical" prediction.</em></p>

## Highlights

- **85.0% ± 2.9** track accuracy on GTZAN (10 genres, 5-fold cross-validation)
- **80.0%** on FMA small with 4 genres and an artist-separated test split
- **1.3M-parameter** CNN trained from scratch, running on a CPU in a few seconds per track
- **38 training runs** compared with McNemar's test and confidence intervals, not single-split numbers
- **Interactive demo** with Grad-CAM, feature maps and per-segment votes

## Results

| Dataset | Genres | Evaluation | Track accuracy | Chance level |
| --- | --- | --- | --- | --- |
| GTZAN | 10 | 5-fold cross-validation | **85.0% ± 2.9** | 10% |
| FMA small | 4 | Official artist-separated test split | **80.0%** | 25% |
| FMA small | 8 | Official artist-separated test split | **52–56%** | 12.5% |

Changing the method moved results by a few points; changing the dataset moved them by about 30. The data and its labels mattered far more than the architecture.

<p align="center">
  <img src="outputs/gtzan/confusion_matrix_track_test.png" width="32%" alt="GTZAN confusion matrix">
  <img src="outputs/fma_4sinif/confusion_matrix_track_test.png" width="32%" alt="FMA 4-genre confusion matrix">
  <img src="outputs/fma_8sinif/confusion_matrix_track_test.png" width="32%" alt="FMA 8-genre confusion matrix">
</p>
<p align="center"><em>Track-level confusion matrices on the test sets: GTZAN (10 genres), FMA small (4 genres) and FMA small (8 genres).</em></p>

## How it works

```
Audio (30 s, 22,050 Hz, mono)
  → 10 segments of 3 s
  → log-mel spectrogram (128 mel bands × 130 frames)
  → GenreCNN (one prediction per segment)
  → average of the segment probabilities
  → track-level genre
```

Spectrograms are computed with `librosa` using a 93 ms window and a 23 ms hop, then converted to decibels. Averaging over 10 segments smooths out individual mistakes: on the GTZAN test split it lifts accuracy from 79.3% per segment to 83.0% per track.

<p align="center">
  <img src="assets/spectrogram.png" width="95%" alt="Log-mel spectrogram of a 30-second track split into 3-second segments">
</p>
<p align="center"><em>A 30-second track as the model sees it. Vertical lines mark the 3-second segments that are classified separately.</em></p>

## Architecture: GenreCNN

| Stage | Output size | Filters |
| --- | --- | --- |
| Input | 1 × 128 × 130 | — |
| Block 1 | 64 × 65 | 32 |
| Block 2 | 32 × 32 | 64 |
| Block 3 | 16 × 16 | 128 |
| Block 4 | 8 × 8 | 256 |
| Global pooling (average + max) | 512 | — |
| Classifier | 512 → 256 → number of genres | — |

Each block is `[Conv 3×3 → BatchNorm → ReLU] × 2 → MaxPool 2×2 → Dropout`, with dropout rising from 0.05 in block 1 to 0.20 in block 4. Each block halves the spatial size and doubles the number of filters, so early blocks capture fine detail such as individual onsets and harmonics, while later blocks capture broader patterns across the whole segment.

<p align="center">
  <img src="assets/feature_maps.png" width="95%" alt="Feature maps from the four convolutional blocks">
</p>
<p align="center"><em>Convolutional feature maps before pooling, one row per block. Block 1 keeps sharp harmonic lines; block 4 responds to coarse regions of the spectrogram.</em></p>

## Training setup

| Setting | Value |
| --- | --- |
| Loss | Cross-entropy with label smoothing 0.1 |
| Optimizer | AdamW, learning rate 1e-3, weight decay 1e-4 |
| Learning-rate schedule | Halved after 3 epochs without validation improvement |
| Batch size | 64 (128 on Apple M1) |
| Early stopping | Patience of 10 epochs; best validation checkpoint kept |
| Augmentation | SpecAugment: 2 frequency masks and 2 time masks |
| Hardware | CPU, Apple M1 and AMD GPU |

<p align="center">
  <img src="outputs/gtzan/training_curves.png" width="80%" alt="GTZAN training curves">
</p>
<p align="center"><em>Accuracy and loss for the GTZAN model. Validation accuracy keeps rising, with no sign of overfitting.</em></p>

## Evaluation protocol

- **Track-level splits:** all segments of a song stay in the same split, so no song leaks between training and test.
- **Artist-separated splits on FMA:** the official FMA split keeps each artist in a single split.
- **Cross-validation on GTZAN:** a single 100-track test split moves results by several points, so the headline GTZAN number is the mean of 5 folds covering all 999 tracks.
- **Test set used only for reporting:** model and epoch selection used the validation set only.
- **Success thresholds fixed in advance:** each new idea had a written threshold before it was tried.
- **Statistical testing:** McNemar's test and 95% confidence intervals compare models on the same test tracks.

## Key findings

- **Mixup did not help.** It looked like +2 points on a single split, but 5-fold cross-validation showed no difference (McNemar p = 1.00).
- **Longer context did not help.** 6-second inputs (81.1%) and 6-second inputs with a GRU layer (82.8%) both scored below the 3-second baseline (85.0%).
- **The 8-genre FMA task hits a data ceiling.** Six further runs (cosine learning-rate schedule, stronger weight decay, EMA, random crops, mixup and a 2.92M-parameter residual network) all reached the same validation plateau. Training accuracy itself stayed at about 72%, compared with 94–96% on the other setups.
- **Why 8 genres is hard:** embeddings of the new genres overlap in t-SNE, there is a distribution shift between artist-separated splits, and labels such as Pop, International, Instrumental and Experimental describe context rather than a distinct sound.
- **Confidence is informative.** On FMA 8, predictions above 60% confidence are correct 80% of the time, and top-3 accuracy is 85.4%.

## Web demo

The Gradio demo accepts an uploaded file or a microphone recording and shows:

- genre probabilities with a high, medium or low confidence label
- per-segment votes, for example 18 of 20 segments choosing Metal
- Grad-CAM heatmaps showing where the model looked
- feature maps from each convolutional block
- the hidden-layer neurons that contributed most to the decision

You can also pick a random track from the GTZAN test set, which the model never saw during training, and compare the prediction with the true genre.

<p align="center">
  <img src="assets/classifier_output.png" width="95%" alt="Hidden-layer activations, top contributing neurons and softmax output">
</p>
<p align="center"><em>Inside the classifier: active hidden neurons (left), the 12 neurons that contributed most to "classical" (middle), and the final softmax probabilities (right).</em></p>

## Getting started

No GPU is needed. The three trained models are included, so no retraining is required.

```bash
git clone https://github.com/FurkanUST451/music-genre-cnn.git
cd music-genre-cnn
pip install -r requirements.txt
python app.py
```

The interface opens at `http://127.0.0.1:7860`. On Windows you can double-click `BASLAT.bat` instead, which creates a virtual environment and installs the dependencies on first run. On macOS, use `baslat_mac.command`.

**Command-line prediction:**

```bash
python predict.py ornekler/konusma_ornek.wav --run gtzan
python predict.py song.mp3 --run fma_4sinif
```

`--run` selects the model: `gtzan`, `fma_4sinif` or `fma_8sinif`.

**Test-set spectrograms:** precomputed GTZAN test spectrograms are included in `features/gtzan/`. The FMA test spectrograms (about 250 MB) exceed GitHub's file size limit and are not included; the demo runs without them.

## Repository structure

```
music-genre-cnn/
├── app.py               Gradio web demo
├── predict.py           command-line prediction for a single file
├── model.py             GenreCNN architecture
├── model_inspect.py     Grad-CAM, feature maps and neuron contributions
├── audio_features.py    audio → log-mel spectrogram segments
├── datasets.py          dataset loading and splits
├── common.py            shared helpers
├── config.py            paths and audio settings
├── outputs/             trained models, training curves, confusion matrices, test reports
│   ├── gtzan/
│   ├── fma_4sinif/
│   └── fma_8sinif/
├── features/gtzan/      precomputed GTZAN test-set spectrograms
├── ornekler/            out-of-distribution example (speech)
├── assets/              README figures
├── BASLAT.bat           Windows launcher
└── baslat_mac.command   macOS launcher
```

**Datasets:** [GTZAN](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification) and [FMA small](https://github.com/mdeff/fma). The raw audio is not included in this repository.

## Limitations

- GTZAN folds are not artist-separated, which may slightly inflate the 85% result.
- The FMA 8 test result was known before the improvement experiments were run.
- The model only sees 3-second windows, so song-level structure such as verse and chorus is not captured.
- The model cannot reject inputs outside the training distribution: it assigns a genre even to speech.

## Future work

- Train on FMA medium (25,000 tracks).
- Add a confidence threshold so the model can answer "unknown".
- Compare artist-separated and random splits on FMA to measure the effect of artist leakage.

## Team

<!-- TODO: add team members and GitHub profiles -->

- [Furkan Berk Usta](https://github.com/FurkanUST451)
- Team member
- Team member

Developed for the Applied Artificial Neural Networks course (YAM – BIM Uygulamalı Yapay Sinir Ağları) at Istanbul Sabahattin Zaim University, instructed by Erdal Alimovski.

## References

- G. Tzanetakis and P. Cook, "Musical genre classification of audio signals," *IEEE Transactions on Speech and Audio Processing*, 2002.
- M. Defferrard et al., "FMA: A Dataset for Music Analysis," *ISMIR*, 2017.
- D. S. Park et al., "SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition," *Interspeech*, 2019.
- R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," *ICCV*, 2017.

## License

<!-- TODO: choose a license, for example MIT -->
