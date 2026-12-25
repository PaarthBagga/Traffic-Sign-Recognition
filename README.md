# Traffic Sign Recognition: Classical vs Deep Learning

How well does a traffic sign classifier hold up when the camera image is dark, noisy, or blurred? This project trains a classical **HOG + SVM** pipeline and a **CNN** on the same 43-class German Traffic Sign benchmark (GTSRB). Both are trained on clean images only. We then test how much accuracy each one loses under degradation.

Built as a 5-person group project for CP467 (Image Processing & Computer Vision) at Wilfrid Laurier University, Fall 2026.

![Test accuracy by condition](results/plots/comparison_accuracy_by_condition.png)

## Results

Official GTSRB test set, 12,630 images. Both models use the same split, the same degraded images, and the same CPU timing method.

| Condition | HOG + SVM | CNN |
| --- | --- | --- |
| Clean | 83.1% | **93.5%** |
| Low brightness (0.5x) | 82.6% | **91.0%** |
| Gaussian noise (σ = 0.05) | 50.6% | **89.0%** |
| Motion blur (9 px) | 38.0% | **71.0%** |

| Cost | HOG + SVM | CNN |
| --- | --- | --- |
| Inference (CPU, batch size 1) | 7.0 ms / image | **0.9 ms / image** |
| Model size | 59.4 MB | **2.4 MB** |

**Takeaways**
- The CNN is more accurate, and the gap gets much bigger under noise and blur. Those two degradations distort image gradients directly, and HOG features are built from gradients.
- Preprocessing without retraining helped in only one case: a Gaussian filter brought HOG + SVM on noisy images from 50.6% up to 65.5%. Histogram equalization on dark images made both models worse.
- HOG + SVM trains faster. The CNN is about 8x faster at inference and about 25x smaller, because the SVM has to store 19,057 support vectors.

![Accuracy vs degradation severity](results/plots/severity_sweep.png)

## How it works

```
GTSRB image ──► resize 32×32 RGB ──► degradation (clean / dark / noise / blur)
                                          │
                     ┌────────────────────┴────────────────────┐
                     ▼                                         ▼
          grayscale ► HOG (324 features)            RGB tensor [0,1]
          ► StandardScaler ► RBF SVM (C=10)         ► 3 conv blocks (32/64/128)
                                                    ► FC 256 ► dropout ► 43 classes
```

- **HOG + SVM:** 9 orientations, 8×8 cells, 2×2 blocks, L2-Hys normalization. C was picked from 0.1, 1, and 10 on validation.
- **CNN (PyTorch):** Adam (lr 0.001), cross-entropy, batch size 64, 10 epochs. We keep the weights with the best validation accuracy.
- **Fair comparison:** both models share one stratified 80/20 split (seed 42, fingerprinted by a split ID). Degradations are generated in memory by shared utilities in `src/degradations.py`, so every model sees exactly the same pixels.

## My part

- Built the CNN with Jacob Jung: the architecture, training loop, evaluation on clean and degraded sets, timing, and confusion matrices.
- Worked with Jacob on the HOG + SVM side: dataset validation, training loops, HOG feature extraction, and SVM tuning.
- Re-ran both models on CPU with the same split, so the training-time and inference comparison is apples to apples, then ran the final test-set evaluation.

## What I learned

- **Validation can lie.** Validation accuracy was 99.3% (CNN) and 97.3% (HOG + SVM), but test accuracy was 93.5% and 83.1%. GTSRB contains many near-identical frames of the same physical sign, so a random split puts copies of a sign in both training and validation. Splitting by sign track would fix this.
- **A fair benchmark is mostly about controlling variables.** We used the same split, the same degraded pixels, and the same hardware for timing. Our first timing numbers came from different runs and setups and weren't comparable, which is why I re-ran both models on CPU.
- **Hand-crafted features break in predictable ways.** Knowing *why* HOG fails on blur (gradients get smeared) tells you what to try next: augmenting training with degraded images.

## Run it

```bash
git clone https://github.com/PaarthBagga/traffic-sign-recognition.git
cd traffic-sign-recognition
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Get the dataset from [Kaggle (GTSRB)](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) and put it in `Dataset/raw/`. Then run the notebooks in order:

| Notebook | What it does |
| --- | --- |
| `00_data_setup.ipynb` | Validates the dataset and prints the split ID |
| `01_hog_svm.ipynb` | HOG extraction, SVM tuning, saves `models/hog_svm.pkl` |
| `02_cnn.ipynb` | CNN training and evaluation, saves `models/cnn.pt` |
| `03_final_evaluation.ipynb` | Loads both saved models, runs the test set under every condition, writes results and plots |

Trained models are already committed, so you can go straight to `03` without retraining. Full setup details (Colab, Drive, experiment rules) are in [docs/SETUP.md](docs/SETUP.md).

## Stack

Python · PyTorch · scikit-learn · scikit-image · OpenCV · NumPy · Pandas · Matplotlib · Google Colab

## Team

Jacob Jung, Linda Basha, Paarth Bagga, David Hu, Roshni Mahindru. Original repo: [Davy-Chu/CP467GroupProject](https://github.com/Davy-Chu/CP467GroupProject).
