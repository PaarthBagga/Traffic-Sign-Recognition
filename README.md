# 🚦 Traffic Sign Recognition: Classical vs Deep Learning

**Which is better at recognizing traffic signs: classical computer vision or deep learning? We built one of each, a HOG + SVM pipeline and a CNN, and compared them on accuracy, speed, size, and how well they hold up when images are dark, noisy or blurred.**

<p align="center">
  <img src="results/plots/comparison_accuracy_by_condition.png" alt="Test accuracy of HOG + SVM vs CNN under clean, dark, noisy and blurred conditions" width="620">
</p>

<p align="center"><i>Built as a 5-person group project for CP467 (Image Processing & Computer Vision) at Wilfrid Laurier University, Fall 2026.</i></p>

---

## 📌 Overview

Self-driving and driver-assist systems need to read road signs reliably. Deep learning is the usual answer today, but it needs lots of data and compute. Classical computer vision, with hand-made features and a simple classifier, is cheaper and easier to understand. **So is deep learning actually worth it, and by how much?**

We built both approaches and trained them on the **German Traffic Sign Recognition Benchmark (GTSRB)**, 43 sign classes, using the same clean images. Then we compared them head to head: accuracy, speed, model size, and how much accuracy each one loses when the images are darker, noisier or blurrier, like real driving conditions.

---

## 📊 Results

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

- 🏆 **The CNN wins everywhere**, and the gap gets much bigger under noise and blur. Both of those distort image gradients, and HOG features are built from gradients.
- 🧹 **Preprocessing helped only once:** a Gaussian filter brought HOG + SVM on noisy images from 50.6% up to 65.5%. Histogram equalization on dark images made both models worse.
- ⚡ **The CNN is about 8x faster and 25x smaller** at inference, because the SVM has to store 19,057 support vectors. HOG + SVM is faster to train, though.

<p align="center">
  <img src="results/plots/severity_sweep.png" alt="Accuracy as degradation severity increases" width="620">
</p>

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

- **Deep learning:** PyTorch
- **Classical CV:** scikit-image (HOG), scikit-learn (SVM, scaling, metrics), OpenCV
- **Data and plots:** NumPy, Pandas, Matplotlib
- **Environment:** Google Colab and local Python

---

## 🔄 How It Works

```mermaid
flowchart LR
    A["GTSRB image"] --> B["Resize to 32x32 RGB"]
    B --> C{"Degradation<br/>clean / dark / noise / blur"}
    C --> D["Grayscale + HOG<br/>324 features"]
    D --> E["StandardScaler +<br/>RBF SVM, C=10"]
    C --> F["RGB tensor 0 to 1"]
    F --> G["CNN<br/>3 conv blocks + FC 256"]
    E --> H["43-class prediction"]
    G --> H
```

### 1️⃣ Same data for both models

- One stratified 80/20 split (seed 42), fingerprinted by a split ID so every notebook can prove it's using the same images.
- 31,367 training images, 7,842 validation images, and the 12,630-image official test set.

### 2️⃣ Same degraded pixels

- Shared code in `src/degradations.py` makes the dark, noisy and blurred versions in memory, so both models see exactly the same pixels.

### 3️⃣ HOG + SVM

- 9 orientations, 8×8 cells, 2×2 blocks, L2-Hys normalization.
- C picked from 0.1, 1 and 10 on validation.

### 4️⃣ CNN

- Three conv blocks (32, 64, 128 filters), a 256-unit layer, dropout, then 43 outputs.
- Adam (lr 0.001), cross-entropy, batch size 64, 10 epochs, keeping the weights with the best validation accuracy.

---

## 🚀 Installation & Usage

### 📌 Prerequisites

- Python 3.10+
- The GTSRB dataset from [Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign), unzipped into `Dataset/raw/`

### ⚡ Quick start (no training needed)

```bash
git clone https://github.com/PaarthBagga/traffic-sign-recognition.git
cd traffic-sign-recognition
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Both trained models are already in `models/`, so you can open `03_final_evaluation.ipynb` and run it straight away.

### 📓 The notebooks

| Notebook | What it does |
| --- | --- |
| `00_data_setup.ipynb` | Checks the dataset and prints the split ID |
| `01_hog_svm.ipynb` | HOG features, SVM tuning, saves `models/hog_svm.pkl` |
| `02_cnn.ipynb` | CNN training and evaluation, saves `models/cnn.pt` |
| `03_final_evaluation.ipynb` | Runs both models on the test set under every condition and makes the plots |

Full setup details (Colab, Drive, experiment rules) are in [docs/SETUP.md](docs/SETUP.md).

---

## 🙋 My Part

- 🧠 Built the **CNN** with Jacob: the architecture, training loop, evaluation on clean and degraded images, timing and confusion matrices.
- 📐 Worked with Jacob on the **HOG + SVM** side: dataset checks, training loops, HOG feature extraction and SVM tuning.
- ⏱️ **Re-ran both models on CPU** with the same split, so the speed comparison was fair, then ran the final test-set evaluation.

---

## 🧠 What I Learned

### ⭐ The most important thing: validation accuracy can lie
- Validation said 99.3% for the CNN and 97.3% for HOG + SVM, but the test set said 93.5% and 83.1%
- GTSRB has many near-identical frames of the same physical sign, so a random split puts copies of one sign in both training and validation
- **In the future:** I'll split by the real-world thing (here, each sign's track), not by row, before trusting any number

### 🛠️ Everything else

**🧪 How to run a fair comparison**
- Same split, same degraded pixels, same hardware for timing
- Our first timing numbers came from different runs and setups, which is why I re-ran both on CPU
- **In the future:** I'll lock down every variable except the one I'm testing

**🔍 Why hand-made features break**
- HOG is built from edges and gradients, so blur and noise wreck it in a predictable way
- **In the future:** knowing *why* a model fails tells me what to try next, like training on degraded images

**🧠 How to build and train a CNN from scratch**
- Conv blocks, dropout, picking the best epoch on validation
- **In the future:** I can build and debug a small vision model without a tutorial

**⚖️ Accuracy isn't the only number that matters**
- The SVM is 25x bigger and 8x slower at inference because it stores every support vector
- **In the future:** I'll report size and speed next to accuracy, since that's what decides if a model can ship

**👥 How to split ML work across a team**
- Shared data code and a split ID meant five people could work in parallel without breaking each other's results
- **In the future:** I'll set up shared utilities and checks before anyone starts training

---

## 📝 Notes

- **Course project.** Built for CP467 in Fall 2026, so it's a comparison study, not a production system.
- **Large file.** `models/hog_svm.pkl` is 59 MB because the SVM keeps all its support vectors.

---

## 🔮 What's Next

- 🧩 Split by sign track to get honest validation numbers
- 🌧️ Train on degraded images so both models learn to handle bad conditions
- 📱 Try a smaller CNN that could run on a phone or a car's onboard computer
- 🎥 Run it on real dashcam video instead of single images

---

## 👥 Team

Built with Jacob Jung, Linda Basha, David Hu and Roshni Mahindru. Original repo: [Davy-Chu/CP467GroupProject](https://github.com/Davy-Chu/CP467GroupProject).
