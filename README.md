# Do Acted Emotions Travel? — Dual-Head Speech Emotion Recognition

**Module:** CMP020L016 Deep Learning Applications — Milestone 3 (Application and Testing)  
**Author:** Theophilus Udenze Onyibor (Student ID: A00027072)  
**Institution:** School of Computing, Engineering and Built Environment (CEBE), University of Roehampton, London

## Overview
This application takes a raw speech recording and returns two audio-only predictions side by side: **Predicted Speaker Emotion** (an estimate of the single emotion the speaker appears to express) and **Predicted Listener Perception** (an estimate of how a blind panel of voice-only human listeners would distribute their votes across six emotions). Built in PyTorch and Flask, it runs locally on a standard laptop CPU with no internet connection required at runtime once dependencies and model artefacts are installed.

---

## Model, Data & Licence
- **Model (F3):** `facebook/wav2vec2-base` (pretrained on 960 hours of LibriSpeech via Hugging Face Transformers) with its convolutional feature encoder frozen, all 12 transformer blocks fine-tuned, learned 13-layer softmax pooling, and two linear output heads (`hard` intended emotion and `voice` listener-vote distribution).
- **Dataset:** [CREMA-D (Crowd-Sourced Emotional Multimodal Actors Dataset)](https://github.com/CheyneyComputerScience/CREMA-D) — 7,442 audio clips across 91 actors and 6 emotions (`anger`, `disgust`, `fear`, `happy`, `neutral`, `sad`), released under the **Open Database License (ODbL)**. Raw audio is not committed to this repository; download CREMA-D from the official repository above to re-run training notebooks.
- **Data Split:** Strict actor-disjoint split (`data/actor_split.csv`) with **64 training actors** (5,234 clips), **13 validation actors** (1,060 clips), and **14 held-out test actors** (1,148 clips), ensuring zero speaker overlap across splits.

---

## Headline Results (Model F3, Seed 42)
All model selection was completed on the validation split before evaluating once on the untouched held-out test split (14 unseen actors, 1,148 clips):

| Metric | Validation (1,060 clips) | Unseen Test (1,148 clips) | Reference Bound (Test) |
| :--- | :---: | :---: | :---: |
| **Intended-Emotion UAR (%)** | 75.00% | **76.84%** | Chance: 16.7% |
| **Intended-Emotion Macro-F1 (%)** | 74.85% | **76.77%** | — |
| **Intended-Emotion Accuracy (%)** | 74.72% | **76.48%** | — |
| **Voice-Vote TVD Gap** *(lower is better)* | 0.254 | **0.258** | Constant split: 0.459 / Noise floor: ~0.144 |
| **Listener Top-Pick Match (%)** | 73.77% | **74.13%** | Always neutral: 55.0% |

### Offline CPU Benchmark & Robustness
- **Training–Serving Parity:** Exact metric match between Colab GPU FP32, local CPU FP32, and FP16-stored-then-upcast weights on a stratified 120-clip unseen subset (max probability drift `< 1e-3`).
- **Offline CPU Speed (120-clip subset, mean clip 2.5 s):**
  - `FP16-stored → FP32 CPU` (`188.8 MB` on disk): **575.9 ms** median latency (`RTF 0.242`, ~4.1× faster than real time).
  - `Dynamic INT8 CPU` (`--int8`, `121.7 MB`): **422.0 ms** median latency (`RTF 0.181`, ~5.5× faster than real time).
- **Acoustic Stress Tests (all 1,148 unseen test clips):** Exact volume invariance at `-12 dB` and `+12 dB` (`76.8%` UAR, `0.258` TVD); modest drop on 8 kHz phone-bandwidth audio (`71.2%` UAR, `0.271` TVD); sharp drop under additive background noise (`54.1%` UAR at `20 dB SNR`; `29.4%` at `10 dB SNR`).

---

## Repository Structure
```text
├── README.md
├── .gitignore
├── notebooks/
│   ├── 01_explore_data.ipynb
│   ├── 02_baselines.ipynb
│   ├── 03_main_model.ipynb
│   └── 04_testing_and_deployment.ipynb
├── data/
│   └── actor_split.csv            # Frozen 64 / 13 / 14 actor-disjoint split
├── results/
│   ├── tables/                    # Validation, unseen test, stress & CPU benchmark CSVs
│   └── figures/                   # Evaluation and robustness figures
└── app/
    ├── app.py                     # Flask routes only (no neural-network code)
    ├── inference.py               # Standalone preprocessing + F3 offline CPU predictor
    ├── requirements.txt           # Python dependencies
    ├── templates/index.html       # Zero-CDN offline web UI with 6 blind test clips
    ├── samples/                   # 6 unseen CREMA-D .wav clips + samples_manifest.json
    └── artifacts/
        ├── wav2vec2_config.json   # Local wav2vec 2.0 architecture config (2 KB)
        └── model_meta.json        # Class order, sample rate, layer weights, verified metrics
```

---

## How to Run Locally on CPU (Python 3.10+)

### 1. Clone the Repository
```bash
git clone [https://github.com/Theophilus26-ud/do-acted-emotions-travel.git](https://github.com/Theophilus26-ud/do-acted-emotions-travel.git)
cd do-acted-emotions-travel/app
```

### 2. Download the Exported PyTorch Model Weights (`f3_weights_fp16.pt`, 188.8 MB)
Because the exported PyTorch `state_dict` weights file (`f3_weights_fp16.pt`, equivalent to `.pth`) exceeds GitHub's 100 MB file limit, it is hosted externally on Google Drive:
- **Download link:** https://drive.google.com/file/d/1OK8-Sy9xqlcaPuQR8KSzE8IU1h1n8MNK/view?usp=sharing
- Save the downloaded file directly inside `app/artifacts/` (do not rename it):
  ```text
  app/artifacts/f3_weights_fp16.pt
  ```

### 3. Install Dependencies & Start the Offline App
```bash
python -m venv venv

# Windows (PowerShell / Command Prompt):
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt

# Run standard offline FP32 CPU mode:
python app.py

# Or run optional Dynamic INT8 quantized CPU mode:
python app.py --int8
```
Open **http://127.0.0.1:5000** in your browser to upload a `.wav`, `.flac`, or `.ogg` recording or run blind inference on the 6 bundled unseen CREMA-D clips.

---

## Known Limitations & Responsible Use
- **Noise sensitivity:** Model accuracy drops substantially in noisy environments (`20 dB` and `10 dB SNR`), as fine-tuning used clean studio clips without noise augmentation.
- **Acoustic overlap & speaker variation:** Low-arousal negative emotions (`fear`, `sad`, `disgust`) account for 39.6% of intended-head test errors, and per-speaker UAR varies across individual voices (`55.8%–86.7%`).
- **Domain scope:** Trained on acted North American English studio speech (CREMA-D); generalisation to spontaneous conversation, non-native accents, or diverse cultural prosody is not established.
- **Educational prototype only:** This system is strictly a local, offline educational prototype. It is **not** a clinical, psychological, biometric, or hiring assessment tool and must not be used to make decisions about people.

---

## Credits & Acknowledgements
- **Dataset:** Cao et al. (2014), *CREMA-D: Crowd-Sourced Emotional Multimodal Actors Dataset* (ODbL).
- **Pretrained Backbone & Frameworks:** `facebook/wav2vec2-base` (Baevski et al., 2020), PyTorch, Hugging Face `transformers`, Flask, SciPy, and `soundfile`.
- **AI Assistance:** Google Gemini was used as an assistant during Milestone 3 for pipeline structuring, debugging, and scaffolding Flask/HTML boilerplate; all code was executed, verified against saved logs, and adapted independently.
