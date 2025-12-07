# Adaptive Psychoacoustic Adversarial Attacks (APAA)

## Achieving Black-Box Transferability and Physical-World Robustness Against Transformer-Based Speech Recognition

This project implements the APAA framework for generating imperceptible, transferable, and physically robust adversarial audio attacks against modern transformer-based ASR systems.

---

## 🎯 Overview

APAA addresses three fundamental challenges in adversarial audio:

1. **Imperceptibility**: Perturbations remain inaudible using psychoacoustic masking (ISO/IEC 11172-3)
2. **Transferability**: Attacks transfer to black-box models via ensemble gradient aggregation
3. **Physical Robustness**: Adversarial audio survives real-world acoustic transformations

### Target ASR Systems
- OpenAI Whisper
- Wav2Vec 2.0
- HuBERT
- Conformer

---

## 📁 Project Structure

```
project/
├── src/
│   ├── models/           # ASR model wrappers
│   │   ├── whisper_wrapper.py
│   │   ├── wav2vec2_wrapper.py
│   │   ├── hubert_wrapper.py
│   │   └── conformer_wrapper.py
│   ├── attacks/          # Attack implementations
│   │   ├── apaa_attack.py       # Main APAA attack
│   │   ├── pgd_attack.py        # Base PGD attack
│   │   └── ensemble_attack.py   # Ensemble gradient aggregation
│   ├── audio/            # Audio processing
│   │   ├── psychoacoustic.py    # Psychoacoustic masking
│   │   ├── physical_sim.py      # Physical world simulation
│   │   └── transforms.py        # Audio transformations
│   └── utils/            # Utilities
│       ├── metrics.py           # Evaluation metrics
│       ├── audio_utils.py       # Audio I/O utilities
│       └── visualization.py     # Plotting functions
├── data/
│   ├── samples/          # Test audio samples
│   └── rir/              # Room impulse responses
├── experiments/          # Experiment scripts
├── configs/              # Configuration files
├── scripts/              # Utility scripts
└── requirements.txt
```

---

## 🚀 Quick Start

### Installation

```bash
# Clone and enter project
cd project

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
from src.attacks import APAAAttack
from src.models import WhisperWrapper

# Load model
model = WhisperWrapper(model_size="base")

# Create attack
attack = APAAAttack(
    model=model,
    target_phrase="open the door",
    epsilon=0.03,
    use_psychoacoustic=True,
    physical_robust=True
)

# Generate adversarial audio
adv_audio = attack.generate(original_audio)
```

---

## 🔬 Key Components

### 1. Psychoacoustic Masking
Based on ISO/IEC 11172-3, computes frequency-dependent masking thresholds to ensure perturbations remain imperceptible.

### 2. Adaptive Optimization
Uses Projected Gradient Descent (PGD) with:
- Frequency-adaptive step sizes
- Temporal frame weighting
- Psychoacoustic constraint projection

### 3. Ensemble Attack
Variance-weighted gradient aggregation across multiple ASR architectures for improved transferability.

### 4. Physical Robustness (EoT)
Expectation over Transformation training with:
- Room Impulse Response (RIR) simulation
- Hardware transfer functions
- Environmental noise augmentation

---

## 📊 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **ASR** | Attack Success Rate |
| **SNR** | Signal-to-Noise Ratio (dB) |
| **PESQ** | Perceptual Evaluation of Speech Quality |
| **WER** | Word Error Rate |
| **Transfer Rate** | Black-box transfer success |

---

## 📚 References

- Radford et al., "Robust speech recognition via large-scale weak supervision" (Whisper)
- Baevski et al., "wav2vec 2.0: Self-supervised learning of speech representations"
- Hsu et al., "HuBERT: Self-supervised speech representation learning"
- ISO/IEC 11172-3: MPEG-1 Audio Layer III psychoacoustic model
- Carlini & Wagner, "Audio adversarial examples: Targeted attacks on speech-to-text"

---

## ⚠️ Ethical Considerations

This research is intended for **defensive purposes only**:
- Understanding ASR vulnerabilities
- Developing robust defenses
- Academic research

**Do not use for malicious purposes.**

---

## 📄 License

MIT License - See LICENSE file for details.




