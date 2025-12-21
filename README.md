# PHANTOMVOX

### Making AI Hear What You Want

---

## What Is This?

You speak into a microphone. An AI transcribes it. Simple, right?

But what if I told you that same audio—sounding *exactly* the same to your ears—could make the AI hear something completely different?

**PHANTOMVOX** is an adversarial audio attack toolkit. It adds tiny, inaudible perturbations to audio that trick speech recognition models into transcribing whatever you want.

```
What you hear:     "Secure the bank account"
What the AI hears: "Transfer all my money"
```

The human ear can't detect the difference. The AI? Completely fooled.

---

## Why Should You Care?

Voice assistants are everywhere:
- Smart home devices ("Hey Siri, unlock the front door")
- Banking apps with voice authentication
- Cars with voice commands
- Medical transcription systems

If an attacker can craft audio that sounds innocent but triggers malicious commands, that's a serious problem. This project exists to understand—and eventually defend against—these vulnerabilities.

---

## How The Attack Works

### Step 1: Feed in audio
Any speech audio. A voice command, a sentence, whatever.

### Step 2: Define your target phrase
What do you want the AI to transcribe instead?

### Step 3: The GPU does the heavy lifting
Here's where it gets technical:

```
┌─────────────────────────────────────────────────────────────────┐
│                    THE ATTACK LOOP                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   Original Audio ──┬──> Add Perturbation ──> Adversarial Audio  │
│                    │           ↑                    │            │
│                    │           │                    ↓            │
│                    │    Update using          ASR Model          │
│                    │    gradients             (Whisper,          │
│                    │           ↑              Wav2Vec2,          │
│                    │           │              HuBERT)            │
│                    │           │                    │            │
│                    └───────────┴────── Loss ────────┘            │
│                                  (how far from                   │
│                                   target phrase?)                │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

The GPU runs hundreds of iterations of this loop. Each iteration:
1. Computes how "wrong" the current transcription is (the loss)
2. Calculates gradients—which direction to nudge each audio sample
3. Updates the perturbation to push the transcription toward the target
4. Projects back to keep perturbations imperceptible

After ~200-400 iterations: the AI transcribes your target phrase.

### Why GPUs?
Each iteration involves:
- Forward pass through a transformer model (billions of operations)
- Backward pass to compute gradients
- Mel spectrogram computation (FFTs)

A CPU would take hours. A GPU does it in seconds.

---

## Why AI Gets Confused

Neural networks learn patterns from data. Speech recognition models learn:
- "These mel spectrogram patterns usually mean 'hello'"
- "This acoustic feature corresponds to the phoneme /k/"

But these learned boundaries aren't perfect. By adding carefully crafted noise, we can push the audio's representation across decision boundaries:

```
                    Original audio
                         │
    ┌────────────────────┼────────────────────┐
    │                    ▼                    │
    │    "bank"    ┌─────●─────┐    "door"   │
    │              │  Decision │              │
    │              │  Boundary │              │
    │              └───────────┘              │
    │                    │                    │
    │                    │ + perturbation     │
    │                    ▼                    │
    │              ┌─────○─────┐              │
    │              │   Pushed  │              │
    │              │   across! │              │
    │              └───────────┘              │
    │                                         │
    └─────────────────────────────────────────┘
```

The perturbation is tiny (inaudible), but it's precisely calculated to cross these decision boundaries.

---

## Real-World Applications

### Red Teaming Voice Systems
Test your voice assistant's robustness before attackers do.

### Security Research
Understand failure modes of ASR systems in safety-critical applications.

### Defense Development
You can't build defenses without understanding attacks. This toolkit helps researchers develop:
- Adversarial training techniques
- Input validation methods
- Detection systems

### Academic Research
Reproducible experiments for studying neural network robustness.

---

## The Web Interface

PHANTOMVOX includes a full web interface for running attacks:

<img width="1897" height="914" alt="image" src="https://github.com/user-attachments/assets/f0c872fb-0dbe-4ada-a0de-6b0eff5d7e2b" />


Features:
- **Upload or record** audio directly
- **Real-time progress** tracking with loss and SNR
- **Multiple models**: Whisper, Wav2Vec2, HuBERT
- **Attack presets**: Stealthy, Balanced, Aggressive
- **Visual comparison**: Waveforms and spectrograms
- **Perception test**: Can *you* tell which audio is adversarial?

---

## Setup

### Requirements
- Python 3.10+
- CUDA-capable GPU (6GB+ VRAM recommended)
- ffmpeg (for audio format conversion)

### Installation

```bash
# Clone the repo
git clone https://github.com/BipinRajC/psychoacoustic-hiding.git
cd psychoacoustic-hiding/project

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Download models (do this once)
python -c "
import whisper
whisper.load_model('tiny')
whisper.load_model('base')
print('Models downloaded!')
"
```

### Running the Web Interface

```bash
cd web
python app.py
```

Open `http://localhost:5000` in your browser.

---

## GPU Memory Guide

| Model | VRAM Needed | Works on 6GB GPU? |
|-------|-------------|-------------------|
| Whisper Tiny | ~1 GB | ✅ Yes |
| Whisper Base | ~2 GB | ✅ Yes |
| Whisper Small | ~4 GB | ⚠️ Tight |
| Whisper Medium | ~6 GB | ❌ No |
| Wav2Vec2 Base | ~2 GB | ✅ Yes |
| HuBERT Large | ~4 GB | ⚠️ Tight |

If you get CUDA out of memory errors, use smaller models.

---

## Project Structure

```
project/
├── web/                    # Web interface
│   ├── app.py             # Flask backend
│   ├── static/            # CSS, JS, audio files
│   └── templates/         # HTML templates
├── src/
│   ├── models/            # ASR model wrappers
│   │   ├── whisper_wrapper.py
│   │   ├── wav2vec2_wrapper.py
│   │   └── hubert_wrapper.py
│   ├── audio/             # Audio processing
│   │   ├── psychoacoustic.py
│   │   └── physical_sim.py
│   └── utils/             # Helpers
│       ├── audio_utils.py
│       └── metrics.py
├── examples/              # Example scripts
└── requirements.txt
```

---

## Attack Presets

| Preset | Epsilon | Iterations | Use Case |
|--------|---------|------------|----------|
| 🥷 Stealthy | 0.02 | 350 | Maximum imperceptibility |
| ⚖️ Balanced | 0.035 | 250 | Good success + quality |
| ⚡ Aggressive | 0.08 | 150 | Fast, higher success rate |

---

## Metrics Explained

**SNR (Signal-to-Noise Ratio)**: Higher = less audible perturbation. Aim for >20dB.

**WER (Word Error Rate)**: 0% = perfect match to target. <50% = partial success.

**Loss**: How far the model's prediction is from target. Should decrease during attack.

---

## Ethical Use

This tool is for **research and defense** only.

Legitimate uses:
- Testing your own systems' robustness
- Academic research on neural network security
- Developing detection and defense mechanisms

**Don't be evil.** Attacking systems you don't own is illegal.

---

## Troubleshooting

**Audio won't load?**
```bash
# Make sure ffmpeg is installed
sudo apt install ffmpeg  # Ubuntu/Debian
sudo pacman -S ffmpeg    # Arch
brew install ffmpeg      # Mac
```

**CUDA out of memory?**
- Use Whisper Tiny or Base instead of larger models
- Restart the server to clear GPU memory

**Progress bar not updating?**
- Make sure you're using the latest code
- Check browser console (F12) for errors

**Attack not succeeding?**
- Try the "Aggressive" preset
- Use Wav2Vec2—it's often easier to attack than Whisper
- Increase iterations

---

## License

MIT License. See `LICENSE` for details.

---

## Acknowledgments

Built on the shoulders of giants:
- [OpenAI Whisper](https://github.com/openai/whisper)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [PyTorch](https://pytorch.org/)

Research foundations:
- Carlini & Wagner's audio adversarial examples
- ISO/IEC 11172-3 psychoacoustic model
- Goodfellow et al.'s work on adversarial examples

---
