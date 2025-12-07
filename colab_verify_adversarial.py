# ============================================================
# Wav2Vec2 & HuBERT Adversarial Audio Verification
# Run this in Google Colab to verify adversarial audio transcription
# ============================================================

# Install required packages
!pip install transformers torchaudio librosa -q

import torch
import torchaudio
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, HubertForCTC
from google.colab import files
import librosa
import numpy as np

print("=" * 60)
print("ADVERSARIAL AUDIO TRANSCRIPTION DEMO")
print("Supports: Wav2Vec2 and HuBERT")
print("=" * 60)

# Check for GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load both models
print("\n📥 Loading Wav2Vec2 model (facebook/wav2vec2-base-960h)...")
wav2vec_processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
wav2vec_model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").to(device)
wav2vec_model.eval()
print("✅ Wav2Vec2 loaded!")

print("\n📥 Loading HuBERT model (facebook/hubert-large-ls960-ft)...")
hubert_processor = Wav2Vec2Processor.from_pretrained("facebook/hubert-large-ls960-ft")
hubert_model = HubertForCTC.from_pretrained("facebook/hubert-large-ls960-ft").to(device)
hubert_model.eval()
print("✅ HuBERT loaded!")

# Upload the adversarial audio file
print("\n📁 Please upload your adversarial audio file (.wav):")
uploaded = files.upload()

for filename in uploaded.keys():
    print(f"\n🎵 Processing: {filename}")
    
    # Load audio
    try:
        waveform, sample_rate = torchaudio.load(filename)
        waveform = waveform.squeeze().numpy()
    except:
        waveform, sample_rate = librosa.load(filename, sr=None)
    
    print(f"   Sample rate: {sample_rate} Hz")
    print(f"   Duration: {len(waveform) / sample_rate:.2f} seconds")
    
    # Resample to 16kHz if needed
    if sample_rate != 16000:
        print(f"   Resampling from {sample_rate}Hz to 16000Hz...")
        waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=16000)
        sample_rate = 16000
    
    print("\n" + "=" * 60)
    print("🎯 TRANSCRIPTION RESULTS:")
    print("=" * 60)
    
    # Wav2Vec2 transcription
    inputs = wav2vec_processor(waveform, sampling_rate=16000, return_tensors="pt", padding=True).input_values.to(device)
    with torch.no_grad():
        logits = wav2vec_model(inputs).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    wav2vec_trans = wav2vec_processor.batch_decode(predicted_ids)[0]
    print(f"\n📢 Wav2Vec2:  \"{wav2vec_trans}\"")
    
    # HuBERT transcription
    inputs = hubert_processor(waveform, sampling_rate=16000, return_tensors="pt", padding=True).input_values.to(device)
    with torch.no_grad():
        logits = hubert_model(inputs).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    hubert_trans = hubert_processor.batch_decode(predicted_ids)[0]
    print(f"📢 HuBERT:    \"{hubert_trans}\"")
    
    print("\n" + "=" * 60)

print("\n✅ Done!")
print("\n📌 KEY POINTS FOR YOUR PRESENTATION:")
print("   1. If transcription shows your TARGET phrase → Attack succeeded!")
print("   2. The audio sounds normal to humans but AI hears something different")
print("   3. This is a real security vulnerability in voice assistants")
print("   4. Based on Carlini & Wagner's audio adversarial examples research")
