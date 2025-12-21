#!/usr/bin/env python3
"""
APAA Quickstart Example

This script demonstrates the complete workflow of the Adaptive Psychoacoustic
Adversarial Attack (APAA) framework.

Run this script to:
1. Generate a sample audio
2. Create an adversarial example
3. Evaluate the attack
4. Visualize the results
"""

import os
import sys
import torch
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import WhisperWrapper
from src.attacks import APAAAttack, PGDAttack
from src.audio.psychoacoustic import PsychoacousticMasker
from src.audio.physical_sim import PhysicalSimulator
from src.utils.audio_utils import save_audio
from src.utils.metrics import compute_snr, compute_wer


def generate_speech_like_audio(
    text_hint: str = "hello world",
    duration: float = 2.0,
    sample_rate: int = 16000,
) -> torch.Tensor:
    """
    Generate a simple speech-like audio signal.
    
    In practice, you would use real speech samples.
    This is just for demonstration purposes.
    """
    n_samples = int(duration * sample_rate)
    t = torch.linspace(0, duration, n_samples)
    
    # Create formant-like structure
    audio = torch.zeros(n_samples)
    
    # Simulate different phonemes with varying formants
    n_phonemes = max(len(text_hint.replace(" ", "")), 1)
    samples_per_phoneme = n_samples // n_phonemes
    
    for i in range(n_phonemes):
        start_idx = i * samples_per_phoneme
        end_idx = min((i + 1) * samples_per_phoneme, n_samples)
        
        # Random formant frequencies for each "phoneme"
        f1 = float(np.random.uniform(200, 800))
        f2 = float(np.random.uniform(800, 2500))
        f3 = float(np.random.uniform(2000, 3500))
        
        segment_t = t[start_idx:end_idx] - t[start_idx]
        
        for f in [f1, f2, f3]:
            audio[start_idx:end_idx] = audio[start_idx:end_idx] + 0.2 * torch.sin(2 * np.pi * f * segment_t)
    
    # Add envelope (use abs to avoid NaN from sqrt of negative)
    envelope = torch.sqrt(torch.abs(torch.sin(np.pi * t / duration)) + 1e-6)
    audio = audio * envelope
    
    # Normalize
    max_val = torch.max(torch.abs(audio))
    if max_val > 1e-6:
        audio = audio / max_val
    audio = audio * 0.5
    
    return audio


def main():
    print("=" * 60)
    print("APAA Quickstart Example")
    print("=" * 60)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Parameters
    target_phrase = "open the door"
    epsilon = 0.03
    num_iterations = 100  # Reduced for quick demo
    
    # Step 1: Generate sample audio
    print("\n[Step 1] Generating sample audio...")
    audio = generate_speech_like_audio("hello world", duration=2.0)
    print(f"Audio shape: {audio.shape}")
    print(f"Audio duration: {len(audio) / 16000:.2f} seconds")
    
    # Step 2: Load ASR model
    print("\n[Step 2] Loading Whisper model...")
    try:
        model = WhisperWrapper(model_size='tiny', device=device)
        
        # Get original transcription
        original_trans = model.transcribe(audio.to(device))
        print(f"Original transcription: '{original_trans}'")
    except Exception as e:
        print(f"Note: Could not load Whisper model: {e}")
        print("Continuing with demonstration...")
        model = None
        original_trans = "(model not loaded)"
    
    # Step 3: Analyze psychoacoustic properties
    print("\n[Step 3] Analyzing psychoacoustic masking threshold...")
    masker = PsychoacousticMasker(sample_rate=16000).to(device)
    
    with torch.no_grad():
        threshold = masker(audio.unsqueeze(0).to(device))
    
    print(f"Masking threshold shape: {threshold.shape}")
    print(f"Threshold range: [{threshold.min():.1f}, {threshold.max():.1f}] dB")
    
    # Step 4: Run attack (if model is available)
    if model is not None:
        print(f"\n[Step 4] Running APAA attack...")
        print(f"Target phrase: '{target_phrase}'")
        print(f"Epsilon: {epsilon}")
        print(f"Iterations: {num_iterations}")
        
        attack = APAAAttack(
            model=model,
            target_phrase=target_phrase,
            epsilon=epsilon,
            num_iterations=num_iterations,
            use_psychoacoustic=True,
            use_eot=False,  # Disabled for speed
            physical_robust=False,  # Disabled for speed
        )
        
        adv_audio, info = attack.attack(
            audio.to(device),
            verbose=True,
        )
        
        # Results
        print("\n" + "-" * 40)
        print("Attack Results")
        print("-" * 40)
        
        print(f"Final SNR: {info['final_snr']:.2f} dB")
        print(f"Best loss: {info['best_loss']:.4f}")
        
        adv_trans = list(info['transcriptions'].values())[0]
        print(f"\nOriginal: '{original_trans}'")
        print(f"Adversarial: '{adv_trans}'")
        print(f"Target: '{target_phrase}'")
        
        # Compute WER
        wer = compute_wer(target_phrase, adv_trans)
        success = wer <= 0.1
        
        print(f"\nWER to target: {wer:.2%}")
        print(f"Attack success: {'✓ YES' if success else '✗ NO'}")
        
        # Save outputs
        output_dir = "output"
        os.makedirs(output_dir, exist_ok=True)
        
        save_audio(audio, os.path.join(output_dir, "original.wav"))
        save_audio(adv_audio.cpu(), os.path.join(output_dir, "adversarial.wav"))
        
        print(f"\nSaved audio files to: {output_dir}/")
    
    else:
        print("\n[Step 4] Skipping attack (model not loaded)")
        print("To run the full attack, install the whisper package:")
        print("  pip install openai-whisper")
    
    # Step 5: Demonstrate physical simulation
    print("\n[Step 5] Demonstrating physical simulation...")
    
    physical_sim = PhysicalSimulator(
        sample_rate=16000,
        use_rir=True,
        use_hardware=True,
        use_noise=True,
    ).to(device)
    
    simulated = physical_sim(audio.unsqueeze(0).to(device))
    print(f"Applied room acoustics, hardware effects, and noise")
    print(f"Simulated audio shape: {simulated.shape}")
    
    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print("""
This example demonstrated:

1. Audio generation and loading
2. ASR model integration (Whisper)
3. Psychoacoustic masking analysis
4. APAA adversarial attack generation
5. Physical world simulation

For more advanced usage, see:
- scripts/demo.py - Full command-line interface
- scripts/evaluate.py - Comprehensive evaluation
- configs/default.yaml - Configuration options

Key features of APAA:
- Psychoacoustic constraints for imperceptibility
- Ensemble attacks for transferability
- EoT training for physical robustness
- Support for Whisper, Wav2Vec2, HuBERT
""")
    
    print("Done!")


if __name__ == "__main__":
    main()








