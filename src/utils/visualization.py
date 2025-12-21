"""
Visualization utilities for APAA analysis.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List
import os


def plot_waveforms(
    original: torch.Tensor,
    adversarial: torch.Tensor,
    sample_rate: int = 16000,
    title: str = "Waveform Comparison",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 8),
) -> plt.Figure:
    """
    Plot original and adversarial waveforms with perturbation.
    
    Args:
        original: Original audio tensor
        adversarial: Adversarial audio tensor
        sample_rate: Audio sample rate
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    original = original.squeeze().cpu().numpy()
    adversarial = adversarial.squeeze().cpu().numpy()
    perturbation = adversarial - original
    
    time = np.arange(len(original)) / sample_rate
    
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    
    # Original
    axes[0].plot(time, original, 'b-', linewidth=0.5, alpha=0.8)
    axes[0].set_ylabel('Amplitude')
    axes[0].set_title('Original Audio')
    axes[0].set_ylim(-1.1, 1.1)
    axes[0].grid(True, alpha=0.3)
    
    # Adversarial
    axes[1].plot(time, adversarial, 'r-', linewidth=0.5, alpha=0.8)
    axes[1].set_ylabel('Amplitude')
    axes[1].set_title('Adversarial Audio')
    axes[1].set_ylim(-1.1, 1.1)
    axes[1].grid(True, alpha=0.3)
    
    # Perturbation
    axes[2].plot(time, perturbation, 'g-', linewidth=0.5, alpha=0.8)
    axes[2].set_ylabel('Amplitude')
    axes[2].set_xlabel('Time (s)')
    axes[2].set_title(f'Perturbation (max: {np.max(np.abs(perturbation)):.4f})')
    axes[2].grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_spectrograms(
    original: torch.Tensor,
    adversarial: torch.Tensor,
    sample_rate: int = 16000,
    n_fft: int = 2048,
    hop_length: int = 512,
    title: str = "Spectrogram Comparison",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 10),
) -> plt.Figure:
    """
    Plot spectrograms of original, adversarial, and difference.
    
    Args:
        original: Original audio tensor
        adversarial: Adversarial audio tensor
        sample_rate: Audio sample rate
        n_fft: FFT size
        hop_length: Hop length
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    original = original.squeeze().cpu()
    adversarial = adversarial.squeeze().cpu()
    
    # Compute spectrograms
    window = torch.hann_window(n_fft)
    
    orig_stft = torch.stft(original, n_fft, hop_length, window=window, return_complex=True)
    adv_stft = torch.stft(adversarial, n_fft, hop_length, window=window, return_complex=True)
    
    orig_mag = torch.abs(orig_stft).numpy()
    adv_mag = torch.abs(adv_stft).numpy()
    diff_mag = np.abs(adv_mag - orig_mag)
    
    # Convert to dB
    orig_db = 20 * np.log10(orig_mag + 1e-10)
    adv_db = 20 * np.log10(adv_mag + 1e-10)
    diff_db = 20 * np.log10(diff_mag + 1e-10)
    
    # Time and frequency axes
    times = np.arange(orig_db.shape[1]) * hop_length / sample_rate
    freqs = np.arange(orig_db.shape[0]) * sample_rate / n_fft
    
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    
    vmin, vmax = -80, 0
    
    # Original
    im0 = axes[0].pcolormesh(times, freqs, orig_db, shading='auto', 
                              vmin=vmin, vmax=vmax, cmap='viridis')
    axes[0].set_ylabel('Frequency (Hz)')
    axes[0].set_title('Original Spectrogram')
    plt.colorbar(im0, ax=axes[0], label='dB')
    
    # Adversarial
    im1 = axes[1].pcolormesh(times, freqs, adv_db, shading='auto',
                              vmin=vmin, vmax=vmax, cmap='viridis')
    axes[1].set_ylabel('Frequency (Hz)')
    axes[1].set_title('Adversarial Spectrogram')
    plt.colorbar(im1, ax=axes[1], label='dB')
    
    # Difference
    im2 = axes[2].pcolormesh(times, freqs, diff_db, shading='auto',
                              vmin=-60, vmax=0, cmap='hot')
    axes[2].set_ylabel('Frequency (Hz)')
    axes[2].set_xlabel('Time (s)')
    axes[2].set_title('Perturbation Spectrogram')
    plt.colorbar(im2, ax=axes[2], label='dB')
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_attack_progress(
    losses: List[float],
    snrs: Optional[List[float]] = None,
    title: str = "Attack Progress",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 5),
) -> plt.Figure:
    """
    Plot attack optimization progress.
    
    Args:
        losses: List of loss values per iteration
        snrs: List of SNR values per iteration
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    n_subplots = 2 if snrs else 1
    fig, axes = plt.subplots(1, n_subplots, figsize=figsize)
    
    if n_subplots == 1:
        axes = [axes]
    
    iterations = range(len(losses))
    
    # Loss plot
    axes[0].plot(iterations, losses, 'b-', linewidth=1)
    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Attack Loss')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_yscale('log')
    
    # SNR plot
    if snrs:
        axes[1].plot(iterations, snrs, 'g-', linewidth=1)
        axes[1].set_xlabel('Iteration')
        axes[1].set_ylabel('SNR (dB)')
        axes[1].set_title('Signal-to-Noise Ratio')
        axes[1].grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_masking_threshold(
    audio: torch.Tensor,
    masker,
    sample_rate: int = 16000,
    title: str = "Psychoacoustic Masking Threshold",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6),
) -> plt.Figure:
    """
    Plot the psychoacoustic masking threshold.
    
    Args:
        audio: Audio tensor
        masker: PsychoacousticMasker instance
        sample_rate: Audio sample rate
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    audio = audio.squeeze()
    
    # Compute threshold
    with torch.no_grad():
        threshold = masker(audio.unsqueeze(0))
    
    threshold = threshold.squeeze().cpu().numpy()
    
    # Time and frequency axes
    n_frames = threshold.shape[1]
    n_freqs = threshold.shape[0]
    
    times = np.arange(n_frames) * masker.hop_length / sample_rate
    freqs = np.linspace(0, sample_rate / 2, n_freqs)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    im = ax.pcolormesh(times, freqs, threshold, shading='auto', cmap='viridis')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Frequency (Hz)')
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label='Threshold (dB)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def create_attack_report(
    original: torch.Tensor,
    adversarial: torch.Tensor,
    attack_info: dict,
    sample_rate: int = 16000,
    output_dir: str = "attack_report",
) -> None:
    """
    Create a comprehensive attack report with visualizations.
    
    Args:
        original: Original audio
        adversarial: Adversarial audio
        attack_info: Dictionary with attack information
        sample_rate: Audio sample rate
        output_dir: Output directory for report
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Waveform comparison
    plot_waveforms(
        original, adversarial, sample_rate,
        title="Waveform Comparison",
        save_path=os.path.join(output_dir, "waveforms.png")
    )
    plt.close()
    
    # Spectrogram comparison
    plot_spectrograms(
        original, adversarial, sample_rate,
        title="Spectrogram Comparison",
        save_path=os.path.join(output_dir, "spectrograms.png")
    )
    plt.close()
    
    # Attack progress
    if 'losses' in attack_info:
        plot_attack_progress(
            attack_info['losses'],
            attack_info.get('snrs'),
            title="Attack Optimization Progress",
            save_path=os.path.join(output_dir, "progress.png")
        )
        plt.close()
    
    # Save text report
    report_path = os.path.join(output_dir, "report.txt")
    with open(report_path, 'w') as f:
        f.write("APAA Attack Report\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Target phrase: {attack_info.get('target_text', 'N/A')}\n")
        f.write(f"Final SNR: {attack_info.get('final_snr', 'N/A'):.2f} dB\n")
        f.write(f"Best loss: {attack_info.get('best_loss', 'N/A'):.4f}\n")
        f.write(f"Iterations: {attack_info.get('num_iterations', 'N/A')}\n")
        f.write(f"Epsilon: {attack_info.get('epsilon', 'N/A')}\n\n")
        
        f.write("Transcriptions:\n")
        for key, trans in attack_info.get('transcriptions', {}).items():
            f.write(f"  {key}: {trans}\n")
    
    print(f"Report saved to: {output_dir}")








