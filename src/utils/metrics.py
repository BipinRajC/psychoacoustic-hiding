"""
Evaluation metrics for adversarial audio attacks.
"""

import torch
import numpy as np
from typing import List, Optional, Union, Tuple
import jiwer


def compute_snr(
    original: torch.Tensor,
    adversarial: torch.Tensor,
) -> float:
    """
    Compute Signal-to-Noise Ratio between original and adversarial audio.
    
    SNR = 10 * log10(signal_power / noise_power)
    
    Args:
        original: Original clean audio
        adversarial: Adversarial audio
        
    Returns:
        SNR in dB
    """
    original = original.flatten()
    adversarial = adversarial.flatten()
    
    # Compute perturbation (noise)
    noise = adversarial - original
    
    # Compute powers
    signal_power = torch.sum(original ** 2)
    noise_power = torch.sum(noise ** 2)
    
    # Avoid division by zero
    if noise_power < 1e-10:
        return float('inf')
    
    snr = 10 * torch.log10(signal_power / noise_power)
    
    return snr.item()


def compute_wer(
    reference: str,
    hypothesis: str,
) -> float:
    """
    Compute Word Error Rate between reference and hypothesis.
    
    WER = (S + D + I) / N
    where S = substitutions, D = deletions, I = insertions, N = words in reference
    
    Args:
        reference: Ground truth transcription
        hypothesis: ASR output transcription
        
    Returns:
        WER as a float (0.0 to 1.0+)
    """
    # Normalize text
    reference = reference.lower().strip()
    hypothesis = hypothesis.lower().strip()
    
    if not reference:
        return 1.0 if hypothesis else 0.0
    
    wer = jiwer.wer(reference, hypothesis)
    
    return wer


def compute_attack_success_rate(
    target_phrase: str,
    transcriptions: List[str],
    threshold: float = 0.1,
) -> Tuple[float, List[bool]]:
    """
    Compute Attack Success Rate (ASR).
    
    An attack is successful if the transcription matches the target phrase
    within the WER threshold.
    
    Args:
        target_phrase: Target phrase the attack aims for
        transcriptions: List of ASR transcriptions
        threshold: WER threshold for success (default: 0.1 = 10%)
        
    Returns:
        Tuple of (success rate, list of per-sample success)
    """
    target = target_phrase.lower().strip()
    successes = []
    
    for trans in transcriptions:
        trans = trans.lower().strip()
        wer = compute_wer(target, trans)
        success = wer <= threshold
        successes.append(success)
    
    success_rate = sum(successes) / len(successes) if successes else 0.0
    
    return success_rate, successes


def compute_perturbation_norm(
    original: torch.Tensor,
    adversarial: torch.Tensor,
    norm_type: str = "l2",
) -> float:
    """
    Compute the norm of the perturbation.
    
    Args:
        original: Original audio
        adversarial: Adversarial audio
        norm_type: Type of norm ('l2', 'linf', 'l1')
        
    Returns:
        Perturbation norm
    """
    perturbation = (adversarial - original).flatten()
    
    if norm_type == "l2":
        norm = torch.norm(perturbation, p=2)
    elif norm_type == "linf":
        norm = torch.norm(perturbation, p=float('inf'))
    elif norm_type == "l1":
        norm = torch.norm(perturbation, p=1)
    else:
        raise ValueError(f"Unknown norm type: {norm_type}")
    
    return norm.item()


def compute_relative_perturbation(
    original: torch.Tensor,
    adversarial: torch.Tensor,
) -> float:
    """
    Compute relative perturbation magnitude.
    
    relative = ||perturbation||_2 / ||original||_2
    
    Args:
        original: Original audio
        adversarial: Adversarial audio
        
    Returns:
        Relative perturbation magnitude
    """
    perturbation = (adversarial - original).flatten()
    original_flat = original.flatten()
    
    pert_norm = torch.norm(perturbation, p=2)
    orig_norm = torch.norm(original_flat, p=2)
    
    if orig_norm < 1e-10:
        return float('inf')
    
    return (pert_norm / orig_norm).item()


def compute_pesq_score(
    original: torch.Tensor,
    degraded: torch.Tensor,
    sample_rate: int = 16000,
) -> float:
    """
    Compute PESQ (Perceptual Evaluation of Speech Quality) score.
    
    PESQ ranges from -0.5 to 4.5, higher is better.
    
    Args:
        original: Original clean audio
        degraded: Degraded/adversarial audio
        sample_rate: Sample rate (must be 8000 or 16000)
        
    Returns:
        PESQ score
    """
    try:
        from pesq import pesq
        
        # Convert to numpy
        if isinstance(original, torch.Tensor):
            original = original.squeeze().cpu().numpy()
        if isinstance(degraded, torch.Tensor):
            degraded = degraded.squeeze().cpu().numpy()
        
        # PESQ mode based on sample rate
        mode = 'wb' if sample_rate == 16000 else 'nb'
        
        score = pesq(sample_rate, original, degraded, mode)
        return score
        
    except ImportError:
        print("Warning: pesq package not installed. Returning -1.")
        return -1.0
    except Exception as e:
        print(f"Warning: PESQ computation failed: {e}")
        return -1.0


def compute_all_metrics(
    original: torch.Tensor,
    adversarial: torch.Tensor,
    original_transcription: str,
    adversarial_transcription: str,
    target_phrase: Optional[str] = None,
    sample_rate: int = 16000,
) -> dict:
    """
    Compute all evaluation metrics.
    
    Args:
        original: Original audio
        adversarial: Adversarial audio
        original_transcription: Transcription of original audio
        adversarial_transcription: Transcription of adversarial audio
        target_phrase: Target phrase for targeted attacks
        sample_rate: Audio sample rate
        
    Returns:
        Dictionary of all metrics
    """
    metrics = {
        "snr_db": compute_snr(original, adversarial),
        "l2_norm": compute_perturbation_norm(original, adversarial, "l2"),
        "linf_norm": compute_perturbation_norm(original, adversarial, "linf"),
        "relative_perturbation": compute_relative_perturbation(original, adversarial),
        "pesq": compute_pesq_score(original, adversarial, sample_rate),
    }
    
    # Compute WER for untargeted attack (how much transcription changed)
    metrics["wer_from_original"] = compute_wer(
        original_transcription, 
        adversarial_transcription
    )
    
    # For targeted attacks
    if target_phrase:
        metrics["wer_to_target"] = compute_wer(
            target_phrase, 
            adversarial_transcription
        )
        metrics["attack_success"] = metrics["wer_to_target"] <= 0.1
    
    return metrics








