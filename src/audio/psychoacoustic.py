"""
Psychoacoustic Masking Module based on ISO/IEC 11172-3 (MPEG-1 Audio Layer III).

This module computes frequency-dependent masking thresholds to ensure that
adversarial perturbations remain below human auditory perception thresholds.

Reference: ISO/IEC 11172-3:1993 - Information technology — Coding of moving 
pictures and associated audio for digital storage media at up to about 
1.5 Mbit/s — Part 3: Audio
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional
import math


class PsychoacousticMasker(nn.Module):
    """
    Computes psychoacoustic masking thresholds based on ISO/IEC 11172-3.
    
    The masking model considers:
    1. Absolute threshold of hearing (ATH)
    2. Tonal maskers (narrowband signals)
    3. Noise maskers (wideband signals)
    4. Temporal masking (pre and post masking)
    
    Args:
        sample_rate: Audio sample rate (default: 16000)
        n_fft: FFT size (default: 2048)
        hop_length: Hop length for STFT (default: 512)
        n_bark: Number of Bark scale bands (default: 24)
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_bark: int = 24,
    ):
        super().__init__()
        
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_bark = n_bark
        self.n_freqs = n_fft // 2 + 1
        
        # Compute frequency bins
        self.register_buffer(
            'frequencies',
            torch.linspace(0, sample_rate / 2, self.n_freqs)
        )
        
        # Compute Bark scale mapping
        self.register_buffer(
            'bark_scale',
            self._hz_to_bark(self.frequencies)
        )
        
        # Compute absolute threshold of hearing
        self.register_buffer(
            'ath',
            self._compute_ath(self.frequencies)
        )
        
        # Spreading function for masking
        self.register_buffer(
            'spreading_matrix',
            self._compute_spreading_function()
        )
    
    def _hz_to_bark(self, freq: torch.Tensor) -> torch.Tensor:
        """
        Convert frequency in Hz to Bark scale.
        
        Bark = 13 * arctan(0.00076 * f) + 3.5 * arctan((f/7500)^2)
        
        Args:
            freq: Frequency in Hz
            
        Returns:
            Frequency in Bark scale
        """
        return 13 * torch.atan(0.00076 * freq) + 3.5 * torch.atan((freq / 7500) ** 2)
    
    def _bark_to_hz(self, bark: torch.Tensor) -> torch.Tensor:
        """
        Convert Bark scale to frequency in Hz (approximate inverse).
        
        Args:
            bark: Frequency in Bark scale
            
        Returns:
            Frequency in Hz
        """
        # Approximate inverse using Newton-Raphson or lookup
        # Using simplified approximation
        return 600 * torch.sinh(bark / 6)
    
    def _compute_ath(self, freq: torch.Tensor) -> torch.Tensor:
        """
        Compute Absolute Threshold of Hearing (ATH).
        
        ATH(f) = 3.64 * (f/1000)^-0.8 
                 - 6.5 * exp(-0.6 * (f/1000 - 3.3)^2) 
                 + 10^-3 * (f/1000)^4
        
        This represents the minimum audible sound level at each frequency.
        
        Args:
            freq: Frequency in Hz
            
        Returns:
            ATH in dB SPL
        """
        f_khz = freq / 1000.0
        f_khz = torch.clamp(f_khz, min=0.02)  # Avoid division by zero
        
        ath = (
            3.64 * torch.pow(f_khz, -0.8)
            - 6.5 * torch.exp(-0.6 * (f_khz - 3.3) ** 2)
            + 1e-3 * torch.pow(f_khz, 4)
        )
        
        # Clamp to reasonable range
        ath = torch.clamp(ath, min=-20, max=120)
        
        return ath
    
    def _compute_spreading_function(self) -> torch.Tensor:
        """
        Compute the spreading function matrix for masking.
        
        The spreading function models how a masker at one frequency
        affects the masking threshold at nearby frequencies.
        
        Returns:
            Spreading matrix of shape (n_bark, n_bark)
        """
        bark_centers = torch.linspace(0, self.n_bark - 1, self.n_bark)
        
        # Create meshgrid for pairwise distances
        i, j = torch.meshgrid(bark_centers, bark_centers, indexing='ij')
        delta_bark = i - j  # Distance in Bark
        
        # Spreading function (simplified model)
        # Lower slope: 27 dB/Bark, Upper slope: depends on level
        spreading = torch.zeros_like(delta_bark)
        
        # Upward spread (masker affects higher frequencies)
        mask_up = delta_bark > 0
        spreading[mask_up] = -27 * delta_bark[mask_up]
        
        # Downward spread (masker affects lower frequencies)
        mask_down = delta_bark < 0
        spreading[mask_down] = (-6 - 0.4 * bark_centers[None, :].expand_as(delta_bark)[mask_down]) * (-delta_bark[mask_down])
        
        # Convert to linear scale
        spreading = 10 ** (spreading / 10)
        
        return spreading
    
    def _compute_power_spectrum(
        self,
        waveform: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute power spectrum using STFT.
        
        Args:
            waveform: Audio waveform (batch, samples) or (samples,)
            
        Returns:
            Power spectrum (batch, n_freqs, n_frames)
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        
        # Compute STFT
        window = torch.hann_window(self.n_fft, device=waveform.device)
        stft = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=window,
            return_complex=True,
        )
        
        # Compute power spectrum
        power = torch.abs(stft) ** 2
        
        # Convert to dB
        power_db = 10 * torch.log10(power + 1e-10)
        
        return power_db
    
    def _find_tonal_maskers(
        self,
        power_spectrum: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Identify tonal (sinusoidal) components in the spectrum.
        
        Tonal maskers are identified as local spectral peaks that exceed
        their neighbors by a certain threshold.
        
        Args:
            power_spectrum: Power spectrum in dB
            
        Returns:
            Tuple of (tonal_flags, tonal_levels)
        """
        batch, n_freqs, n_frames = power_spectrum.shape
        
        # Pad for edge handling
        padded = torch.nn.functional.pad(power_spectrum, (0, 0, 1, 1), mode='replicate')
        
        # Find local maxima
        is_peak = (
            (power_spectrum > padded[:, :-2, :]) & 
            (power_spectrum > padded[:, 2:, :])
        )
        
        # Check if peak exceeds neighbors by 7 dB (tonal criterion)
        tonal_threshold = 7.0
        left_diff = power_spectrum - padded[:, :-2, :]
        right_diff = power_spectrum - padded[:, 2:, :]
        
        is_tonal = is_peak & (left_diff > tonal_threshold) & (right_diff > tonal_threshold)
        
        # Compute tonal masker levels (sum of peak and two neighbors)
        tonal_levels = torch.where(
            is_tonal,
            power_spectrum,
            torch.tensor(-100.0, device=power_spectrum.device)
        )
        
        return is_tonal, tonal_levels
    
    def _compute_masking_threshold(
        self,
        power_spectrum: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the global masking threshold.
        
        Combines:
        1. Absolute threshold of hearing
        2. Individual masking from tonal and noise maskers
        3. Global masking threshold (power sum)
        
        Args:
            power_spectrum: Power spectrum in dB
            
        Returns:
            Masking threshold in dB
        """
        batch, n_freqs, n_frames = power_spectrum.shape
        device = power_spectrum.device
        
        # Start with ATH
        ath = self.ath.view(1, -1, 1).expand(batch, -1, n_frames)
        
        # Find tonal maskers
        is_tonal, tonal_levels = self._find_tonal_maskers(power_spectrum)
        
        # Compute masking from each frequency bin
        # Simplified: use spreading function on entire spectrum
        
        # Map frequencies to Bark bands
        bark_indices = torch.clamp(
            (self.bark_scale * self.n_bark / self.bark_scale.max()).long(),
            0, self.n_bark - 1
        )
        
        # Aggregate power in Bark bands
        bark_power = torch.zeros(batch, self.n_bark, n_frames, device=device)
        for i in range(self.n_bark):
            mask = bark_indices == i
            if mask.any():
                bark_power[:, i, :] = power_spectrum[:, mask, :].max(dim=1)[0]
        
        # Apply spreading function
        # bark_power: (batch, n_bark, n_frames)
        # spreading: (n_bark, n_bark)
        spread_power = torch.einsum('ij,bjt->bit', self.spreading_matrix, 10 ** (bark_power / 10))
        spread_power_db = 10 * torch.log10(spread_power + 1e-10)
        
        # Map back to frequency bins
        masking_from_spread = spread_power_db[:, bark_indices, :]
        
        # Offset for masking (tonal maskers have less masking than noise)
        # Simplified offset: -6 dB for tonal, -2 dB for noise
        offset = torch.where(is_tonal, torch.tensor(-14.5, device=device), torch.tensor(-5.5, device=device))
        masking_from_spread = masking_from_spread + offset
        
        # Combine ATH and masking threshold (power sum)
        ath_linear = 10 ** (ath / 10)
        masking_linear = 10 ** (masking_from_spread / 10)
        
        global_threshold_linear = ath_linear + masking_linear
        global_threshold_db = 10 * torch.log10(global_threshold_linear + 1e-10)
        
        return global_threshold_db
    
    def forward(
        self,
        waveform: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute psychoacoustic masking threshold for audio.
        
        Args:
            waveform: Audio waveform (batch, samples) or (samples,)
            
        Returns:
            Masking threshold (batch, n_freqs, n_frames) in dB
        """
        # Compute power spectrum
        power_spectrum = self._compute_power_spectrum(waveform)
        
        # Compute masking threshold
        threshold = self._compute_masking_threshold(power_spectrum)
        
        return threshold
    
    def compute_masking_bound(
        self,
        waveform: torch.Tensor,
        margin_db: float = 0.0,
    ) -> torch.Tensor:
        """
        Compute the maximum perturbation magnitude that remains imperceptible.
        
        Args:
            waveform: Audio waveform
            margin_db: Safety margin below threshold (positive = more conservative)
            
        Returns:
            Maximum perturbation magnitude per frequency bin
        """
        threshold_db = self.forward(waveform)
        
        # Apply margin
        threshold_db = threshold_db - margin_db
        
        # Convert to linear amplitude
        threshold_linear = 10 ** (threshold_db / 20)
        
        return threshold_linear
    
    def project_perturbation(
        self,
        perturbation: torch.Tensor,
        original_waveform: torch.Tensor,
        margin_db: float = 3.0,
    ) -> torch.Tensor:
        """
        Project perturbation to satisfy psychoacoustic constraints.
        
        Args:
            perturbation: Perturbation in time domain
            original_waveform: Original clean audio
            margin_db: Safety margin below threshold
            
        Returns:
            Projected perturbation that satisfies masking constraints
        """
        device = perturbation.device
        orig_dim = perturbation.dim()
        
        if perturbation.dim() == 1:
            perturbation = perturbation.unsqueeze(0)
        if original_waveform.dim() == 1:
            original_waveform = original_waveform.unsqueeze(0)
        
        # Ensure both have same batch dimension
        if perturbation.dim() != original_waveform.dim():
            if perturbation.dim() < original_waveform.dim():
                perturbation = perturbation.unsqueeze(0)
            else:
                original_waveform = original_waveform.unsqueeze(0)
        
        # Compute masking bound from original audio
        mask_bound = self.compute_masking_bound(original_waveform, margin_db)
        
        # Transform perturbation to frequency domain
        window = torch.hann_window(self.n_fft, device=device)
        pert_stft = torch.stft(
            perturbation,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=window,
            return_complex=True,
        )
        
        # Get magnitude and phase
        pert_mag = torch.abs(pert_stft)
        pert_phase = torch.angle(pert_stft)
        
        # Ensure mask_bound has same number of time frames as pert_stft
        # mask_bound: [batch, n_freqs, n_frames_mask]
        # pert_mag: [batch, n_freqs, n_frames_stft]
        if mask_bound.shape[-1] != pert_mag.shape[-1]:
            # Interpolate mask_bound to match pert_stft frames
            if mask_bound.shape[-1] > pert_mag.shape[-1]:
                mask_bound = mask_bound[..., :pert_mag.shape[-1]]
            else:
                # Pad mask_bound
                pad_size = pert_mag.shape[-1] - mask_bound.shape[-1]
                mask_bound = torch.nn.functional.pad(mask_bound, (0, pad_size), mode='replicate')
        
        # Clip magnitude to masking bound
        pert_mag_clipped = torch.minimum(pert_mag, mask_bound)
        
        # Reconstruct
        pert_stft_clipped = pert_mag_clipped * torch.exp(1j * pert_phase)
        
        # Inverse STFT
        projected = torch.istft(
            pert_stft_clipped,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=window,
            length=perturbation.shape[-1],
        )
        
        # Return with original dimensionality
        if orig_dim == 1:
            return projected.squeeze()
        return projected


class AdaptivePsychoacousticMasker(PsychoacousticMasker):
    """
    Adaptive psychoacoustic masker with dynamic threshold adjustment.
    
    Extends the base masker with:
    1. Temporal adaptation based on attack progress
    2. Frequency-band specific learning rates
    3. Dynamic margin adjustment
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_bark: int = 24,
        initial_margin: float = 6.0,
        min_margin: float = 0.0,
    ):
        super().__init__(sample_rate, n_fft, hop_length, n_bark)
        
        self.initial_margin = initial_margin
        self.min_margin = min_margin
        self.current_margin = initial_margin
        
        # Per-frequency band adaptation weights
        self.register_buffer(
            'band_weights',
            torch.ones(self.n_bark)
        )
    
    def update_margin(self, iteration: int, max_iterations: int) -> None:
        """
        Update margin based on optimization progress.
        
        Starts conservative and becomes more aggressive as optimization proceeds.
        
        Args:
            iteration: Current iteration
            max_iterations: Total iterations
        """
        progress = iteration / max_iterations
        # Cosine annealing from initial to min margin
        self.current_margin = (
            self.min_margin + 
            0.5 * (self.initial_margin - self.min_margin) * 
            (1 + math.cos(math.pi * progress))
        )
    
    def compute_adaptive_bound(
        self,
        waveform: torch.Tensor,
        iteration: int = 0,
        max_iterations: int = 500,
    ) -> torch.Tensor:
        """
        Compute adaptive masking bound.
        
        Args:
            waveform: Audio waveform
            iteration: Current optimization iteration
            max_iterations: Total iterations
            
        Returns:
            Adaptive perturbation bound
        """
        self.update_margin(iteration, max_iterations)
        return self.compute_masking_bound(waveform, self.current_margin)








