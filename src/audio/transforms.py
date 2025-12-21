"""
Audio transformation utilities for data augmentation and attack robustness.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, List, Union


class AudioTransforms(nn.Module):
    """
    Collection of audio transformations for training robust adversarial examples.
    
    Supports:
    - Time stretching
    - Pitch shifting
    - Volume changes
    - Resampling
    - Filtering
    """
    
    def __init__(self, sample_rate: int = 16000):
        super().__init__()
        self.sample_rate = sample_rate
    
    def time_stretch(
        self,
        waveform: torch.Tensor,
        rate: float = 1.0,
    ) -> torch.Tensor:
        """
        Apply time stretching without changing pitch.
        
        Args:
            waveform: Input audio
            rate: Stretch rate (>1 = slower, <1 = faster)
            
        Returns:
            Time-stretched audio
        """
        if rate == 1.0:
            return waveform
        
        squeeze = waveform.dim() == 1
        if squeeze:
            waveform = waveform.unsqueeze(0)
        
        # Use phase vocoder for time stretching
        n_fft = 2048
        hop_length = 512
        
        device = waveform.device
        window = torch.hann_window(n_fft, device=device)
        
        # STFT
        stft = torch.stft(
            waveform,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            return_complex=True,
        )
        
        # Interpolate magnitude and phase
        n_frames = stft.shape[-1]
        new_n_frames = int(n_frames / rate)
        
        # Interpolate
        stft_interp = F.interpolate(
            stft.abs().unsqueeze(1),
            size=(stft.shape[1], new_n_frames),
            mode='bilinear',
            align_corners=False,
        ).squeeze(1)
        
        # Reconstruct with original phase pattern (simplified)
        phase = torch.angle(stft)
        phase_interp = F.interpolate(
            phase.unsqueeze(1),
            size=(phase.shape[1], new_n_frames),
            mode='nearest',
        ).squeeze(1)
        
        stft_stretched = stft_interp * torch.exp(1j * phase_interp)
        
        # ISTFT
        output = torch.istft(
            stft_stretched,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
        )
        
        if squeeze:
            output = output.squeeze(0)
        
        return output
    
    def pitch_shift(
        self,
        waveform: torch.Tensor,
        semitones: float = 0.0,
    ) -> torch.Tensor:
        """
        Shift pitch by specified semitones.
        
        Args:
            waveform: Input audio
            semitones: Number of semitones to shift
            
        Returns:
            Pitch-shifted audio
        """
        if semitones == 0:
            return waveform
        
        # Pitch shift = time stretch + resample
        rate = 2 ** (semitones / 12)
        
        # Time stretch
        stretched = self.time_stretch(waveform, rate)
        
        # Resample to original length
        original_length = waveform.shape[-1]
        current_length = stretched.shape[-1]
        
        if current_length != original_length:
            stretched = F.interpolate(
                stretched.unsqueeze(0).unsqueeze(0) if stretched.dim() == 1 
                else stretched.unsqueeze(1),
                size=original_length,
                mode='linear',
                align_corners=False,
            )
            if waveform.dim() == 1:
                stretched = stretched.squeeze(0).squeeze(0)
            else:
                stretched = stretched.squeeze(1)
        
        return stretched
    
    def change_volume(
        self,
        waveform: torch.Tensor,
        gain_db: float = 0.0,
    ) -> torch.Tensor:
        """
        Change volume by specified dB.
        
        Args:
            waveform: Input audio
            gain_db: Gain in dB
            
        Returns:
            Volume-adjusted audio
        """
        gain_linear = 10 ** (gain_db / 20)
        output = waveform * gain_linear
        return torch.clamp(output, -1.0, 1.0)
    
    def add_reverb(
        self,
        waveform: torch.Tensor,
        decay: float = 0.5,
        delay_ms: float = 50,
    ) -> torch.Tensor:
        """
        Add simple reverb effect.
        
        Args:
            waveform: Input audio
            decay: Decay factor for echoes
            delay_ms: Delay between echoes in milliseconds
            
        Returns:
            Reverberant audio
        """
        squeeze = waveform.dim() == 1
        if squeeze:
            waveform = waveform.unsqueeze(0)
        
        delay_samples = int(delay_ms * self.sample_rate / 1000)
        
        output = waveform.clone()
        
        # Add multiple echoes
        for i in range(1, 6):
            echo_delay = i * delay_samples
            echo_gain = decay ** i
            
            if echo_delay < waveform.shape[-1]:
                padded = F.pad(waveform, (echo_delay, 0))[..., :waveform.shape[-1]]
                output = output + echo_gain * padded
        
        # Normalize
        max_val = torch.max(torch.abs(output))
        if max_val > 1.0:
            output = output / max_val
        
        if squeeze:
            output = output.squeeze(0)
        
        return output
    
    def lowpass_filter(
        self,
        waveform: torch.Tensor,
        cutoff_hz: float = 4000,
    ) -> torch.Tensor:
        """
        Apply lowpass filter.
        
        Args:
            waveform: Input audio
            cutoff_hz: Cutoff frequency in Hz
            
        Returns:
            Filtered audio
        """
        squeeze = waveform.dim() == 1
        if squeeze:
            waveform = waveform.unsqueeze(0)
        
        device = waveform.device
        n_fft = 2048
        hop_length = 512
        
        window = torch.hann_window(n_fft, device=device)
        
        # STFT
        stft = torch.stft(
            waveform,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            return_complex=True,
        )
        
        # Create lowpass filter
        n_freqs = stft.shape[1]
        freqs = torch.linspace(0, self.sample_rate / 2, n_freqs, device=device)
        filter_mask = (freqs <= cutoff_hz).float()
        
        # Smooth transition
        transition_width = cutoff_hz * 0.1
        transition_mask = torch.exp(-((freqs - cutoff_hz) / transition_width) ** 2)
        filter_mask = torch.maximum(filter_mask, transition_mask * (freqs > cutoff_hz).float())
        
        # Apply filter
        stft = stft * filter_mask.unsqueeze(0).unsqueeze(-1)
        
        # ISTFT
        output = torch.istft(
            stft,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            length=waveform.shape[-1],
        )
        
        if squeeze:
            output = output.squeeze(0)
        
        return output
    
    def highpass_filter(
        self,
        waveform: torch.Tensor,
        cutoff_hz: float = 100,
    ) -> torch.Tensor:
        """
        Apply highpass filter.
        
        Args:
            waveform: Input audio
            cutoff_hz: Cutoff frequency in Hz
            
        Returns:
            Filtered audio
        """
        squeeze = waveform.dim() == 1
        if squeeze:
            waveform = waveform.unsqueeze(0)
        
        device = waveform.device
        n_fft = 2048
        hop_length = 512
        
        window = torch.hann_window(n_fft, device=device)
        
        # STFT
        stft = torch.stft(
            waveform,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            return_complex=True,
        )
        
        # Create highpass filter
        n_freqs = stft.shape[1]
        freqs = torch.linspace(0, self.sample_rate / 2, n_freqs, device=device)
        filter_mask = (freqs >= cutoff_hz).float()
        
        # Smooth transition
        transition_width = cutoff_hz * 0.2
        transition_mask = 1 - torch.exp(-((freqs - cutoff_hz) / transition_width) ** 2)
        filter_mask = torch.minimum(filter_mask, transition_mask + (freqs >= cutoff_hz).float())
        
        # Apply filter
        stft = stft * filter_mask.unsqueeze(0).unsqueeze(-1)
        
        # ISTFT
        output = torch.istft(
            stft,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            length=waveform.shape[-1],
        )
        
        if squeeze:
            output = output.squeeze(0)
        
        return output
    
    def random_transform(
        self,
        waveform: torch.Tensor,
        p: float = 0.5,
    ) -> torch.Tensor:
        """
        Apply random transformations for data augmentation.
        
        Args:
            waveform: Input audio
            p: Probability of applying each transform
            
        Returns:
            Transformed audio
        """
        output = waveform
        
        # Random time stretch
        if torch.rand(1).item() < p:
            rate = torch.rand(1).item() * 0.2 + 0.9  # 0.9 to 1.1
            output = self.time_stretch(output, rate)
        
        # Random pitch shift
        if torch.rand(1).item() < p:
            semitones = (torch.rand(1).item() - 0.5) * 2  # -1 to 1
            output = self.pitch_shift(output, semitones)
        
        # Random volume
        if torch.rand(1).item() < p:
            gain_db = (torch.rand(1).item() - 0.5) * 6  # -3 to 3 dB
            output = self.change_volume(output, gain_db)
        
        # Random filtering
        if torch.rand(1).item() < p:
            cutoff = torch.rand(1).item() * 3000 + 3000  # 3000 to 6000 Hz
            output = self.lowpass_filter(output, cutoff)
        
        return output


class ExpectationOverTransformation(nn.Module):
    """
    Expectation over Transformation (EoT) for robust adversarial examples.
    
    Samples multiple transformations during optimization to create
    adversarial examples that are robust to various distortions.
    
    Reference: Athalye et al., "Synthesizing Robust Adversarial Examples", ICML 2018
    
    Args:
        sample_rate: Audio sample rate
        n_samples: Number of transformation samples per forward pass
        physical_sim: Physical simulator for acoustic transformations
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        n_samples: int = 10,
        use_physical_sim: bool = True,
        use_audio_transforms: bool = True,
    ):
        super().__init__()
        
        self.sample_rate = sample_rate
        self.n_samples = n_samples
        self.use_physical_sim = use_physical_sim
        self.use_audio_transforms = use_audio_transforms
        
        self.audio_transforms = AudioTransforms(sample_rate)
        
        # Import here to avoid circular dependency
        if use_physical_sim:
            from .physical_sim import PhysicalSimulator
            self.physical_sim = PhysicalSimulator(sample_rate=sample_rate)
    
    def forward(
        self,
        waveform: torch.Tensor,
    ) -> List[torch.Tensor]:
        """
        Generate multiple transformed versions of input.
        
        Args:
            waveform: Input audio
            
        Returns:
            List of transformed audio tensors
        """
        transformed = []
        
        for _ in range(self.n_samples):
            output = waveform.clone()
            
            # Apply audio transforms
            if self.use_audio_transforms:
                output = self.audio_transforms.random_transform(output, p=0.3)
            
            # Apply physical simulation
            if self.use_physical_sim:
                # Sample random physical configuration
                sim = self.physical_sim.sample_random_config()
                sim = sim.to(waveform.device)
                output = sim(output)
            
            transformed.append(output)
        
        return transformed
    
    def compute_expected_loss(
        self,
        waveform: torch.Tensor,
        loss_fn: callable,
    ) -> torch.Tensor:
        """
        Compute expected loss over transformations.
        
        Args:
            waveform: Input audio
            loss_fn: Loss function to apply to each transformed sample
            
        Returns:
            Expected (mean) loss
        """
        transformed = self.forward(waveform)
        
        losses = []
        for t in transformed:
            loss = loss_fn(t)
            losses.append(loss)
        
        return torch.stack(losses).mean()








