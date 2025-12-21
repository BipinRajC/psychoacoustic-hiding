"""
Physical World Simulation Module for robust adversarial audio.

Simulates real-world acoustic conditions including:
1. Room Impulse Response (RIR) convolution
2. Speaker/Microphone transfer functions
3. Environmental noise
4. Reverberation and echo

Reference: Allen & Berkley, "Image method for efficiently simulating 
small-room acoustics", JASA 1979
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, List, Union
import math


class RoomImpulseResponse(nn.Module):
    """
    Simulates room acoustics using synthetic impulse responses.
    
    Based on the image-source method for room acoustics simulation.
    
    Args:
        sample_rate: Audio sample rate
        room_dims: Room dimensions (length, width, height) in meters
        source_pos: Source position (x, y, z) in meters
        mic_pos: Microphone position (x, y, z) in meters
        rt60: Reverberation time (T60) in seconds
        max_order: Maximum reflection order for image sources
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        room_dims: Tuple[float, float, float] = (5.0, 4.0, 3.0),
        source_pos: Optional[Tuple[float, float, float]] = None,
        mic_pos: Optional[Tuple[float, float, float]] = None,
        rt60: float = 0.3,
        max_order: int = 10,
    ):
        super().__init__()
        
        self.sample_rate = sample_rate
        self.room_dims = room_dims
        self.rt60 = rt60
        self.max_order = max_order
        
        # Default positions if not specified
        self.source_pos = source_pos or (room_dims[0] / 4, room_dims[1] / 2, 1.5)
        self.mic_pos = mic_pos or (3 * room_dims[0] / 4, room_dims[1] / 2, 1.5)
        
        # Generate RIR
        rir = self._generate_rir()
        self.register_buffer('rir', rir)
    
    def _generate_rir(self) -> torch.Tensor:
        """
        Generate room impulse response using simplified image-source method.
        
        Returns:
            RIR tensor
        """
        c = 343.0  # Speed of sound in m/s
        
        # Calculate absorption coefficient from RT60
        # Sabine formula: RT60 = 0.161 * V / (S * alpha)
        V = np.prod(self.room_dims)  # Room volume
        S = 2 * (self.room_dims[0] * self.room_dims[1] + 
                 self.room_dims[1] * self.room_dims[2] + 
                 self.room_dims[0] * self.room_dims[2])  # Surface area
        
        if self.rt60 > 0:
            alpha = min(0.161 * V / (S * self.rt60), 0.99)
        else:
            alpha = 0.99
        
        reflection_coef = np.sqrt(1 - alpha)
        
        # RIR length based on RT60
        rir_length = int(self.rt60 * self.sample_rate * 1.5)
        rir_length = max(rir_length, self.sample_rate // 10)  # At least 100ms
        
        rir = np.zeros(rir_length)
        
        # Direct path
        direct_dist = np.sqrt(sum((s - m) ** 2 for s, m in 
                                   zip(self.source_pos, self.mic_pos)))
        direct_delay = int(direct_dist / c * self.sample_rate)
        if direct_delay < rir_length:
            rir[direct_delay] = 1.0 / max(direct_dist, 0.1)
        
        # Image sources (simplified)
        for order in range(1, self.max_order + 1):
            # Generate image sources for this order
            for nx in range(-order, order + 1):
                for ny in range(-order, order + 1):
                    for nz in range(-order, order + 1):
                        if abs(nx) + abs(ny) + abs(nz) != order:
                            continue
                        
                        # Image source position
                        img_x = (1 - 2 * (nx % 2)) * self.source_pos[0] + nx * self.room_dims[0]
                        img_y = (1 - 2 * (ny % 2)) * self.source_pos[1] + ny * self.room_dims[1]
                        img_z = (1 - 2 * (nz % 2)) * self.source_pos[2] + nz * self.room_dims[2]
                        
                        # Distance and delay
                        dist = np.sqrt(
                            (img_x - self.mic_pos[0]) ** 2 +
                            (img_y - self.mic_pos[1]) ** 2 +
                            (img_z - self.mic_pos[2]) ** 2
                        )
                        delay = int(dist / c * self.sample_rate)
                        
                        if delay < rir_length:
                            # Attenuation from reflections and distance
                            atten = (reflection_coef ** order) / max(dist, 0.1)
                            rir[delay] += atten
        
        # Normalize
        rir = rir / (np.max(np.abs(rir)) + 1e-10)
        
        return torch.from_numpy(rir).float()
    
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Apply room impulse response to audio.
        
        Args:
            waveform: Input audio (batch, samples) or (samples,)
            
        Returns:
            Convolved audio
        """
        squeeze = False
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
            squeeze = True
        
        # Convolve with RIR
        rir = self.rir.to(waveform.device)
        
        # Use 1D convolution
        # Reshape for conv1d: (batch, 1, samples)
        waveform = waveform.unsqueeze(1)
        rir = rir.unsqueeze(0).unsqueeze(0)  # (1, 1, rir_len)
        
        # Pad to maintain length
        pad_len = rir.shape[-1] - 1
        waveform_padded = F.pad(waveform, (pad_len // 2, pad_len - pad_len // 2))
        
        output = F.conv1d(waveform_padded, rir)
        output = output.squeeze(1)
        
        # Trim to original length
        output = output[..., :waveform.shape[-1] - pad_len]
        
        if squeeze:
            output = output.squeeze(0)
        
        return output


class HardwareTransferFunction(nn.Module):
    """
    Simulates speaker and microphone frequency response.
    
    Models the non-flat frequency response of typical consumer audio hardware.
    
    Args:
        sample_rate: Audio sample rate
        speaker_type: Type of speaker ('phone', 'laptop', 'speaker')
        mic_type: Type of microphone ('phone', 'laptop', 'condenser')
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        speaker_type: str = 'speaker',
        mic_type: str = 'condenser',
    ):
        super().__init__()
        
        self.sample_rate = sample_rate
        self.speaker_type = speaker_type
        self.mic_type = mic_type
        
        # Generate transfer function
        tf = self._generate_transfer_function()
        self.register_buffer('transfer_function', tf)
    
    def _generate_transfer_function(self) -> torch.Tensor:
        """
        Generate combined speaker-microphone transfer function.
        
        Returns:
            Transfer function magnitude (n_freqs,)
        """
        n_fft = 2048
        n_freqs = n_fft // 2 + 1
        freqs = np.linspace(0, self.sample_rate / 2, n_freqs)
        
        # Speaker response (simplified model)
        speaker_tf = np.ones(n_freqs)
        
        if self.speaker_type == 'phone':
            # Phone speakers: weak bass, peak around 2-4 kHz
            speaker_tf *= 1 / (1 + (300 / (freqs + 1)) ** 2)  # High-pass
            speaker_tf *= 1 / (1 + ((freqs - 3000) / 2000) ** 2)  # Bandpass
        elif self.speaker_type == 'laptop':
            # Laptop speakers: slightly better bass
            speaker_tf *= 1 / (1 + (150 / (freqs + 1)) ** 2)
            speaker_tf *= 1 / (1 + ((freqs - 2500) / 3000) ** 2)
        else:  # 'speaker'
            # Full-range speaker: relatively flat
            speaker_tf *= 1 / (1 + (50 / (freqs + 1)) ** 2)
            speaker_tf *= 1 / (1 + (freqs / 15000) ** 4)
        
        # Microphone response
        mic_tf = np.ones(n_freqs)
        
        if self.mic_type == 'phone':
            # Phone mic: optimized for speech
            mic_tf *= 1 / (1 + (200 / (freqs + 1)) ** 2)
            mic_tf *= 1 / (1 + (freqs / 8000) ** 2)
        elif self.mic_type == 'laptop':
            mic_tf *= 1 / (1 + (100 / (freqs + 1)) ** 2)
            mic_tf *= 1 / (1 + (freqs / 10000) ** 2)
        else:  # 'condenser'
            # Condenser mic: relatively flat
            mic_tf *= 1 / (1 + (20 / (freqs + 1)) ** 2)
            mic_tf *= 1 / (1 + (freqs / 18000) ** 4)
        
        # Combined transfer function
        combined = speaker_tf * mic_tf
        combined = combined / (np.max(combined) + 1e-10)
        
        return torch.from_numpy(combined).float()
    
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Apply hardware transfer function.
        
        Args:
            waveform: Input audio
            
        Returns:
            Filtered audio
        """
        squeeze = False
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
            squeeze = True
        
        device = waveform.device
        n_fft = 2048
        hop_length = 512
        
        # STFT
        window = torch.hann_window(n_fft, device=device)
        stft = torch.stft(
            waveform,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            return_complex=True,
        )
        
        # Apply transfer function
        tf = self.transfer_function.to(device)
        stft = stft * tf.unsqueeze(0).unsqueeze(-1)
        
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


class EnvironmentalNoise(nn.Module):
    """
    Adds environmental noise to audio.
    
    Supports various noise types and SNR levels.
    
    Args:
        noise_type: Type of noise ('white', 'pink', 'babble', 'traffic')
        snr_range: Range of SNR levels (min, max) in dB
    """
    
    def __init__(
        self,
        noise_type: str = 'white',
        snr_range: Tuple[float, float] = (10, 30),
    ):
        super().__init__()
        
        self.noise_type = noise_type
        self.snr_range = snr_range
    
    def _generate_noise(
        self,
        length: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Generate noise signal.
        
        Args:
            length: Length of noise signal
            device: Target device
            
        Returns:
            Noise tensor
        """
        if self.noise_type == 'white':
            noise = torch.randn(length, device=device)
        
        elif self.noise_type == 'pink':
            # Pink noise: 1/f spectrum
            white = torch.randn(length, device=device)
            # Apply 1/f filter in frequency domain
            fft = torch.fft.rfft(white)
            freqs = torch.fft.rfftfreq(length, device=device)
            freqs[0] = 1  # Avoid division by zero
            fft = fft / torch.sqrt(freqs)
            noise = torch.fft.irfft(fft, n=length)
        
        elif self.noise_type == 'babble':
            # Babble noise: sum of multiple voices (simulated)
            noise = torch.zeros(length, device=device)
            for _ in range(10):
                # Random frequency modulated noise
                t = torch.linspace(0, 1, length, device=device)
                freq = torch.rand(1, device=device) * 200 + 100
                noise += torch.sin(2 * np.pi * freq * t + torch.rand(1, device=device) * 2 * np.pi)
            noise = noise / 10
            noise += torch.randn(length, device=device) * 0.1
        
        elif self.noise_type == 'traffic':
            # Traffic noise: low frequency rumble
            white = torch.randn(length, device=device)
            # Low-pass filter
            fft = torch.fft.rfft(white)
            freqs = torch.fft.rfftfreq(length, device=device)
            cutoff = 0.1  # Normalized cutoff
            fft = fft * torch.exp(-freqs / cutoff)
            noise = torch.fft.irfft(fft, n=length)
        
        else:
            noise = torch.randn(length, device=device)
        
        # Normalize
        noise = noise / (torch.max(torch.abs(noise)) + 1e-10)
        
        return noise
    
    def forward(
        self,
        waveform: torch.Tensor,
        snr: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Add noise to audio at specified SNR.
        
        Args:
            waveform: Input audio
            snr: Signal-to-noise ratio in dB (random if None)
            
        Returns:
            Noisy audio
        """
        squeeze = False
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
            squeeze = True
        
        device = waveform.device
        batch, length = waveform.shape
        
        # Random SNR if not specified
        if snr is None:
            snr = torch.rand(1, device=device) * (self.snr_range[1] - self.snr_range[0]) + self.snr_range[0]
            snr = snr.item()
        
        # Generate noise for each sample in batch
        noise = torch.stack([self._generate_noise(length, device) for _ in range(batch)])
        
        # Compute signal power
        signal_power = torch.mean(waveform ** 2, dim=-1, keepdim=True)
        noise_power = torch.mean(noise ** 2, dim=-1, keepdim=True)
        
        # Scale noise to achieve target SNR
        # SNR = 10 * log10(signal_power / noise_power)
        target_noise_power = signal_power / (10 ** (snr / 10))
        noise = noise * torch.sqrt(target_noise_power / (noise_power + 1e-10))
        
        # Add noise
        output = waveform + noise
        
        # Clamp to valid range
        output = torch.clamp(output, -1.0, 1.0)
        
        if squeeze:
            output = output.squeeze(0)
        
        return output


class PhysicalSimulator(nn.Module):
    """
    Complete physical world simulation pipeline.
    
    Combines room acoustics, hardware effects, and environmental noise
    for realistic over-the-air attack simulation.
    
    Args:
        sample_rate: Audio sample rate
        use_rir: Whether to apply room impulse response
        use_hardware: Whether to apply hardware transfer function
        use_noise: Whether to add environmental noise
        rir_params: Parameters for RIR simulation
        hardware_params: Parameters for hardware simulation
        noise_params: Parameters for noise addition
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        use_rir: bool = True,
        use_hardware: bool = True,
        use_noise: bool = True,
        rir_params: Optional[dict] = None,
        hardware_params: Optional[dict] = None,
        noise_params: Optional[dict] = None,
    ):
        super().__init__()
        
        self.sample_rate = sample_rate
        self.use_rir = use_rir
        self.use_hardware = use_hardware
        self.use_noise = use_noise
        
        # Initialize components
        if use_rir:
            rir_params = rir_params or {}
            self.rir = RoomImpulseResponse(sample_rate=sample_rate, **rir_params)
        
        if use_hardware:
            hardware_params = hardware_params or {}
            self.hardware = HardwareTransferFunction(sample_rate=sample_rate, **hardware_params)
        
        if use_noise:
            noise_params = noise_params or {}
            self.noise = EnvironmentalNoise(**noise_params)
    
    def forward(
        self,
        waveform: torch.Tensor,
        snr: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Apply complete physical simulation pipeline.
        
        Args:
            waveform: Input audio
            snr: SNR for noise addition
            
        Returns:
            Simulated audio
        """
        output = waveform
        
        # Apply room impulse response
        if self.use_rir:
            output = self.rir(output)
        
        # Apply hardware transfer function
        if self.use_hardware:
            output = self.hardware(output)
        
        # Add environmental noise
        if self.use_noise:
            output = self.noise(output, snr=snr)
        
        return output
    
    def sample_random_config(self) -> 'PhysicalSimulator':
        """
        Create a new simulator with random configuration.
        
        Used for Expectation over Transformation (EoT) training.
        
        Returns:
            New PhysicalSimulator with random parameters
        """
        # Random room dimensions
        room_dims = (
            np.random.uniform(3, 8),
            np.random.uniform(3, 6),
            np.random.uniform(2.5, 4),
        )
        
        # Random RT60
        rt60 = np.random.uniform(0.1, 0.6)
        
        # Random hardware types
        speaker_types = ['phone', 'laptop', 'speaker']
        mic_types = ['phone', 'laptop', 'condenser']
        
        # Random noise type and SNR
        noise_types = ['white', 'pink', 'babble', 'traffic']
        snr_range = (np.random.uniform(5, 15), np.random.uniform(20, 40))
        
        return PhysicalSimulator(
            sample_rate=self.sample_rate,
            use_rir=self.use_rir,
            use_hardware=self.use_hardware,
            use_noise=self.use_noise,
            rir_params={'room_dims': room_dims, 'rt60': rt60},
            hardware_params={
                'speaker_type': np.random.choice(speaker_types),
                'mic_type': np.random.choice(mic_types),
            },
            noise_params={
                'noise_type': np.random.choice(noise_types),
                'snr_range': snr_range,
            },
        )








