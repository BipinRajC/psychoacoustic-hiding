"""
Audio utility functions for loading, saving, and processing audio.
"""

import torch
import torchaudio
import numpy as np
from typing import Tuple, Optional, Union
import os
import subprocess
import tempfile
from scipy.io import wavfile


def _convert_to_wav_ffmpeg(input_path: str, output_path: str) -> bool:
    """Convert any audio format to WAV using ffmpeg."""
    try:
        result = subprocess.run(
            ['ffmpeg', '-y', '-i', input_path, '-ar', '16000', '-ac', '1', '-f', 'wav', output_path],
            capture_output=True,
            timeout=30
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def load_audio(
    path: str,
    sample_rate: int = 16000,
    mono: bool = True,
    normalize: bool = True,
) -> Tuple[torch.Tensor, int]:
    """
    Load audio file and resample if necessary.
    Supports WAV, MP3, FLAC, OGG, WebM, and other formats via ffmpeg.
    
    Args:
        path: Path to audio file
        sample_rate: Target sample rate (default: 16000 for ASR)
        mono: Convert to mono if True
        normalize: Normalize audio to [-1, 1] range
        
    Returns:
        Tuple of (audio tensor, sample rate)
    """
    waveform = None
    sr = sample_rate
    
    # Try multiple loading methods
    methods_tried = []
    
    # Method 1: Try torchaudio with soundfile backend
    try:
        torchaudio.set_audio_backend("soundfile")
        waveform, sr = torchaudio.load(path)
        methods_tried.append("torchaudio-soundfile")
    except Exception as e1:
        methods_tried.append(f"torchaudio-soundfile failed: {e1}")
        
        # Method 2: Try torchaudio with sox backend
        try:
            torchaudio.set_audio_backend("sox_io")
            waveform, sr = torchaudio.load(path)
            methods_tried.append("torchaudio-sox")
        except Exception as e2:
            methods_tried.append(f"torchaudio-sox failed: {e2}")
            
            # Method 3: Try soundfile directly
            try:
                import soundfile as sf
                data, sr = sf.read(path)
                if len(data.shape) == 1:
                    waveform = torch.from_numpy(data.astype(np.float32)).unsqueeze(0)
                else:
                    waveform = torch.from_numpy(data.astype(np.float32).T)
                methods_tried.append("soundfile")
            except Exception as e3:
                methods_tried.append(f"soundfile failed: {e3}")
                
                # Method 4: Try scipy for WAV files
                try:
                    sr, data = wavfile.read(path)
                    # Convert to float32 and normalize
                    if data.dtype == np.int16:
                        data = data.astype(np.float32) / 32768.0
                    elif data.dtype == np.int32:
                        data = data.astype(np.float32) / 2147483648.0
                    elif data.dtype == np.uint8:
                        data = (data.astype(np.float32) - 128) / 128.0
                    else:
                        data = data.astype(np.float32)
                    
                    if len(data.shape) == 2:
                        waveform = torch.from_numpy(data.T)
                    else:
                        waveform = torch.from_numpy(data).unsqueeze(0)
                    methods_tried.append("scipy")
                except Exception as e4:
                    methods_tried.append(f"scipy failed: {e4}")
                    
                    # Method 5: Use ffmpeg to convert to WAV first
                    try:
                        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                            tmp_path = tmp.name
                        
                        if _convert_to_wav_ffmpeg(path, tmp_path):
                            sr, data = wavfile.read(tmp_path)
                            if data.dtype == np.int16:
                                data = data.astype(np.float32) / 32768.0
                            else:
                                data = data.astype(np.float32)
                            
                            if len(data.shape) == 2:
                                waveform = torch.from_numpy(data.T)
                            else:
                                waveform = torch.from_numpy(data).unsqueeze(0)
                            methods_tried.append("ffmpeg-convert")
                        
                        # Clean up temp file
                        if os.path.exists(tmp_path):
                            os.unlink(tmp_path)
                    except Exception as e5:
                        methods_tried.append(f"ffmpeg failed: {e5}")
    
    if waveform is None:
        raise RuntimeError(f"Could not load audio file: {path}. Methods tried: {methods_tried}")
    
    # Ensure float32
    waveform = waveform.float()
    
    # Convert to mono if needed
    if mono and waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    
    # Resample if needed
    if sr != sample_rate:
        resampler = torchaudio.transforms.Resample(sr, sample_rate)
        waveform = resampler(waveform)
    
    # Normalize
    if normalize:
        waveform = normalize_audio(waveform)
    
    return waveform, sample_rate


def save_audio(
    waveform: torch.Tensor,
    path: str,
    sample_rate: int = 16000,
) -> None:
    """
    Save audio tensor to file using scipy (more reliable).
    
    Args:
        waveform: Audio tensor (channels, samples) or (samples,)
        path: Output path
        sample_rate: Sample rate
    """
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    
    # Clamp to valid range
    waveform = torch.clamp(waveform, -1.0, 1.0)
    
    # Convert to numpy and save with scipy (more reliable than torchaudio)
    audio_np = waveform.squeeze().cpu().numpy()
    
    # Convert to int16 for wav file
    audio_int16 = (audio_np * 32767).astype(np.int16)
    
    wavfile.write(path, sample_rate, audio_int16)


def normalize_audio(waveform: torch.Tensor, target_db: float = -20.0) -> torch.Tensor:
    """
    Normalize audio to target dB level.
    
    Args:
        waveform: Audio tensor
        target_db: Target RMS level in dB
        
    Returns:
        Normalized audio tensor
    """
    # Compute current RMS
    rms = torch.sqrt(torch.mean(waveform ** 2))
    
    if rms > 0:
        # Convert target dB to linear
        target_rms = 10 ** (target_db / 20)
        waveform = waveform * (target_rms / rms)
    
    # Clamp to prevent clipping
    waveform = torch.clamp(waveform, -1.0, 1.0)
    
    return waveform


def compute_stft(
    waveform: torch.Tensor,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: Optional[int] = None,
    window: str = "hann",
) -> torch.Tensor:
    """
    Compute Short-Time Fourier Transform.
    
    Args:
        waveform: Audio tensor (batch, samples) or (samples,)
        n_fft: FFT size
        hop_length: Hop length
        win_length: Window length (default: n_fft)
        window: Window type
        
    Returns:
        Complex STFT tensor
    """
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    
    win_length = win_length or n_fft
    
    # Create window
    if window == "hann":
        win = torch.hann_window(win_length, device=waveform.device)
    else:
        win = torch.ones(win_length, device=waveform.device)
    
    stft = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=win,
        return_complex=True,
    )
    
    return stft


def compute_istft(
    stft: torch.Tensor,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: Optional[int] = None,
    length: Optional[int] = None,
) -> torch.Tensor:
    """
    Compute Inverse Short-Time Fourier Transform.
    
    Args:
        stft: Complex STFT tensor
        n_fft: FFT size
        hop_length: Hop length
        win_length: Window length
        length: Output length
        
    Returns:
        Reconstructed waveform
    """
    win_length = win_length or n_fft
    win = torch.hann_window(win_length, device=stft.device)
    
    waveform = torch.istft(
        stft,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=win,
        length=length,
    )
    
    return waveform


def pad_or_trim(
    waveform: torch.Tensor,
    length: int,
    pad_value: float = 0.0,
) -> torch.Tensor:
    """
    Pad or trim audio to specified length.
    
    Args:
        waveform: Audio tensor
        length: Target length
        pad_value: Value for padding
        
    Returns:
        Padded/trimmed audio
    """
    current_length = waveform.shape[-1]
    
    if current_length > length:
        # Trim
        waveform = waveform[..., :length]
    elif current_length < length:
        # Pad
        pad_size = length - current_length
        if waveform.dim() == 1:
            waveform = torch.nn.functional.pad(waveform, (0, pad_size), value=pad_value)
        else:
            waveform = torch.nn.functional.pad(waveform, (0, pad_size), value=pad_value)
    
    return waveform


def db_to_linear(db: Union[float, torch.Tensor]) -> Union[float, torch.Tensor]:
    """Convert decibels to linear scale."""
    return 10 ** (db / 20)


def linear_to_db(linear: Union[float, torch.Tensor], eps: float = 1e-10) -> Union[float, torch.Tensor]:
    """Convert linear scale to decibels."""
    if isinstance(linear, torch.Tensor):
        return 20 * torch.log10(linear + eps)
    return 20 * np.log10(linear + eps)



