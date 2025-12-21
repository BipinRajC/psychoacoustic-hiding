"""
Base class for ASR model wrappers.

Provides a unified interface for different ASR architectures
to enable ensemble attacks and easy model switching.
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Optional, Tuple, List, Union


class BaseASRModel(ABC, nn.Module):
    """
    Abstract base class for ASR model wrappers.
    
    All ASR models should inherit from this class and implement
    the required methods for adversarial attacks.
    
    Args:
        model_name: Name/identifier of the model
        sample_rate: Expected audio sample rate
        device: Device to run the model on
    """
    
    def __init__(
        self,
        model_name: str,
        sample_rate: int = 16000,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        
        self.model_name = model_name
        self.sample_rate = sample_rate
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self._model = None
        self._processor = None
    
    @abstractmethod
    def load_model(self) -> None:
        """Load the ASR model and processor."""
        pass
    
    @abstractmethod
    def transcribe(
        self,
        audio: torch.Tensor,
        return_timestamps: bool = False,
    ) -> Union[str, Tuple[str, List]]:
        """
        Transcribe audio to text.
        
        Args:
            audio: Audio tensor (samples,) or (batch, samples)
            return_timestamps: Whether to return word timestamps
            
        Returns:
            Transcription string or tuple of (transcription, timestamps)
        """
        pass
    
    @abstractmethod
    def compute_loss(
        self,
        audio: torch.Tensor,
        target_text: str,
    ) -> torch.Tensor:
        """
        Compute loss for targeted attack.
        
        Args:
            audio: Audio tensor
            target_text: Target transcription
            
        Returns:
            Loss tensor (scalar)
        """
        pass
    
    @abstractmethod
    def get_logits(
        self,
        audio: torch.Tensor,
    ) -> torch.Tensor:
        """
        Get raw model logits/probabilities.
        
        Args:
            audio: Audio tensor
            
        Returns:
            Logits tensor
        """
        pass
    
    def preprocess(
        self,
        audio: torch.Tensor,
    ) -> torch.Tensor:
        """
        Preprocess audio for the model.
        
        Default implementation ensures correct shape and device.
        Override for model-specific preprocessing.
        
        Args:
            audio: Raw audio tensor
            
        Returns:
            Preprocessed audio
        """
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        audio = audio.to(self.device)
        
        return audio
    
    def forward(
        self,
        audio: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            audio: Audio tensor
            
        Returns:
            Model output (logits)
        """
        audio = self.preprocess(audio)
        return self.get_logits(audio)
    
    def to(self, device: torch.device) -> 'BaseASRModel':
        """Move model to device."""
        self.device = device
        if self._model is not None:
            self._model = self._model.to(device)
        return super().to(device)
    
    def eval(self) -> 'BaseASRModel':
        """Set model to evaluation mode."""
        if self._model is not None:
            self._model.eval()
        return super().eval()
    
    def train(self, mode: bool = True) -> 'BaseASRModel':
        """Set model training mode."""
        if self._model is not None:
            self._model.train(mode)
        return super().train(mode)
    
    @property
    def model(self):
        """Get the underlying model."""
        if self._model is None:
            self.load_model()
        return self._model
    
    @property
    def processor(self):
        """Get the processor/tokenizer."""
        if self._processor is None:
            self.load_model()
        return self._processor








