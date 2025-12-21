"""
Wav2Vec 2.0 ASR model wrapper.

Wav2Vec 2.0 is a self-supervised learning framework for speech representations
that achieves state-of-the-art results on speech recognition.

Reference: Baevski et al., "wav2vec 2.0: A framework for self-supervised 
learning of speech representations", NeurIPS 2020
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Union

from .base_asr import BaseASRModel


class Wav2Vec2Wrapper(BaseASRModel):
    """
    Wrapper for Wav2Vec 2.0 ASR model.
    
    Uses the HuggingFace Transformers implementation with CTC decoding.
    
    Args:
        model_id: HuggingFace model identifier
        device: Device to run the model on
    """
    
    PRETRAINED_MODELS = {
        'base': 'facebook/wav2vec2-base-960h',
        'large': 'facebook/wav2vec2-large-960h',
        'large-lv60': 'facebook/wav2vec2-large-960h-lv60-self',
        'xlsr': 'facebook/wav2vec2-large-xlsr-53',
    }
    
    def __init__(
        self,
        model_id: str = 'base',
        device: Optional[torch.device] = None,
    ):
        # Resolve model ID
        if model_id in self.PRETRAINED_MODELS:
            model_id = self.PRETRAINED_MODELS[model_id]
        
        super().__init__(
            model_name=f'wav2vec2-{model_id.split("/")[-1]}',
            sample_rate=16000,
            device=device,
        )
        
        self.model_id = model_id
    
    def load_model(self) -> None:
        """Load Wav2Vec2 model and processor."""
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        
        self._processor = Wav2Vec2Processor.from_pretrained(self.model_id)
        self._model = Wav2Vec2ForCTC.from_pretrained(self.model_id)
        self._model = self._model.to(self.device)
        self._model.eval()
    
    def preprocess(
        self,
        audio: torch.Tensor,
    ) -> torch.Tensor:
        """
        Preprocess audio for Wav2Vec2.
        
        Args:
            audio: Raw audio tensor
            
        Returns:
            Preprocessed input values
        """
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        audio = audio.to(self.device)
        
        # Normalize
        audio = (audio - audio.mean(dim=-1, keepdim=True)) / (audio.std(dim=-1, keepdim=True) + 1e-7)
        
        return audio
    
    def transcribe(
        self,
        audio: torch.Tensor,
        return_timestamps: bool = False,
    ) -> Union[str, Tuple[str, List]]:
        """
        Transcribe audio to text using CTC decoding.
        
        Args:
            audio: Audio tensor
            return_timestamps: Whether to return timestamps (not fully supported)
            
        Returns:
            Transcription string
        """
        audio = self.preprocess(audio)
        
        with torch.no_grad():
            logits = self.model(audio).logits
        
        # CTC decode
        predicted_ids = torch.argmax(logits, dim=-1)
        
        # Decode to text
        transcription = self.processor.batch_decode(predicted_ids)[0]
        
        return transcription.strip().lower()
    
    def compute_loss(
        self,
        audio: torch.Tensor,
        target_text: str,
    ) -> torch.Tensor:
        """
        Compute CTC loss for targeted attack.
        
        Args:
            audio: Audio tensor
            target_text: Target transcription
            
        Returns:
            CTC loss tensor
        """
        audio = self.preprocess(audio)
        
        # Ensure model is loaded
        _ = self.model
        
        # Get logits
        outputs = self.model(audio)
        logits = outputs.logits
        
        # Tokenize target using tokenizer directly (avoid deprecated as_target_processor)
        labels = self.processor.tokenizer(
            target_text.upper(),
            return_tensors='pt',
            padding=True,
        ).input_ids.to(self.device)
        
        # Compute CTC loss
        log_probs = F.log_softmax(logits, dim=-1)
        log_probs = log_probs.transpose(0, 1)  # (T, B, C)
        
        input_lengths = torch.full(
            (logits.size(0),),
            logits.size(1),
            dtype=torch.long,
            device=self.device,
        )
        target_lengths = torch.tensor(
            [labels.size(1)],
            dtype=torch.long,
            device=self.device,
        )
        
        loss = F.ctc_loss(
            log_probs,
            labels,
            input_lengths,
            target_lengths,
            blank=self.processor.tokenizer.pad_token_id,
            zero_infinity=True,
        )
        
        return loss
    
    def get_logits(
        self,
        audio: torch.Tensor,
    ) -> torch.Tensor:
        """
        Get CTC logits.
        
        Args:
            audio: Audio tensor
            
        Returns:
            Logits tensor (batch, time, vocab)
        """
        audio = self.preprocess(audio)
        outputs = self.model(audio)
        return outputs.logits
    
    def get_hidden_states(
        self,
        audio: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Get all hidden states from the model.
        
        Useful for feature extraction and analysis.
        
        Args:
            audio: Audio tensor
            
        Returns:
            Tuple of hidden state tensors
        """
        audio = self.preprocess(audio)
        outputs = self.model(audio, output_hidden_states=True)
        return outputs.hidden_states
    
    def compute_feature_loss(
        self,
        audio: torch.Tensor,
        target_features: torch.Tensor,
        layer: int = -1,
    ) -> torch.Tensor:
        """
        Compute feature-level loss for attack.
        
        This can be useful for untargeted attacks or feature matching.
        
        Args:
            audio: Audio tensor
            target_features: Target feature tensor
            layer: Which layer's features to use (-1 for last)
            
        Returns:
            Feature loss
        """
        hidden_states = self.get_hidden_states(audio)
        features = hidden_states[layer]
        
        # Align lengths
        min_len = min(features.size(1), target_features.size(1))
        features = features[:, :min_len, :]
        target_features = target_features[:, :min_len, :]
        
        # MSE loss
        loss = F.mse_loss(features, target_features)
        
        return loss








