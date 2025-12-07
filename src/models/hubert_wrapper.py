"""
HuBERT ASR model wrapper.

HuBERT (Hidden-Unit BERT) is a self-supervised speech representation learning
approach that uses masked prediction of hidden units.

Reference: Hsu et al., "HuBERT: Self-Supervised Speech Representation Learning 
by Masked Prediction of Hidden Units", IEEE/ACM TASLP 2021
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Union

from .base_asr import BaseASRModel


class HuBERTWrapper(BaseASRModel):
    """
    Wrapper for HuBERT ASR model.
    
    Uses the HuggingFace Transformers implementation with CTC decoding.
    
    Args:
        model_id: HuggingFace model identifier
        device: Device to run the model on
    """
    
    PRETRAINED_MODELS = {
        'base': 'facebook/hubert-large-ls960-ft',  # Use large-ft as base (no base-ft available)
        'large': 'facebook/hubert-large-ls960-ft',
        'xlarge': 'facebook/hubert-xlarge-ls960-ft',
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
            model_name=f'hubert-{model_id.split("/")[-1]}',
            sample_rate=16000,
            device=device,
        )
        
        self.model_id = model_id
    
    def load_model(self) -> None:
        """Load HuBERT model and processor."""
        from transformers import HubertForCTC, Wav2Vec2Processor
        
        # HuBERT uses Wav2Vec2Processor
        self._processor = Wav2Vec2Processor.from_pretrained(self.model_id)
        self._model = HubertForCTC.from_pretrained(self.model_id)
        self._model = self._model.to(self.device)
        self._model.eval()
    
    def preprocess(
        self,
        audio: torch.Tensor,
    ) -> torch.Tensor:
        """
        Preprocess audio for HuBERT.
        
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
            return_timestamps: Whether to return timestamps
            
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
        
        Args:
            audio: Audio tensor
            
        Returns:
            Tuple of hidden state tensors
        """
        audio = self.preprocess(audio)
        outputs = self.model(audio, output_hidden_states=True)
        return outputs.hidden_states
    
    def get_attention_weights(
        self,
        audio: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Get attention weights from all layers.
        
        Useful for analyzing what the model focuses on.
        
        Args:
            audio: Audio tensor
            
        Returns:
            Tuple of attention weight tensors
        """
        audio = self.preprocess(audio)
        outputs = self.model(audio, output_attentions=True)
        return outputs.attentions



