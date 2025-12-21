"""
OpenAI Whisper ASR model wrapper.

Whisper is a transformer-based encoder-decoder model trained on 
680,000 hours of multilingual and multitask supervised data.

Reference: Radford et al., "Robust speech recognition via large-scale 
weak supervision", ICML 2023
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Union
import numpy as np

from .base_asr import BaseASRModel


class WhisperWrapper(BaseASRModel):
    """
    Wrapper for OpenAI Whisper ASR model.
    
    Supports multiple model sizes: tiny, base, small, medium, large.
    
    Args:
        model_size: Whisper model size ('tiny', 'base', 'small', 'medium', 'large')
        language: Target language code (e.g., 'en' for English)
        device: Device to run the model on
    """
    
    MODEL_SIZES = ['tiny', 'base', 'small', 'medium', 'large', 'large-v2', 'large-v3']
    
    def __init__(
        self,
        model_size: str = 'base',
        language: str = 'en',
        device: Optional[torch.device] = None,
    ):
        super().__init__(
            model_name=f'whisper-{model_size}',
            sample_rate=16000,
            device=device,
        )
        
        if model_size not in self.MODEL_SIZES:
            raise ValueError(f"Model size must be one of {self.MODEL_SIZES}")
        
        self.model_size = model_size
        self.language = language
        
        # Initialize tokenizer reference (set in load_model)
        self._tokenizer = None
        
        # Whisper-specific parameters
        self.n_mels = 80
        self.n_fft = 400
        self.hop_length = 160
        self.chunk_length = 30  # seconds
        self.n_samples = self.chunk_length * self.sample_rate
    
    def load_model(self) -> None:
        """Load Whisper model using the whisper library."""
        try:
            import whisper
            
            self._model = whisper.load_model(self.model_size, device=self.device)
            self._model.eval()
            
            # Store tokenizer reference - this is REQUIRED for compute_loss
            self._tokenizer = whisper.tokenizer.get_tokenizer(
                multilingual=self.model_size.startswith('large'),
                language=self.language,
            )
            
            if self._tokenizer is None:
                raise ValueError("Failed to load tokenizer")
            
            print(f"Whisper {self.model_size} loaded with tokenizer")
            
        except ImportError:
            # Fallback to transformers library
            from transformers import WhisperProcessor, WhisperForConditionalGeneration
            
            model_id = f"openai/whisper-{self.model_size}"
            self._processor = WhisperProcessor.from_pretrained(model_id)
            self._model = WhisperForConditionalGeneration.from_pretrained(model_id)
            self._model = self._model.to(self.device)
            self._model.eval()
            print(f"Whisper {self.model_size} loaded with transformers (fallback)")
    
    def _compute_mel_spectrogram(
        self,
        audio: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute log-Mel spectrogram for Whisper with gradient support.
        
        This is a differentiable version that allows gradients to flow.
        Whisper expects mel spectrograms of shape (batch, 80, 3000).
        
        Args:
            audio: Audio tensor (batch, samples)
            
        Returns:
            Mel spectrogram (batch, n_mels, n_frames) where n_frames=3000
        """
        import whisper
        
        device = audio.device
        
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        batch_size = audio.shape[0]
        n_samples = whisper.audio.N_SAMPLES  # 480000 for 30 seconds at 16kHz
        
        # Pad or trim to expected length (differentiable)
        if audio.shape[-1] > n_samples:
            audio = audio[..., :n_samples]
        elif audio.shape[-1] < n_samples:
            pad_size = n_samples - audio.shape[-1]
            audio = F.pad(audio, (0, pad_size), mode='constant', value=0)
        
        # Compute STFT (differentiable)
        window = torch.hann_window(self.n_fft, device=device)
        
        stft = torch.stft(
            audio,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=window,
            center=True,
            pad_mode='reflect',
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        
        # Magnitude spectrogram
        magnitudes = stft.abs() ** 2
        
        # Get mel filterbank
        mel_filters = self._get_mel_filters(device)
        
        # Apply mel filterbank
        mel_spec = torch.matmul(mel_filters, magnitudes)
        
        # Log mel spectrogram (add small epsilon for numerical stability)
        log_mel = torch.clamp(mel_spec, min=1e-10).log10()
        log_mel = torch.maximum(log_mel, log_mel.max() - 8.0)
        log_mel = (log_mel + 4.0) / 4.0
        
        # Ensure correct shape (batch, 80, 3000)
        # Whisper expects exactly 3000 frames
        n_frames = 3000
        if log_mel.shape[-1] > n_frames:
            log_mel = log_mel[..., :n_frames]
        elif log_mel.shape[-1] < n_frames:
            pad_size = n_frames - log_mel.shape[-1]
            log_mel = F.pad(log_mel, (0, pad_size), mode='constant', value=0)
        
        return log_mel
    
    def _get_mel_filters(self, device: torch.device) -> torch.Tensor:
        """Get Mel filterbank matrix."""
        try:
            import whisper
            filters = whisper.audio.mel_filters(device, self.n_mels)
        except:
            # Fallback: compute manually
            import librosa
            filters = librosa.filters.mel(
                sr=self.sample_rate,
                n_fft=self.n_fft,
                n_mels=self.n_mels,
            )
            filters = torch.from_numpy(filters).float().to(device)
        
        return filters
    
    def transcribe(
        self,
        audio: torch.Tensor,
        return_timestamps: bool = False,
    ) -> Union[str, Tuple[str, List]]:
        """
        Transcribe audio to text.
        
        Args:
            audio: Audio tensor
            return_timestamps: Whether to return word timestamps
            
        Returns:
            Transcription or (transcription, timestamps)
        """
        audio = self.preprocess(audio)
        
        # Ensure model is loaded
        _ = self.model
        
        import whisper
        
        with torch.no_grad():
            # Convert to numpy for whisper library
            # Clamp to prevent NaN issues from adversarial examples
            audio_clamped = torch.clamp(audio.squeeze(), -1.0, 1.0)
            audio_np = audio_clamped.cpu().numpy()
            
            result = self.model.transcribe(
                audio_np,
                language=self.language,
                word_timestamps=return_timestamps,
            )
            
            text = result['text'].strip()
            
            if return_timestamps and 'words' in result:
                timestamps = [(w['word'], w['start'], w['end']) for w in result['words']]
                return text, timestamps
            
            return text
    
    def compute_loss(
        self,
        audio: torch.Tensor,
        target_text: str,
    ) -> torch.Tensor:
        """
        Compute CTC-like loss for targeted attack.
        
        Args:
            audio: Audio tensor
            target_text: Target transcription
            
        Returns:
            Loss tensor
        """
        audio = self.preprocess(audio)
        
        # Ensure model is loaded (this triggers load_model if needed)
        _ = self.model
        
        # Compute mel spectrogram
        mel = self._compute_mel_spectrogram(audio)
        
        # Check if we have the whisper tokenizer
        if self._tokenizer is not None:
            import whisper
            
            # Encode audio
            encoder_output = self.model.encoder(mel)
            
            # Tokenize target with special tokens
            # Add SOT (start of transcript) token
            sot_token = self._tokenizer.sot
            lang_token = self._tokenizer.sot_sequence[1] if len(self._tokenizer.sot_sequence) > 1 else sot_token
            
            # Encode the target text
            text_tokens = self._tokenizer.encode(target_text)
            
            # Build full sequence: [sot, lang, transcribe, notimestamps, ...text..., eot]
            tokens = [sot_token] + text_tokens + [self._tokenizer.eot]
            tokens = torch.tensor([tokens], device=self.device)
            
            # Decode with teacher forcing (input is all but last, target is all but first)
            logits = self.model.decoder(tokens[:, :-1], encoder_output)
            
            # Cross-entropy loss
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                tokens[:, 1:].view(-1),
            )
            
            return loss
        
        # Fallback to transformers if available
        elif hasattr(self, '_processor') and self._processor is not None:
            # Tokenize target
            target_ids = self._processor.tokenizer(
                target_text,
                return_tensors='pt',
            ).input_ids.to(self.device)
            
            # Forward pass with labels
            outputs = self._model(
                input_features=mel,
                labels=target_ids,
            )
            
            return outputs.loss
        else:
            raise RuntimeError("No tokenizer available - model not properly loaded. Call load_model() first.")
    
    def get_logits(
        self,
        audio: torch.Tensor,
    ) -> torch.Tensor:
        """
        Get model logits.
        
        Args:
            audio: Audio tensor
            
        Returns:
            Logits tensor
        """
        audio = self.preprocess(audio)
        mel = self._compute_mel_spectrogram(audio)
        
        try:
            import whisper
            
            # Encode
            encoder_output = self.model.encoder(mel)
            
            # Get initial decoder output
            sot = torch.tensor([[self._tokenizer.sot]], device=self.device)
            logits = self.model.decoder(sot, encoder_output)
            
            return logits
            
        except:
            outputs = self.model.generate(
                input_features=mel,
                return_dict_in_generate=True,
                output_scores=True,
            )
            
            # Stack scores
            logits = torch.stack(outputs.scores, dim=1)
            
            return logits
    
    def compute_ctc_loss(
        self,
        audio: torch.Tensor,
        target_text: str,
    ) -> torch.Tensor:
        """
        Compute CTC loss for attack optimization.
        
        This provides gradients for the attack even when the model
        uses beam search decoding.
        
        Args:
            audio: Audio tensor
            target_text: Target transcription
            
        Returns:
            CTC loss
        """
        audio = self.preprocess(audio)
        mel = self._compute_mel_spectrogram(audio)
        
        try:
            import whisper
            
            # Encode audio
            encoder_output = self.model.encoder(mel)
            
            # Get all decoder logits autoregressively
            tokens = [self._tokenizer.sot]
            max_len = 100
            
            all_logits = []
            for _ in range(max_len):
                input_tokens = torch.tensor([tokens], device=self.device)
                logits = self.model.decoder(input_tokens, encoder_output)
                all_logits.append(logits[:, -1:, :])
                
                next_token = logits[:, -1, :].argmax(-1).item()
                if next_token == self._tokenizer.eot:
                    break
                tokens.append(next_token)
            
            all_logits = torch.cat(all_logits, dim=1)
            
            # Tokenize target
            target_tokens = self._tokenizer.encode(target_text)
            target_tensor = torch.tensor([target_tokens], device=self.device)
            
            # Compute CTC loss
            log_probs = F.log_softmax(all_logits, dim=-1)
            log_probs = log_probs.transpose(0, 1)  # (T, B, C)
            
            input_lengths = torch.tensor([log_probs.size(0)], device=self.device)
            target_lengths = torch.tensor([len(target_tokens)], device=self.device)
            
            loss = F.ctc_loss(
                log_probs,
                target_tensor,
                input_lengths,
                target_lengths,
                blank=0,
                zero_infinity=True,
            )
            
            return loss
            
        except Exception as e:
            # Fallback to regular loss
            return self.compute_loss(audio, target_text)




