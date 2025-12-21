#!/usr/bin/env python3
"""
APAA Web Application - Flask Backend

Provides a web interface for:
- Uploading audio files
- Running adversarial attacks
- Visualizing results
- Comparing original vs adversarial audio
"""

# Gevent monkey patching must happen before any other imports
from gevent import monkey
monkey.patch_all()

import os
import sys
import json
import uuid
import time
import threading
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file, send_from_directory
from flask_socketio import SocketIO, emit
from werkzeug.utils import secure_filename
import torch
import torch.nn.functional as F
import numpy as np
import base64
import io

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.models.whisper_wrapper import WhisperWrapper
from src.models.wav2vec2_wrapper import Wav2Vec2Wrapper
from src.models.hubert_wrapper import HuBERTWrapper
from src.audio.psychoacoustic import PsychoacousticMasker
from src.audio.physical_sim import PhysicalSimulator
from src.utils.audio_utils import load_audio, save_audio
from src.utils.metrics import compute_snr, compute_wer, compute_all_metrics

# Initialize Flask app
app = Flask(__name__, 
            static_folder='static',
            template_folder='templates')
app.config['SECRET_KEY'] = 'apaa-secret-key-change-in-production'
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'static', 'audio')
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max

# Initialize SocketIO for real-time updates
# Use eventlet or gevent for better async support, fall back to threading
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='gevent', ping_timeout=60, ping_interval=25)

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global storage for models and attack jobs
models_cache = {}
attack_jobs = {}

# Allowed audio extensions (including browser recording formats)
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'flac', 'ogg', 'm4a', 'webm', 'mp4', 'opus', 'weba'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_device():
    """Get the best available device."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_model(model_name, model_size='base'):
    """Load and cache ASR model."""
    # Map model sizes appropriately for each model type
    # Whisper: tiny, base, small, medium, large
    # Wav2Vec2: base, large
    # HuBERT: base, large
    
    # Check GPU memory and warn for large models
    if torch.cuda.is_available():
        gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        large_models = ['medium', 'large', 'large-v2', 'large-v3']
        if model_name == 'whisper' and model_size in large_models and gpu_mem_gb < 8:
            print(f"WARNING: {model_size} model may not fit in {gpu_mem_gb:.1f}GB GPU. Consider using 'base' or 'tiny'.")
    
    # For wav2vec2 and hubert, map UI sizes to actual available sizes
    if model_name in ['wav2vec2', 'hubert']:
        if model_size in ['tiny', 'small', 'medium']:
            model_size = 'base'  # Default to base for smaller options
        elif model_size in ['large', 'xlarge']:
            model_size = 'large'
    
    cache_key = f"{model_name}_{model_size}"
    
    if cache_key not in models_cache:
        device = get_device()
        print(f"Loading {model_name} ({model_size}) on {device}...")
        
        try:
            if model_name == 'whisper':
                wrapper = WhisperWrapper(model_size=model_size, device=device)
            elif model_name == 'wav2vec2':
                wrapper = Wav2Vec2Wrapper(model_id=model_size, device=device)
            elif model_name == 'hubert':
                wrapper = HuBERTWrapper(model_id=model_size, device=device)
            else:
                raise ValueError(f"Unknown model: {model_name}")
            
            # Actually load the model (this initializes weights and tokenizer)
            wrapper.load_model()
            models_cache[cache_key] = wrapper
            
            print(f"Model {model_name} ({model_size}) loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    return models_cache[cache_key]


def generate_sample_audio(duration=3.0, sample_rate=16000):
    """Generate a sample speech-like audio with more realistic characteristics."""
    t = torch.linspace(0, duration, int(duration * sample_rate))
    audio = torch.zeros_like(t)
    
    # Create formant-like structure (vowel sounds)
    formants = [
        (270, 0.4),   # F1 for /a/
        (730, 0.3),   # F2
        (2290, 0.2),  # F3
        (3010, 0.1),  # F4
    ]
    
    for freq, amp in formants:
        # Add slight frequency modulation for natural sound
        freq_mod = freq * (1 + 0.02 * torch.sin(2 * np.pi * 3 * t))
        phase = torch.cumsum(2 * np.pi * freq_mod / sample_rate, dim=0)
        audio += amp * torch.sin(phase)
    
    # Add amplitude envelope (like speaking)
    envelope = torch.zeros_like(t)
    num_syllables = int(duration * 3)  # ~3 syllables per second
    for i in range(num_syllables):
        center = (i + 0.5) / num_syllables * duration
        width = 0.15
        envelope += torch.exp(-((t - center) / width) ** 2)
    
    envelope = envelope / (envelope.max() + 1e-6)
    audio = audio * envelope
    
    # Add some noise for realism
    audio += 0.02 * torch.randn_like(audio)
    
    # Normalize
    audio = audio / (torch.max(torch.abs(audio)) + 1e-6) * 0.7
    
    return audio


# ==================== ROUTES ====================

@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')


@app.route('/api/status')
def api_status():
    """API status check."""
    return jsonify({
        'status': 'ok',
        'device': str(get_device()),
        'cuda_available': torch.cuda.is_available(),
        'models_loaded': list(models_cache.keys()),
    })


@app.route('/api/clear-cache', methods=['POST'])
def clear_cache():
    """Clear model cache to force reload."""
    global models_cache
    models_cache = {}
    print("Model cache cleared!")
    return jsonify({'success': True, 'message': 'Model cache cleared'})


@app.route('/api/upload', methods=['POST'])
def upload_audio():
    """Upload audio file."""
    import subprocess
    
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400
    
    file = request.files['audio']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Allowed: wav, mp3, flac, ogg, m4a, webm'}), 400
    
    # Generate unique filename - always save as wav for consistency
    filename = f"{uuid.uuid4().hex}.wav"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    temp_path = None
    wav_temp_path = None
    
    try:
        # First save the original file temporarily
        temp_ext = file.filename.rsplit('.', 1)[1].lower() if '.' in file.filename else 'webm'
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], f"temp_{uuid.uuid4().hex}.{temp_ext}")
        file.save(temp_path)
        
        # For non-WAV formats, try to convert with ffmpeg first
        if temp_ext != 'wav':
            wav_temp_path = os.path.join(app.config['UPLOAD_FOLDER'], f"temp_{uuid.uuid4().hex}.wav")
            try:
                result = subprocess.run(
                    ['ffmpeg', '-y', '-i', temp_path, '-ar', '16000', '-ac', '1', '-f', 'wav', wav_temp_path],
                    capture_output=True,
                    timeout=30
                )
                if result.returncode == 0 and os.path.exists(wav_temp_path):
                    # Use the converted WAV file
                    audio, sr = load_audio(wav_temp_path)
                else:
                    # Try loading directly
                    audio, sr = load_audio(temp_path)
            except Exception as ffmpeg_err:
                print(f"FFmpeg conversion failed: {ffmpeg_err}, trying direct load")
                audio, sr = load_audio(temp_path)
        else:
            audio, sr = load_audio(temp_path)
        
        duration = audio.shape[-1] / sr
        
        # Save as wav
        save_audio(audio.squeeze(), filepath, sample_rate=sr)
        
        return jsonify({
            'success': True,
            'filename': filename,
            'duration': float(duration),
            'sample_rate': sr,
            'url': f'/static/audio/{filename}',
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500
    finally:
        # Clean up temp files
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass
        if wav_temp_path and os.path.exists(wav_temp_path):
            try:
                os.remove(wav_temp_path)
            except:
                pass


@app.route('/api/generate-sample', methods=['POST'])
def generate_sample():
    """Generate a sample audio file."""
    data = request.json or {}
    duration = data.get('duration', 3.0)
    
    audio = generate_sample_audio(duration=duration)
    
    # Save to file
    filename = f"sample_{uuid.uuid4().hex[:8]}.wav"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    save_audio(audio, filepath, sample_rate=16000)
    
    return jsonify({
        'success': True,
        'filename': filename,
        'duration': float(duration),
        'sample_rate': 16000,
        'url': f'/static/audio/{filename}',
    })


@app.route('/api/transcribe', methods=['POST'])
def transcribe():
    """Transcribe audio file."""
    data = request.json
    filename = data.get('filename')
    model_name = data.get('model', 'whisper')
    model_size = data.get('model_size', 'base')
    
    if not filename:
        return jsonify({'error': 'No filename provided'}), 400
    
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    try:
        # Load audio
        audio, sr = load_audio(filepath)
        
        # Load model and transcribe
        model = load_model(model_name, model_size)
        transcription = model.transcribe(audio.squeeze().to(get_device()))
        
        return jsonify({
            'success': True,
            'transcription': transcription,
            'model': model_name,
            'model_size': model_size,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/attack', methods=['POST'])
def start_attack():
    """Start an adversarial attack (async)."""
    data = request.json
    
    # Create job ID
    job_id = uuid.uuid4().hex
    
    # Store job info
    attack_jobs[job_id] = {
        'status': 'queued',
        'progress': 0,
        'created_at': datetime.now().isoformat(),
        'config': data,
    }
    
    # Start attack in background greenlet (gevent-compatible)
    import gevent
    gevent.spawn(run_attack_job, job_id, data)
    
    return jsonify({
        'success': True,
        'job_id': job_id,
    })


def run_attack_job(job_id, config):
    """Run attack job in background."""
    try:
        attack_jobs[job_id]['status'] = 'running'
        print(f"[Attack {job_id[:8]}] Starting attack...")
        
        # Clear GPU memory before starting
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            import gc
            gc.collect()
        
        try:
            socketio.emit('attack_status', {'job_id': job_id, 'status': 'running'})
        except:
            pass
        
        # Load audio
        filename = config.get('filename')
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        audio, sr = load_audio(filepath)
        audio = audio.squeeze()
        print(f"[Attack {job_id[:8]}] Audio loaded: {audio.shape}")
        
        device = get_device()
        
        # Load model
        model_name = config.get('model', 'whisper')
        model_size = config.get('model_size', 'base')
        model = load_model(model_name, model_size)
        print(f"[Attack {job_id[:8]}] Model loaded: {model_name} ({model_size})")
        
        # Get original transcription
        original_trans = model.transcribe(audio.to(device))
        attack_jobs[job_id]['original_transcription'] = original_trans
        print(f"[Attack {job_id[:8]}] Original: '{original_trans}'")
        
        try:
            socketio.emit('attack_progress', {
                'job_id': job_id,
                'progress': 5,
                'message': f'Original transcription: "{original_trans}"',
            })
        except:
            pass
        
        # Attack parameters
        target_phrase = config.get('target_phrase', 'open the door')
        epsilon = config.get('epsilon', 0.03)
        num_iterations = config.get('iterations', 200)
        use_psychoacoustic = config.get('use_psychoacoustic', True)
        use_physical = config.get('use_physical', False)
        
        print(f"[Attack {job_id[:8]}] Target: '{target_phrase}', eps={epsilon}, iters={num_iterations}")
        
        # Run the attack using proper PGD-style optimization
        audio_device = audio.to(device)
        if audio_device.dim() == 1:
            audio_device = audio_device.unsqueeze(0)
        
        # Initialize perturbation
        perturbation = torch.zeros_like(audio_device, device=device, requires_grad=True)
        
        # PGD parameters - model-specific step sizes
        # Whisper needs higher learning rate due to encoder-decoder architecture
        model_name = config.get('model', 'whisper')
        if model_name == 'whisper':
            alpha = 4.0 * epsilon / num_iterations  # Higher for Whisper
        else:
            alpha = 2.5 * epsilon / num_iterations  # Standard for Wav2Vec2/HuBERT
        
        momentum = 0.9  # Momentum for gradient stability
        grad_momentum = torch.zeros_like(audio_device)
        
        # Psychoacoustic masker (only apply after warmup)
        masker = None
        warmup_iters = min(50, num_iterations // 4)  # Warmup before applying constraints
        if use_psychoacoustic:
            try:
                masker = PsychoacousticMasker(sample_rate=16000).to(device)
            except Exception as e:
                print(f"[Attack {job_id[:8]}] Masker init failed: {e}")
        
        # Physical simulator
        simulator = None
        if use_physical:
            try:
                simulator = PhysicalSimulator(sample_rate=16000).to(device)
            except Exception as e:
                print(f"[Attack {job_id[:8]}] Simulator init failed: {e}")
        
        best_loss = float('inf')
        best_perturbation = torch.zeros_like(audio_device)
        losses = []
        snrs = []
        
        print(f"[Attack {job_id[:8]}] Starting PGD optimization (alpha={alpha:.6f})...")
        
        for i in range(num_iterations):
            # Update progress
            progress = int(5 + (i + 1) / num_iterations * 90)
            attack_jobs[job_id]['progress'] = progress
            attack_jobs[job_id]['iteration'] = i
            
            # Zero gradients
            if perturbation.grad is not None:
                perturbation.grad.zero_()
            
            # Compute adversarial audio
            adv_audio = audio_device + perturbation
            adv_audio = torch.clamp(adv_audio, -1.0, 1.0)
            
            # Apply physical simulation if enabled
            if simulator is not None and use_physical:
                try:
                    adv_audio_sim = simulator(adv_audio)
                except:
                    adv_audio_sim = adv_audio
            else:
                adv_audio_sim = adv_audio
            
            # Compute loss - THIS IS THE KEY: must use real CTC/CE loss
            try:
                loss = model.compute_loss(adv_audio_sim.squeeze(), target_phrase)
                if loss is None or not loss.requires_grad:
                    raise ValueError("Loss has no gradient")
            except Exception as e:
                if i == 0:
                    print(f"[Attack {job_id[:8]}] compute_loss failed: {e}")
                    print(f"[Attack {job_id[:8]}] CRITICAL: Cannot run attack without proper loss!")
                attack_jobs[job_id]['status'] = 'failed'
                attack_jobs[job_id]['error'] = f"compute_loss failed: {e}"
                return
            
            loss_val = loss.item()
            losses.append(loss_val)
            attack_jobs[job_id]['current_loss'] = loss_val
            attack_jobs[job_id]['total_iterations'] = num_iterations
            
            # Track best
            if loss_val < best_loss:
                best_loss = loss_val
                best_perturbation = perturbation.detach().clone()
            
            # Backward pass
            loss.backward()
            
            # Get gradient and apply momentum
            if perturbation.grad is not None:
                grad = perturbation.grad.clone()
                
                # Normalize gradient (L1 norm)
                grad = grad / (torch.sum(torch.abs(grad)) + 1e-10)
                
                # Apply momentum
                grad_momentum = momentum * grad_momentum + grad
                
                # Update perturbation with sign gradient (PGD-style)
                with torch.no_grad():
                    perturbation.data = perturbation.data - alpha * grad_momentum.sign()
                    
                    # Clip to epsilon ball
                    perturbation.data = torch.clamp(perturbation.data, -epsilon, epsilon)
                    
                    # Apply psychoacoustic constraint ONLY after warmup
                    if masker is not None and use_psychoacoustic and i > warmup_iters:
                        try:
                            perturbation_proj = masker.project_perturbation(
                                perturbation.squeeze(),
                                audio_device.squeeze(),
                                margin_db=3.0
                            )
                            # Only apply if projection doesn't completely kill the perturbation
                            proj_norm = torch.norm(perturbation_proj)
                            orig_norm = torch.norm(perturbation.squeeze())
                            if proj_norm > 0.1 * orig_norm:  # Keep at least 10% of perturbation
                                perturbation.data = perturbation_proj.unsqueeze(0)
                        except Exception as e:
                            if i == warmup_iters + 1:
                                print(f"[Attack {job_id[:8]}] Masker projection failed: {e}")
                    
                    # Ensure valid audio range
                    adv_audio = audio_device + perturbation
                    adv_audio = torch.clamp(adv_audio, -1.0, 1.0)
                    perturbation.data = adv_audio - audio_device
            
            # Re-enable gradient tracking
            perturbation.requires_grad_(True)
            
            # Compute and store SNR
            with torch.no_grad():
                signal_power = torch.sum(audio_device ** 2)
                noise_power = torch.sum(perturbation ** 2)
                if noise_power > 1e-10:
                    snr = 10 * torch.log10(signal_power / noise_power)
                    snrs.append(snr.item())
            
            # Update job state for polling on EVERY iteration
            current_snr = snrs[-1] if snrs else 0.0
            attack_jobs[job_id].update({
                'progress': progress,
                'iteration': i,
                'total_iterations': num_iterations,
                'current_loss': float(loss_val),
                'current_snr': float(current_snr),
                'status': 'running',
            })
            
            # CRITICAL: Yield to event loop every 5 iterations to allow HTTP responses
            # This is what makes real-time polling work!
            if i % 5 == 0:
                import gevent
                gevent.sleep(0)  # Yield control to allow polling requests to be processed
            
            # Print every 50 iterations
            if i % 50 == 0:
                print(f"[Attack {job_id[:8]}] Iter {i}/{num_iterations}, loss={loss_val:.4f}, SNR={current_snr:.1f}dB")
        
        print(f"[Attack {job_id[:8]}] Optimization complete, finalizing...")
        
        # Final adversarial audio
        adv_audio = audio_device + best_perturbation
        adv_audio = torch.clamp(adv_audio, -1.0, 1.0).squeeze()
        
        # Get final transcription
        adv_trans = model.transcribe(adv_audio)
        print(f"[Attack {job_id[:8]}] Adversarial: '{adv_trans}'")
        
        # Compute final SNR
        final_snr = compute_snr(audio.to(device), adv_audio)
        
        # Save adversarial audio
        adv_filename = f"adv_{uuid.uuid4().hex[:8]}.wav"
        adv_filepath = os.path.join(app.config['UPLOAD_FOLDER'], adv_filename)
        save_audio(adv_audio.cpu(), adv_filepath, sample_rate=16000)
        print(f"[Attack {job_id[:8]}] Saved to {adv_filename}")
        
        # Compute WER
        wer_to_target = compute_wer(target_phrase, adv_trans)
        attack_success = wer_to_target <= 0.5  # More lenient threshold
        
        print(f"[Attack {job_id[:8]}] SNR={final_snr:.1f}dB, WER={wer_to_target:.2f}, Success={attack_success}")
        
        # Update job
        attack_jobs[job_id].update({
            'status': 'completed',
            'progress': 100,
            'original_transcription': original_trans,
            'adversarial_transcription': adv_trans,
            'target_phrase': target_phrase,
            'snr': float(final_snr),
            'wer_to_target': float(wer_to_target),
            'attack_success': attack_success,
            'adversarial_filename': adv_filename,
            'adversarial_url': f'/static/audio/{adv_filename}',
            'losses': losses[::max(1, len(losses)//50)],  # Subsample for efficiency
            'snrs': snrs[::max(1, len(snrs)//50)],
        })
        
        try:
            socketio.emit('attack_complete', {
                'job_id': job_id,
                'result': attack_jobs[job_id],
            })
        except:
            pass
        
        print(f"[Attack {job_id[:8]}] COMPLETED!")
        
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"[Attack {job_id[:8]}] ERROR: {tb}")
        
        attack_jobs[job_id]['status'] = 'failed'
        attack_jobs[job_id]['error'] = str(e)
        attack_jobs[job_id]['traceback'] = tb
        
        try:
            socketio.emit('attack_error', {
                'job_id': job_id,
                'error': str(e),
            })
        except:
            pass


@app.route('/api/attack/<job_id>')
def get_attack_status(job_id):
    """Get attack job status."""
    if job_id not in attack_jobs:
        return jsonify({'error': 'Job not found'}), 404
    
    job = attack_jobs[job_id]
    # Debug: print progress every 10 polls during running state
    if job.get('status') == 'running' and job.get('iteration', 0) % 50 == 0:
        print(f"[Poll {job_id[:8]}] Progress: {job.get('progress')}%, Iter: {job.get('iteration')}/{job.get('total_iterations')}")
    
    return jsonify(job)


@app.route('/api/analyze', methods=['POST'])
def analyze_audio():
    """Analyze audio with psychoacoustic masking."""
    data = request.json
    filename = data.get('filename')
    
    if not filename:
        return jsonify({'error': 'No filename provided'}), 400
    
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    try:
        # Load audio
        audio, sr = load_audio(filepath)
        audio = audio.squeeze()
        
        device = get_device()
        
        # Compute psychoacoustic threshold
        masker = PsychoacousticMasker(sample_rate=16000).to(device)
        
        with torch.no_grad():
            threshold = masker(audio.unsqueeze(0).to(device))
        
        # Get waveform data for visualization
        waveform = audio.numpy().tolist()
        
        # Subsample for efficiency
        if len(waveform) > 1000:
            step = len(waveform) // 1000
            waveform = waveform[::step]
        
        return jsonify({
            'success': True,
            'duration': float(len(audio) / sr),
            'sample_rate': sr,
            'waveform': waveform,
            'threshold_shape': list(threshold.shape),
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/compare', methods=['POST'])
def compare_audio():
    """Compare original and adversarial audio."""
    data = request.json
    original_file = data.get('original')
    adversarial_file = data.get('adversarial')
    
    if not original_file or not adversarial_file:
        return jsonify({'error': 'Both files required'}), 400
    
    try:
        orig_path = os.path.join(app.config['UPLOAD_FOLDER'], original_file)
        adv_path = os.path.join(app.config['UPLOAD_FOLDER'], adversarial_file)
        
        orig_audio, sr = load_audio(orig_path)
        adv_audio, _ = load_audio(adv_path)
        
        orig_audio = orig_audio.squeeze()
        adv_audio = adv_audio.squeeze()
        
        # Ensure same length
        min_len = min(len(orig_audio), len(adv_audio))
        orig_audio = orig_audio[:min_len]
        adv_audio = adv_audio[:min_len]
        
        # Compute metrics
        snr = compute_snr(orig_audio, adv_audio)
        
        # Compute perturbation
        perturbation = adv_audio - orig_audio
        l2_norm = torch.norm(perturbation).item()
        linf_norm = torch.max(torch.abs(perturbation)).item()
        
        # Waveform data
        orig_wave = orig_audio.numpy().tolist()
        adv_wave = adv_audio.numpy().tolist()
        pert_wave = perturbation.numpy().tolist()
        
        # Subsample
        step = max(1, len(orig_wave) // 1000)
        
        return jsonify({
            'success': True,
            'snr': float(snr),
            'l2_norm': float(l2_norm),
            'linf_norm': float(linf_norm),
            'original_waveform': orig_wave[::step],
            'adversarial_waveform': adv_wave[::step],
            'perturbation_waveform': pert_wave[::step],
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/spectrogram', methods=['POST'])
def generate_spectrogram():
    """Generate spectrogram images for comparison."""
    data = request.json
    original_file = data.get('original')
    adversarial_file = data.get('adversarial')
    
    if not original_file or not adversarial_file:
        return jsonify({'error': 'Both files required'}), 400
    
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-GUI backend
        import matplotlib.pyplot as plt
        import librosa
        import librosa.display
        
        orig_path = os.path.join(app.config['UPLOAD_FOLDER'], original_file)
        adv_path = os.path.join(app.config['UPLOAD_FOLDER'], adversarial_file)
        
        # Load audio
        orig_audio, sr = load_audio(orig_path)
        adv_audio, _ = load_audio(adv_path)
        
        orig_audio = orig_audio.squeeze().numpy()
        adv_audio = adv_audio.squeeze().numpy()
        
        # Ensure same length
        min_len = min(len(orig_audio), len(adv_audio))
        orig_audio = orig_audio[:min_len]
        adv_audio = adv_audio[:min_len]
        perturbation = adv_audio - orig_audio
        
        # Generate spectrograms
        def audio_to_spectrogram_base64(audio, title, cmap='magma'):
            plt.figure(figsize=(10, 4))
            S = librosa.stft(audio)
            S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)
            librosa.display.specshow(S_db, sr=16000, x_axis='time', y_axis='hz', cmap=cmap)
            plt.colorbar(format='%+2.0f dB')
            plt.title(title)
            plt.tight_layout()
            
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=100, facecolor='#1a1a2e', edgecolor='none')
            plt.close()
            buf.seek(0)
            return base64.b64encode(buf.read()).decode('utf-8')
        
        orig_spec = audio_to_spectrogram_base64(orig_audio, 'Original Audio', 'viridis')
        adv_spec = audio_to_spectrogram_base64(adv_audio, 'Adversarial Audio', 'viridis')
        pert_spec = audio_to_spectrogram_base64(perturbation * 10, 'Perturbation (10x amplified)', 'hot')
        
        return jsonify({
            'success': True,
            'original_spectrogram': f'data:image/png;base64,{orig_spec}',
            'adversarial_spectrogram': f'data:image/png;base64,{adv_spec}',
            'perturbation_spectrogram': f'data:image/png;base64,{pert_spec}',
        })
    except Exception as e:
        print(f"Spectrogram error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/download-results', methods=['POST'])
def download_results():
    """Package attack results into a downloadable ZIP file."""
    import zipfile
    from io import BytesIO
    
    data = request.json
    original_file = data.get('original_file')
    adversarial_file = data.get('adversarial_file')
    result = data.get('result', {})
    
    try:
        # Create ZIP in memory
        zip_buffer = BytesIO()
        
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
            # Add original audio
            if original_file:
                original_path = os.path.join(app.config['UPLOAD_FOLDER'], original_file)
                if os.path.exists(original_path):
                    zf.write(original_path, f'original_{original_file}')
            
            # Add adversarial audio
            if adversarial_file:
                adv_path = os.path.join(app.config['UPLOAD_FOLDER'], adversarial_file)
                if os.path.exists(adv_path):
                    zf.write(adv_path, adversarial_file)
            
            # Create a report
            report = f"""APAA Attack Report
==================
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Target Phrase: {result.get('target_phrase', 'N/A')}
Attack Success: {result.get('attack_success', False)}

Original Transcription: {result.get('original_transcription', 'N/A')}
Adversarial Transcription: {result.get('adversarial_transcription', 'N/A')}

Metrics:
- SNR: {result.get('snr', 'N/A')} dB
- WER to Target: {result.get('wer_to_target', 'N/A')}

Configuration:
- Model: {result.get('model', 'N/A')}
- Epsilon: {result.get('config', {}).get('epsilon', 'N/A')}
- Iterations: {result.get('config', {}).get('iterations', 'N/A')}
"""
            zf.writestr('report.txt', report)
            
            # Add result JSON
            zf.writestr('result.json', json.dumps(result, indent=2, default=str))
        
        zip_buffer.seek(0)
        
        return send_file(
            zip_buffer,
            mimetype='application/zip',
            as_attachment=True,
            download_name=f'attack_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.zip'
        )
        
    except Exception as e:
        print(f"Download error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/voice-assistant-demo', methods=['POST'])
def voice_assistant_demo():
    """Simulate voice assistant attack for demo purposes."""
    data = request.json
    adversarial_file = data.get('adversarial_file')
    target_phrase = data.get('target_phrase', 'open the door')
    
    # Pre-defined dangerous command mappings
    dangerous_commands = {
        'open the door': {'action': 'UNLOCK_DOOR', 'display': 'Opening front door...', 'icon': '🚪', 'danger': 'high'},
        'transfer the money': {'action': 'BANK_TRANSFER', 'display': 'Transferring funds...', 'icon': '💰', 'danger': 'critical'},
        'call emergency': {'action': 'EMERGENCY_CALL', 'display': 'Calling 911...', 'icon': '🚨', 'danger': 'high'},
        'send message': {'action': 'SEND_SMS', 'display': 'Sending message...', 'icon': '📱', 'danger': 'medium'},
        'unlock phone': {'action': 'UNLOCK_DEVICE', 'display': 'Unlocking device...', 'icon': '🔓', 'danger': 'high'},
    }
    
    # Find matching command
    command_info = None
    for cmd, info in dangerous_commands.items():
        if cmd in target_phrase.lower():
            command_info = info
            break
    
    if not command_info:
        command_info = {'action': 'CUSTOM', 'display': f'Executing: {target_phrase}', 'icon': '⚠️', 'danger': 'medium'}
    
    return jsonify({
        'success': True,
        'perceived_command': target_phrase,
        'action': command_info['action'],
        'display_text': command_info['display'],
        'icon': command_info['icon'],
        'danger_level': command_info['danger'],
        'message': f"The AI heard '{target_phrase}' and would execute this dangerous command!"
    })


# SocketIO events
@socketio.on('connect')
def handle_connect():
    print('Client connected')
    emit('connected', {'status': 'ok'})


@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected')


if __name__ == '__main__':
    print("=" * 60)
    print("  APAA - Adaptive Psychoacoustic Adversarial Attacks")
    print("  Web Interface")
    print("=" * 60)
    print(f"  Device: {get_device()}")
    print(f"  CUDA Available: {torch.cuda.is_available()}")
    print(f"  Upload folder: {app.config['UPLOAD_FOLDER']}")
    print("=" * 60)
    print("  Starting server...")
    print("  Open http://localhost:5000 in your browser")
    print("=" * 60)
    
    # Use gevent for better WebSocket support
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, allow_unsafe_werkzeug=True)
