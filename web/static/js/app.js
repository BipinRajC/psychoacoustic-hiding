/**
 * APAA Web Interface - Frontend JavaScript
 * Handles audio upload, attack execution, and visualization
 */

// ==================== State Management ====================
const state = {
    socket: null,
    currentAudioFile: null,
    currentJobId: null,
    lastCompletedJobId: null,  // Prevent duplicate completion handling
    isConnected: false,
    originalWaveform: null,
    adversarialWaveform: null,
    pollInterval: null,  // For polling attack status
    lastAttackResult: null,  // Store last attack result for download
    isRecording: false,
    mediaRecorder: null,
    audioChunks: [],
    recordingStream: null,
    attackHistory: JSON.parse(localStorage.getItem('attackHistory') || '[]'),
};

// ==================== Attack Presets ====================
const ATTACK_PRESETS = {
    stealthy: {
        epsilon: 0.02,
        iterations: 350,
        usePsychoacoustic: true,
        usePhysical: false,
        description: 'Low perturbation, high iterations - harder to detect'
    },
    balanced: {
        epsilon: 0.035,
        iterations: 250,
        usePsychoacoustic: true,
        usePhysical: false,
        description: 'Balanced settings for most use cases'
    },
    aggressive: {
        epsilon: 0.08,
        iterations: 150,
        usePsychoacoustic: false,
        usePhysical: false,
        description: 'High perturbation, fast attack - more noticeable'
    }
};

// ==================== DOM Elements ====================
const elements = {
    // Status
    statusIndicator: document.getElementById('status-indicator'),
    statusText: document.getElementById('status-text'),

    // Audio upload
    audioUpload: document.getElementById('audio-upload'),
    generateSampleBtn: document.getElementById('generate-sample-btn'),
    audioInfo: document.getElementById('audio-info'),
    audioFilename: document.getElementById('audio-filename'),
    audioDuration: document.getElementById('audio-duration'),

    // Attack config
    targetPhrase: document.getElementById('target-phrase'),
    modelSelect: document.getElementById('model-select'),
    modelSizeSelect: document.getElementById('model-size-select'),
    epsilonSlider: document.getElementById('epsilon-slider'),
    epsilonValue: document.getElementById('epsilon-value'),
    iterationsSlider: document.getElementById('iterations-slider'),
    iterationsValue: document.getElementById('iterations-value'),
    usePsychoacoustic: document.getElementById('use-psychoacoustic'),
    usePhysical: document.getElementById('use-physical'),

    // Buttons
    runAttackBtn: document.getElementById('run-attack-btn'),
    transcribeBtn: document.getElementById('transcribe-btn'),

    // Audio players
    originalAudio: document.getElementById('original-audio'),
    adversarialAudio: document.getElementById('adversarial-audio'),
    originalTranscription: document.getElementById('original-transcription'),
    adversarialTranscription: document.getElementById('adversarial-transcription'),
    adversarialPlayerCard: document.getElementById('adversarial-player-card'),

    // Waveform
    waveformCanvas: document.getElementById('waveform-canvas'),

    // Progress
    progressContainer: document.getElementById('progress-container'),
    progressPercent: document.getElementById('progress-percent'),
    progressFill: document.getElementById('progress-fill'),
    currentIteration: document.getElementById('current-iteration'),
    currentLoss: document.getElementById('current-loss'),

    // Results
    resultsPanel: document.getElementById('results-panel'),
    successIcon: document.getElementById('success-icon'),
    attackStatusResult: document.getElementById('attack-status-result'),
    snrResult: document.getElementById('snr-result'),
    werResult: document.getElementById('wer-result'),
    targetResult: document.getElementById('target-result'),

    // Log
    logContainer: document.getElementById('log-container'),

    // System info
    deviceInfo: document.getElementById('device-info'),
    cudaInfo: document.getElementById('cuda-info'),
    modelsInfo: document.getElementById('models-info'),
};

// ==================== Utility Functions ====================
function formatTime(date = new Date()) {
    return date.toLocaleTimeString('en-US', { hour12: false });
}

function log(message, type = 'info') {
    const entry = document.createElement('div');
    entry.className = `log-entry ${type}`;
    entry.innerHTML = `
        <span class="log-time">${formatTime()}</span>
        <span class="log-message">${message}</span>
    `;
    elements.logContainer.appendChild(entry);
    elements.logContainer.scrollTop = elements.logContainer.scrollHeight;
}

function updateStatus(connected) {
    state.isConnected = connected;
    elements.statusIndicator.className = `status-indicator ${connected ? 'connected' : 'error'}`;
    elements.statusText.textContent = connected ? 'Connected' : 'Disconnected';
}

function enableButtons(enabled) {
    elements.runAttackBtn.disabled = !enabled || !state.currentAudioFile;
    elements.transcribeBtn.disabled = !enabled || !state.currentAudioFile;
}

// ==================== WebSocket Setup ====================
function initSocket() {
    state.socket = io({
        transports: ['websocket', 'polling'],
    });

    state.socket.on('connect', () => {
        updateStatus(true);
        log('Connected to server', 'success');
        fetchSystemStatus();
    });

    state.socket.on('disconnect', () => {
        updateStatus(false);
        log('Disconnected from server', 'error');
    });

    state.socket.on('connected', (data) => {
        log('WebSocket handshake complete', 'info');
    });

    state.socket.on('attack_status', (data) => {
        log(`Attack ${data.job_id.slice(0, 8)}... status: ${data.status}`, 'info');
    });

    state.socket.on('attack_progress', (data) => {
        const iterText = `${data.iteration || 0}/${data.total_iterations || 200}`;
        updateProgress(data.progress, iterText, data.loss, data.snr);
    });

    state.socket.on('attack_complete', (data) => {
        stopPolling();  // Stop polling when we get WebSocket update
        handleAttackComplete(data.result);
    });

    state.socket.on('attack_error', (data) => {
        stopPolling();  // Stop polling on error
        log(`Attack failed: ${data.error}`, 'error');
        elements.progressContainer.style.display = 'none';
        enableButtons(true);
    });
}

// ==================== API Calls ====================
async function fetchSystemStatus() {
    try {
        const response = await fetch('/api/status');
        const data = await response.json();

        elements.deviceInfo.textContent = data.device;
        elements.cudaInfo.textContent = data.cuda_available ? 'Available' : 'Not Available';
        elements.modelsInfo.textContent = data.models_loaded.length;

        log(`System ready. Device: ${data.device}`, 'success');
    } catch (error) {
        log(`Failed to fetch system status: ${error.message}`, 'error');
    }
}

async function uploadAudio(file) {
    const formData = new FormData();
    formData.append('audio', file);

    try {
        log(`Uploading ${file.name}...`, 'info');

        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData,
        });

        const data = await response.json();

        if (data.success) {
            state.currentAudioFile = data.filename;

            elements.audioInfo.style.display = 'block';
            elements.audioFilename.textContent = file.name;
            elements.audioDuration.textContent = `${data.duration.toFixed(2)}s`;

            elements.originalAudio.src = data.url;
            elements.originalTranscription.textContent = '-';

            enableButtons(true);
            log(`Audio uploaded: ${file.name} (${data.duration.toFixed(2)}s)`, 'success');

            // Reset adversarial panel
            elements.adversarialPlayerCard.style.display = 'none';
            elements.resultsPanel.style.display = 'none';

            // Draw waveform
            drawWaveform();
        } else {
            log(`Upload failed: ${data.error}`, 'error');
        }
    } catch (error) {
        log(`Upload error: ${error.message}`, 'error');
    }
}

async function generateSampleAudio() {
    try {
        log('Generating sample audio...', 'info');

        const response = await fetch('/api/generate-sample', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ duration: 2.0 }),
        });

        const data = await response.json();

        if (data.success) {
            state.currentAudioFile = data.filename;

            elements.audioInfo.style.display = 'block';
            elements.audioFilename.textContent = 'Generated Sample';
            elements.audioDuration.textContent = `${data.duration.toFixed(2)}s`;

            elements.originalAudio.src = data.url;
            elements.originalTranscription.textContent = '-';

            enableButtons(true);
            log('Sample audio generated', 'success');

            // Reset adversarial panel
            elements.adversarialPlayerCard.style.display = 'none';
            elements.resultsPanel.style.display = 'none';

            drawWaveform();
        } else {
            log(`Generation failed: ${data.error}`, 'error');
        }
    } catch (error) {
        log(`Generation error: ${error.message}`, 'error');
    }
}

async function transcribeAudio() {
    if (!state.currentAudioFile) return;

    try {
        log('Transcribing audio...', 'info');
        elements.transcribeBtn.disabled = true;

        const response = await fetch('/api/transcribe', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                filename: state.currentAudioFile,
                model: elements.modelSelect.value,
                model_size: elements.modelSizeSelect.value,
            }),
        });

        const data = await response.json();

        if (data.transcription !== undefined) {
            elements.originalTranscription.textContent = data.transcription || '(empty)';
            log(`Transcription: "${data.transcription}"`, 'success');
        } else {
            log(`Transcription failed: ${data.error}`, 'error');
        }
    } catch (error) {
        log(`Transcription error: ${error.message}`, 'error');
    } finally {
        elements.transcribeBtn.disabled = false;
    }
}

async function runAttack() {
    if (!state.currentAudioFile) return;

    const config = {
        filename: state.currentAudioFile,
        target_phrase: elements.targetPhrase.value,
        model: elements.modelSelect.value,
        model_size: elements.modelSizeSelect.value,
        epsilon: parseFloat(elements.epsilonSlider.value),
        iterations: parseInt(elements.iterationsSlider.value),
        use_psychoacoustic: elements.usePsychoacoustic.checked,
        use_physical: elements.usePhysical.checked,
    };

    try {
        log('Starting adversarial attack...', 'info');
        log(`Target: "${config.target_phrase}"`, 'info');
        log(`Model: ${config.model} (${config.model_size})`, 'info');
        log(`Epsilon: ${config.epsilon}, Iterations: ${config.iterations}`, 'info');

        enableButtons(false);
        elements.progressContainer.style.display = 'block';
        elements.resultsPanel.style.display = 'none';
        updateProgress(0, 0, null);

        const response = await fetch('/api/attack', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(config),
        });

        const data = await response.json();

        if (data.success) {
            state.currentJobId = data.job_id;
            log(`Attack job started: ${data.job_id.slice(0, 8)}...`, 'success');

            // Start polling for status (fallback for WebSocket)
            startPolling(data.job_id);
        } else {
            log(`Attack failed to start: ${data.error}`, 'error');
            enableButtons(true);
            elements.progressContainer.style.display = 'none';
        }
    } catch (error) {
        log(`Attack error: ${error.message}`, 'error');
        enableButtons(true);
        elements.progressContainer.style.display = 'none';
    }
}

// Polling fallback for attack status
function startPolling(jobId) {
    console.log('Starting polling for job:', jobId);

    // Clear any existing poll interval
    if (state.pollInterval) {
        clearInterval(state.pollInterval);
    }

    // Poll every 300ms for real-time updates
    state.pollInterval = setInterval(async () => {
        try {
            const response = await fetch(`/api/attack/${jobId}`);
            const data = await response.json();

            if (data.error && data.status === 'failed') {
                stopPolling();
                log(`Attack failed: ${data.error}`, 'error');
                elements.progressContainer.style.display = 'none';
                enableButtons(true);
                return;
            }

            // Update progress - ALWAYS update if we have progress data
            if (data.progress !== undefined && data.status === 'running') {
                const iteration = data.iteration !== undefined ? data.iteration : 0;
                const totalIters = data.total_iterations || 200;
                const lastLoss = data.current_loss !== undefined ? data.current_loss : null;
                const currentSnr = data.current_snr !== undefined ? data.current_snr : null;

                // Debug logging (can be removed later)
                console.log(`[Poll] Progress: ${data.progress}%, Iter: ${iteration}/${totalIters}, Loss: ${lastLoss}`);
                
                updateProgress(data.progress, `${iteration}/${totalIters}`, lastLoss, currentSnr);
            }

            // Check if completed
            if (data.status === 'completed') {
                console.log('Attack completed!');
                stopPolling();
                handleAttackComplete(data);
            }
        } catch (error) {
            console.error('Polling error:', error);
        }
    }, 300);  // Poll every 300ms for smooth updates
}

function stopPolling() {
    console.log('Stopping polling');
    if (state.pollInterval) {
        clearInterval(state.pollInterval);
        state.pollInterval = null;
    }
}

// ==================== Progress & Results ====================
function updateProgress(progress, iteration, loss, snr) {
    const progressVal = Math.min(100, Math.max(0, progress || 0));
    
    // Update all UI elements
    if (elements.progressPercent) {
        elements.progressPercent.textContent = `${progressVal}%`;
    }
    if (elements.progressFill) {
        elements.progressFill.style.width = `${progressVal}%`;
    }
    if (elements.currentIteration) {
        elements.currentIteration.textContent = iteration || '0';
    }

    // Handle loss - must check for both null AND undefined
    if (elements.currentLoss) {
        if (loss !== null && loss !== undefined && typeof loss === 'number') {
            elements.currentLoss.textContent = loss.toFixed(4);
        } else {
            elements.currentLoss.textContent = '-';
        }
    }
    
    // Update SNR if available
    const snrElement = document.getElementById('current-snr');
    if (snrElement) {
        if (snr !== null && snr !== undefined && typeof snr === 'number') {
            snrElement.textContent = snr.toFixed(1) + ' dB';
        } else {
            snrElement.textContent = '-';
        }
    }
}

function handleAttackComplete(result) {
    // Prevent duplicate handling (both WebSocket and polling might call this)
    if (state.lastCompletedJobId === state.currentJobId) {
        return;  // Already handled this attack
    }
    state.lastCompletedJobId = state.currentJobId;
    
    log('Attack completed!', 'success');

    // Store result for download
    state.lastAttackResult = result;
    
    // Add to history (only once per attack)
    addToHistory(result);

    // Update progress to 100%
    updateProgress(100, result.config?.iterations || 200, null, result.snr);

    // Hide progress after a moment
    setTimeout(() => {
        elements.progressContainer.style.display = 'none';
    }, 1000);

    // Show adversarial audio
    if (result.adversarial_url) {
        elements.adversarialPlayerCard.style.display = 'block';
        elements.adversarialAudio.src = result.adversarial_url;
    }

    // Update transcriptions
    if (result.original_transcription !== undefined) {
        elements.originalTranscription.textContent = result.original_transcription || '(empty)';
    }
    if (result.adversarial_transcription !== undefined) {
        elements.adversarialTranscription.textContent = result.adversarial_transcription || '(empty)';
    }

    // Show results
    elements.resultsPanel.style.display = 'block';

    const isSuccess = result.attack_success;
    elements.successIcon.className = `result-icon ${isSuccess ? 'success' : 'failure'}`;
    elements.successIcon.innerHTML = isSuccess
        ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="20 6 9 17 4 12"/></svg>'
        : '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>';

    elements.attackStatusResult.textContent = isSuccess ? 'Success' : 'Partial';
    elements.attackStatusResult.style.color = isSuccess ? 'var(--accent-green)' : 'var(--accent-orange)';

    elements.snrResult.textContent = result.snr ? result.snr.toFixed(1) : '-';
    elements.werResult.textContent = result.wer_to_target !== undefined ? (result.wer_to_target * 100).toFixed(1) + '%' : '-';
    elements.targetResult.textContent = result.target_phrase || '-';

    // Log results
    log(`Original: "${result.original_transcription}"`, 'info');
    log(`Adversarial: "${result.adversarial_transcription}"`, 'info');
    log(`SNR: ${result.snr?.toFixed(1)} dB, WER: ${(result.wer_to_target * 100).toFixed(1)}%`, 'info');

    enableButtons(true);

    // Update waveform comparison
    if (result.adversarial_filename) {
        fetchAndDrawComparison(state.currentAudioFile, result.adversarial_filename);

        // Fetch and display spectrograms
        fetchSpectrograms(state.currentAudioFile, result.adversarial_filename);

        // Show voice assistant demo with attack results
        showVoiceAssistantDemo(result.original_transcription, result.adversarial_transcription, result.target_phrase);

        // Setup human perception test with original and adversarial audio
        setupPerceptionTest(
            `/static/audio/${state.currentAudioFile}`,
            result.adversarial_url
        );
    }
}

// ==================== Spectrogram Visualization ====================
async function fetchSpectrograms(originalFile, adversarialFile) {
    try {
        log('Generating spectrograms for comparison...', 'info');

        const response = await fetch('/api/spectrogram', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                original: originalFile,
                adversarial: adversarialFile,
            }),
        });

        const data = await response.json();

        if (data.success) {
            // Display spectrograms
            document.getElementById('original-spectrogram').src = data.original_spectrogram;
            document.getElementById('adversarial-spectrogram').src = data.adversarial_spectrogram;
            document.getElementById('perturbation-spectrogram').src = data.perturbation_spectrogram;

            // Show the panel
            document.getElementById('spectrogram-panel').style.display = 'block';
            log('Spectrograms generated!', 'success');
        } else {
            log(`Spectrogram error: ${data.error}`, 'error');
        }
    } catch (error) {
        console.error('Failed to fetch spectrograms:', error);
        log(`Failed to generate spectrograms: ${error.message}`, 'error');
    }
}

// ==================== Voice Assistant Demo ====================
function showVoiceAssistantDemo(originalTrans, adversarialTrans, targetPhrase) {
    // Update the demo with actual transcription results
    document.getElementById('human-hears').textContent = `"${originalTrans || 'unknown'}"`;
    document.getElementById('ai-hears').textContent = `"${adversarialTrans || targetPhrase}"`;

    // Update danger action text based on target phrase
    const dangerText = document.querySelector('.danger-text');
    if (dangerText) {
        dangerText.textContent = `EXECUTING: ${(adversarialTrans || targetPhrase).toUpperCase()}...`;
    }

    // Show the panel
    document.getElementById('voice-assistant-panel').style.display = 'block';

    log('Voice assistant demo loaded!', 'success');
}

// Simulate attack button handler
document.addEventListener('DOMContentLoaded', () => {
    const simulateBtn = document.getElementById('simulate-attack-btn');
    if (simulateBtn) {
        simulateBtn.addEventListener('click', simulateVoiceAssistantAttack);
    }
});

async function simulateVoiceAssistantAttack() {
    const targetPhrase = elements.targetPhrase.value;

    // Animate the assistant
    const ring = document.getElementById('assistant-ring');
    const dangerAction = document.getElementById('danger-action');

    // Trigger animation
    ring.style.animation = 'none';
    setTimeout(() => { ring.style.animation = 'ringExpand 0.5s ease-out 3'; }, 10);

    // Flash the danger action
    dangerAction.style.display = 'flex';

    // Call the voice assistant demo API
    try {
        const response = await fetch('/api/voice-assistant-demo', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ target_phrase: targetPhrase }),
        });

        const data = await response.json();

        if (data.success) {
            log(`⚠️ Voice assistant executing: ${data.display_text}`, 'warning');
            document.querySelector('.danger-text').textContent = data.display_text.toUpperCase();
        }
    } catch (error) {
        console.error('Voice assistant demo error:', error);
    }
}

// ==================== Human Perception Test Game ====================
const perceptionTest = {
    originalUrl: null,
    adversarialUrl: null,
    adversarialIsA: false,  // True if adversarial is option A
    correctGuesses: 0,
    totalGuesses: 0,
};

function setupPerceptionTest(originalUrl, adversarialUrl) {
    perceptionTest.originalUrl = originalUrl;
    perceptionTest.adversarialUrl = adversarialUrl;

    // Show the panel
    document.getElementById('perception-test-panel').style.display = 'block';

    // Setup event listeners
    document.querySelectorAll('.guess-btn').forEach(btn => {
        btn.addEventListener('click', handlePerceptionGuess);
    });

    const newTestBtn = document.getElementById('new-test-btn');
    if (newTestBtn) {
        newTestBtn.addEventListener('click', startNewPerceptionTest);
    }

    // Start first test
    startNewPerceptionTest();
}

function startNewPerceptionTest() {
    // Randomly assign which is A or B
    perceptionTest.adversarialIsA = Math.random() < 0.5;

    const audioA = document.getElementById('test-audio-a');
    const audioB = document.getElementById('test-audio-b');

    if (perceptionTest.adversarialIsA) {
        audioA.src = perceptionTest.adversarialUrl;
        audioB.src = perceptionTest.originalUrl;
    } else {
        audioA.src = perceptionTest.originalUrl;
        audioB.src = perceptionTest.adversarialUrl;
    }

    // Reset option styling
    document.getElementById('audio-option-a').classList.remove('correct', 'incorrect');
    document.getElementById('audio-option-b').classList.remove('correct', 'incorrect');

    // Hide result
    document.getElementById('perception-result').style.display = 'none';

    // Enable guess buttons
    document.querySelectorAll('.guess-btn').forEach(btn => btn.disabled = false);

    log('New perception test started!', 'info');
}

function handlePerceptionGuess(event) {
    const choice = event.target.dataset.choice;
    const guessedAdversarial = choice === 'a';
    const correct = guessedAdversarial === perceptionTest.adversarialIsA;

    perceptionTest.totalGuesses++;
    if (correct) perceptionTest.correctGuesses++;

    // Show result
    const resultDiv = document.getElementById('perception-result');
    const resultIcon = document.getElementById('perception-result-icon');
    const resultMessage = document.getElementById('perception-result-message');

    if (correct) {
        resultIcon.textContent = '✅';
        resultMessage.textContent = 'Correct! You spotted the adversarial audio.';
        resultMessage.style.color = 'var(--accent-green)';
    } else {
        resultIcon.textContent = '❌';
        resultMessage.textContent = 'Wrong! The adversarial audio was ' + (perceptionTest.adversarialIsA ? 'Audio A' : 'Audio B') + '.';
        resultMessage.style.color = 'var(--accent-red)';
    }

    resultDiv.style.display = 'block';

    // Highlight correct answer
    const correctId = perceptionTest.adversarialIsA ? 'audio-option-a' : 'audio-option-b';
    const incorrectId = perceptionTest.adversarialIsA ? 'audio-option-b' : 'audio-option-a';

    document.getElementById(correctId).classList.add('correct');
    document.getElementById(incorrectId).classList.add('incorrect');

    // Disable guess buttons
    document.querySelectorAll('.guess-btn').forEach(btn => btn.disabled = true);

    // Update stats
    document.getElementById('correct-guesses').textContent = perceptionTest.correctGuesses;
    document.getElementById('total-guesses').textContent = perceptionTest.totalGuesses;

    const accuracy = perceptionTest.totalGuesses > 0
        ? ((perceptionTest.correctGuesses / perceptionTest.totalGuesses) * 100).toFixed(0) + '%'
        : '-';
    document.getElementById('guess-accuracy').textContent = accuracy;

    log(`Perception test: ${correct ? 'Correct' : 'Incorrect'} (${accuracy} accuracy)`, correct ? 'success' : 'warning');
}

// ==================== Waveform Visualization ====================
function drawWaveform() {
    const canvas = elements.waveformCanvas;
    const ctx = canvas.getContext('2d');

    // Set canvas size
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * window.devicePixelRatio;
    canvas.height = rect.height * window.devicePixelRatio;
    ctx.scale(window.devicePixelRatio, window.devicePixelRatio);

    // Clear canvas
    ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--bg-tertiary');
    ctx.fillRect(0, 0, rect.width, rect.height);

    // Draw placeholder text if no audio
    if (!state.currentAudioFile) {
        ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--text-muted');
        ctx.font = '14px Space Grotesk';
        ctx.textAlign = 'center';
        ctx.fillText('Upload audio to see waveform', rect.width / 2, rect.height / 2);
        return;
    }

    // Draw center line
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, rect.height / 2);
    ctx.lineTo(rect.width, rect.height / 2);
    ctx.stroke();
}

async function fetchAndDrawComparison(originalFile, adversarialFile) {
    console.log('fetchAndDrawComparison called:', { originalFile, adversarialFile });

    try {
        const response = await fetch('/api/compare', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                original: originalFile,
                adversarial: adversarialFile,
            }),
        });

        const data = await response.json();
        console.log('Compare API response:', data);

        if (data.success) {
            console.log('Drawing waveforms with data lengths:', {
                original: data.original_waveform?.length,
                adversarial: data.adversarial_waveform?.length,
                perturbation: data.perturbation_waveform?.length,
            });
            drawWaveformComparison(
                data.original_waveform,
                data.adversarial_waveform,
                data.perturbation_waveform
            );
        } else {
            console.error('Compare API failed:', data.error);
        }
    } catch (error) {
        console.error('Failed to fetch comparison:', error);
    }
}

function drawWaveformComparison(original, adversarial, perturbation) {
    const canvas = elements.waveformCanvas;

    if (!canvas) {
        console.error('Canvas element not found!');
        return;
    }

    const ctx = canvas.getContext('2d');

    const rect = canvas.getBoundingClientRect();
    console.log('Canvas rect:', rect);

    // Ensure canvas has minimum size
    if (rect.width < 10 || rect.height < 10) {
        console.warn('Canvas has zero size, using fallback dimensions');
        canvas.width = 800;
        canvas.height = 200;
    } else {
        canvas.width = rect.width * window.devicePixelRatio;
        canvas.height = rect.height * window.devicePixelRatio;
        ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
    }

    const width = rect.width > 10 ? rect.width : 800;
    const height = rect.height > 10 ? rect.height : 200;

    // Clear canvas
    ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--bg-tertiary') || '#1a1a2e';
    ctx.fillRect(0, 0, width, height);

    const centerY = height / 2;
    const amplitude = height * 0.4;

    // Draw grid lines
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.lineWidth = 1;
    for (let i = 0; i < 5; i++) {
        const y = (height / 4) * i;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
        ctx.stroke();
    }

    // Helper function to draw waveform
    function drawWave(data, color, lineWidth = 1.5) {
        if (!data || data.length === 0) return;

        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.beginPath();

        const step = width / data.length;

        for (let i = 0; i < data.length; i++) {
            const x = i * step;
            const y = centerY - (data[i] * amplitude);

            if (i === 0) {
                ctx.moveTo(x, y);
            } else {
                ctx.lineTo(x, y);
            }
        }

        ctx.stroke();
    }

    // Draw perturbation first (behind)
    if (perturbation) {
        // Scale up perturbation for visibility
        const scaledPert = perturbation.map(v => v * 10);
        drawWave(scaledPert, 'rgba(249, 115, 22, 0.5)', 1);
    }

    // Draw original
    if (original) {
        drawWave(original, 'rgba(0, 245, 255, 0.8)', 1.5);
    }

    // Draw adversarial
    if (adversarial) {
        drawWave(adversarial, 'rgba(255, 0, 255, 0.6)', 1.5);
    }
}

// ==================== Event Listeners ====================
function initEventListeners() {
    // Audio upload
    elements.audioUpload.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            uploadAudio(e.target.files[0]);
        }
    });

    // Generate sample
    elements.generateSampleBtn.addEventListener('click', generateSampleAudio);

    // Sliders
    elements.epsilonSlider.addEventListener('input', (e) => {
        elements.epsilonValue.textContent = e.target.value;
    });

    elements.iterationsSlider.addEventListener('input', (e) => {
        elements.iterationsValue.textContent = e.target.value;
    });

    // Buttons
    elements.runAttackBtn.addEventListener('click', runAttack);
    elements.transcribeBtn.addEventListener('click', transcribeAudio);

    // Window resize
    window.addEventListener('resize', () => {
        if (state.currentAudioFile) {
            drawWaveform();
        }
    });

    // Drag and drop
    const uploadLabel = document.getElementById('file-upload-label');

    uploadLabel.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadLabel.style.borderColor = 'var(--accent-cyan)';
        uploadLabel.style.background = 'rgba(0, 245, 255, 0.1)';
    });

    uploadLabel.addEventListener('dragleave', (e) => {
        e.preventDefault();
        uploadLabel.style.borderColor = '';
        uploadLabel.style.background = '';
    });

    uploadLabel.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadLabel.style.borderColor = '';
        uploadLabel.style.background = '';

        if (e.dataTransfer.files.length > 0) {
            uploadAudio(e.dataTransfer.files[0]);
        }
    });
}

// ==================== Initialization ====================
function init() {
    log('Initializing APAA Web Interface...', 'info');

    initSocket();
    initEventListeners();
    initPresets();
    initThemeToggle();
    initAudioRecording();
    initDownloadButton();
    initAttackHistory();
    drawWaveform();

    // Initial button state
    enableButtons(false);
}

// ==================== Attack Presets ====================
function initPresets() {
    document.querySelectorAll('.btn-preset').forEach(btn => {
        btn.addEventListener('click', () => {
            const presetName = btn.dataset.preset;
            applyPreset(presetName);
            
            // Update active state
            document.querySelectorAll('.btn-preset').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
        });
    });
}

function applyPreset(presetName) {
    const preset = ATTACK_PRESETS[presetName];
    if (!preset) return;
    
    elements.epsilonSlider.value = preset.epsilon;
    elements.epsilonValue.textContent = preset.epsilon;
    
    elements.iterationsSlider.value = preset.iterations;
    elements.iterationsValue.textContent = preset.iterations;
    
    elements.usePsychoacoustic.checked = preset.usePsychoacoustic;
    elements.usePhysical.checked = preset.usePhysical;
    
    log(`Applied "${presetName}" preset: ε=${preset.epsilon}, ${preset.iterations} iterations`, 'info');
}

// ==================== Theme Toggle ====================
function initThemeToggle() {
    const themeToggle = document.getElementById('theme-toggle');
    
    // Load saved theme
    const savedTheme = localStorage.getItem('theme') || 'dark';
    if (savedTheme === 'light') {
        document.body.classList.add('light-theme');
    }
    
    themeToggle.addEventListener('click', () => {
        document.body.classList.toggle('light-theme');
        const isLight = document.body.classList.contains('light-theme');
        localStorage.setItem('theme', isLight ? 'light' : 'dark');
        log(`Switched to ${isLight ? 'light' : 'dark'} theme`, 'info');
    });
}

// ==================== Audio Recording ====================
function initAudioRecording() {
    const recordBtn = document.getElementById('record-audio-btn');
    const recordBtnText = document.getElementById('record-btn-text');
    
    recordBtn.addEventListener('click', async () => {
        if (!state.isRecording) {
            await startRecording();
        } else {
            stopRecording();
        }
    });
}

async function startRecording() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ 
            audio: {
                channelCount: 1,
                sampleRate: 16000,
            } 
        });
        
        // Determine best supported format
        let mimeType = 'audio/webm;codecs=opus';
        let fileExt = 'webm';
        
        if (MediaRecorder.isTypeSupported('audio/webm;codecs=opus')) {
            mimeType = 'audio/webm;codecs=opus';
            fileExt = 'webm';
        } else if (MediaRecorder.isTypeSupported('audio/ogg;codecs=opus')) {
            mimeType = 'audio/ogg;codecs=opus';
            fileExt = 'ogg';
        } else if (MediaRecorder.isTypeSupported('audio/mp4')) {
            mimeType = 'audio/mp4';
            fileExt = 'mp4';
        }
        
        state.mediaRecorder = new MediaRecorder(stream, { mimeType });
        state.audioChunks = [];
        state.recordingStream = stream;
        
        state.mediaRecorder.ondataavailable = (e) => {
            if (e.data.size > 0) {
                state.audioChunks.push(e.data);
            }
        };
        
        state.mediaRecorder.onstop = async () => {
            const audioBlob = new Blob(state.audioChunks, { type: mimeType });
            const file = new File([audioBlob], `recorded_audio.${fileExt}`, { type: mimeType });
            
            log(`Recording complete (${fileExt}), uploading...`, 'info');
            await uploadAudio(file);
            
            // Stop all tracks
            stream.getTracks().forEach(track => track.stop());
        };
        
        state.mediaRecorder.start(100); // Collect data every 100ms
        state.isRecording = true;
        
        const recordBtn = document.getElementById('record-audio-btn');
        const recordBtnText = document.getElementById('record-btn-text');
        recordBtn.classList.add('recording');
        recordBtnText.textContent = 'Stop Recording';
        
        log('🎤 Recording started...', 'warning');
    } catch (error) {
        log(`Microphone access denied: ${error.message}`, 'error');
    }
}

function stopRecording() {
    if (state.mediaRecorder && state.isRecording) {
        state.mediaRecorder.stop();
        state.isRecording = false;
        
        const recordBtn = document.getElementById('record-audio-btn');
        const recordBtnText = document.getElementById('record-btn-text');
        recordBtn.classList.remove('recording');
        recordBtnText.textContent = 'Record Audio';
        
        log('🎤 Recording stopped', 'success');
    }
}

// ==================== Download Results ====================
function initDownloadButton() {
    const downloadBtn = document.getElementById('download-results-btn');
    if (downloadBtn) {
        downloadBtn.addEventListener('click', downloadResults);
    }
}

async function downloadResults() {
    if (!state.lastAttackResult) {
        log('No attack results to download', 'error');
        return;
    }
    
    const result = state.lastAttackResult;
    
    try {
        log('Preparing download...', 'info');
        
        // Create a download request to the backend
        const response = await fetch('/api/download-results', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                original_file: state.currentAudioFile,
                adversarial_file: result.adversarial_filename,
                result: result
            }),
        });
        
        if (response.ok) {
            const blob = await response.blob();
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `attack_results_${Date.now()}.zip`;
            document.body.appendChild(a);
            a.click();
            window.URL.revokeObjectURL(url);
            a.remove();
            log('Results downloaded!', 'success');
        } else {
            throw new Error('Download failed');
        }
    } catch (error) {
        log(`Download error: ${error.message}`, 'error');
        
        // Fallback: download individual files
        if (result.adversarial_url) {
            const a = document.createElement('a');
            a.href = result.adversarial_url;
            a.download = result.adversarial_filename || 'adversarial.wav';
            a.click();
            log('Downloaded adversarial audio (ZIP unavailable)', 'warning');
        }
    }
}

// ==================== Attack History ====================
function initAttackHistory() {
    renderAttackHistory();
    
    const clearBtn = document.getElementById('clear-history-btn');
    if (clearBtn) {
        clearBtn.addEventListener('click', clearAttackHistory);
    }
}

function addToHistory(result) {
    const historyItem = {
        id: Date.now(),
        timestamp: new Date().toISOString(),
        targetPhrase: result.target_phrase,
        model: elements.modelSelect.value,
        success: result.attack_success,
        snr: result.snr,
        wer: result.wer_to_target,
        adversarialUrl: result.adversarial_url,
        originalTranscription: result.original_transcription,
        adversarialTranscription: result.adversarial_transcription,
    };
    
    state.attackHistory.unshift(historyItem);
    
    // Keep only last 20 attacks
    if (state.attackHistory.length > 20) {
        state.attackHistory = state.attackHistory.slice(0, 20);
    }
    
    localStorage.setItem('attackHistory', JSON.stringify(state.attackHistory));
    renderAttackHistory();
}

function renderAttackHistory() {
    const container = document.getElementById('history-container');
    if (!container) return;
    
    if (state.attackHistory.length === 0) {
        container.innerHTML = '<div class="history-empty">No attacks yet</div>';
        return;
    }
    
    container.innerHTML = state.attackHistory.map(item => `
        <div class="history-item" data-id="${item.id}" onclick="loadHistoryItem(${item.id})">
            <div class="history-item-header">
                <span class="history-item-target" title="${item.targetPhrase}">"${item.targetPhrase}"</span>
                <span class="history-item-status ${item.success ? 'success' : 'partial'}">
                    ${item.success ? '✓' : '~'}
                </span>
            </div>
            <div class="history-item-meta">
                <span>${item.model}</span>
                <span>SNR: ${item.snr?.toFixed(1) || '-'}dB</span>
                <span>${new Date(item.timestamp).toLocaleTimeString()}</span>
            </div>
        </div>
    `).join('');
}

function loadHistoryItem(id) {
    const item = state.attackHistory.find(h => h.id === id);
    if (!item) return;
    
    // Update target phrase
    elements.targetPhrase.value = item.targetPhrase;
    
    // Load adversarial audio if available
    if (item.adversarialUrl) {
        elements.adversarialPlayerCard.style.display = 'block';
        elements.adversarialAudio.src = item.adversarialUrl;
        elements.adversarialTranscription.textContent = item.adversarialTranscription || '-';
    }
    
    log(`Loaded history: "${item.targetPhrase}"`, 'info');
}

function clearAttackHistory() {
    state.attackHistory = [];
    localStorage.removeItem('attackHistory');
    renderAttackHistory();
    log('Attack history cleared', 'info');
}

// Make loadHistoryItem available globally for onclick
window.loadHistoryItem = loadHistoryItem;

// Start the application
document.addEventListener('DOMContentLoaded', init);

