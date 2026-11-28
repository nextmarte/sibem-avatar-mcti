import './style.css';
import { FilesetResolver, FaceLandmarker, GestureRecognizer } from '@mediapipe/tasks-vision';
import { iconSvg, withIcon, escapeHtml } from './icons.js';
import {
  computeFaceDescriptor,
  computeFaceAppearanceFromRgba,
  updateRunningAppearance,
  addAppearanceTemplate,
  isSameForegroundPerson,
  matchVisitorProfile,
  updateRunningDescriptor,
  extractVisitorName,
  inferGenderFromTextOrName,
  classifyFaceExpression,
} from './visitorMemory.js';

const stageEl = document.getElementById('stage');
const videoFrameEl = document.getElementById('video-frame');
const avatarCanvas = document.getElementById('avatar-canvas');
const avatarCtx = avatarCanvas.getContext('2d');
const fallbackEl = document.getElementById('avatar-fallback');
const livePill = document.getElementById('live-pill');
const gazePill = document.getElementById('gaze-pill');
const audiencePill = document.getElementById('audience-pill');
const gesturePill = document.getElementById('gesture-pill');
const avatarDock = document.getElementById('avatar-dock');
const brandTitle = document.getElementById('brand-title');
const brandSub = document.getElementById('brand-sub');
const statusDot = document.getElementById('status-dot');
const statusBadge = document.getElementById('status-badge');
const telemetryBadge = document.getElementById('telemetry-badge');
const bannerEl = document.getElementById('banner');
const bannerText = document.getElementById('banner-text');

const liveBtn = document.getElementById('live-btn');
const quizBtn = document.getElementById('quiz-btn');
const simBtn = document.getElementById('sim-btn');
const pttBtn = document.getElementById('ptt-btn');
const cameraBtn = document.getElementById('camera-btn');
const mouseBtn = document.getElementById('mouse-btn');
const fullscreenBtn = document.getElementById('fullscreen-btn');
const portraitInput = document.getElementById('portrait-input');

const quizPanel = document.getElementById('quiz-panel');
const quizCatEl = document.getElementById('quiz-cat');
const quizProgressEl = document.getElementById('quiz-progress');
const quizStarsEl = document.getElementById('quiz-stars');
const quizTimerEl = document.getElementById('quiz-timer');
const quizRankBtn = document.getElementById('quiz-rank-btn');
const quizLobbyView = document.getElementById('quiz-lobby-view');
const quizLobbyForm = document.getElementById('quiz-lobby-form');
const quizLobbyNameInput = document.getElementById('quiz-lobby-name');
const quizLobbyStartBtn = document.getElementById('quiz-lobby-start-btn');
const quizLobbyRankLink = document.getElementById('quiz-lobby-rank-link');
const quizLobbyPodium = document.getElementById('quiz-lobby-podium');
const quizPlayView = document.getElementById('quiz-play-view');
const quizProgressFill = document.getElementById('quiz-progress-fill');
const quizPlayerChip = document.getElementById('quiz-player-chip');
const quizRecordBar = document.getElementById('quiz-record-bar');
const quizFeedbackEl = document.getElementById('quiz-feedback');
const quizQuestionEl = document.getElementById('quiz-question');
const quizOptionsEl = document.getElementById('quiz-options');
const quizCloseBtn = document.getElementById('quiz-close-btn');
const quizSkipBtn = document.getElementById('quiz-skip-btn');
const quizRestartBtn = document.getElementById('quiz-restart-btn');
const quizNewPlayerBtn = document.getElementById('quiz-new-player-btn');
const quizRankingView = document.getElementById('quiz-ranking-view');
const quizFinalBanner = document.getElementById('quiz-final-banner');
const quizRankMeta = document.getElementById('quiz-rank-meta');
const quizRankForm = document.getElementById('quiz-rank-form');
const quizRankNameInput = document.getElementById('quiz-rank-name-input');
const quizRankSaveBtn = document.getElementById('quiz-rank-save-btn');
const quizRankMsg = document.getElementById('quiz-rank-msg');
const quizRankList = document.getElementById('quiz-rank-list');
const quizNewRunBtn = document.getElementById('quiz-new-run-btn');
const quizNextPlayerBtn = document.getElementById('quiz-next-player-btn');
const quizRankBackBtn = document.getElementById('quiz-rank-back-btn');

const simPanel = document.getElementById('simulator-panel');
const simCloseBtn = document.getElementById('sim-close-btn');
const simStatusBadge = document.getElementById('sim-status-badge');
const simStep1 = document.getElementById('sim-step-1');
const simStep2 = document.getElementById('sim-step-2');
const simStep3 = document.getElementById('sim-step-3');
const simInvestInput = document.getElementById('sim-invest-input');
const simEco60 = document.getElementById('sim-eco-60');
const simEco80 = document.getElementById('sim-eco-80');
const simAskBtn = document.getElementById('sim-ask-btn');
const attractPill = document.getElementById('attract-pill');

const cameraPip = document.getElementById('camera-pip');
const webcamVideo = document.getElementById('webcam-video');
const webcamOverlay = document.getElementById('webcam-overlay');
const webcamOverlayCtx = webcamOverlay.getContext('2d');
const pipLabel = document.getElementById('pip-label');

const transcriptText = document.getElementById('transcript-text');
const topicTag = document.getElementById('topic-tag');
const micStateEl = document.getElementById('mic-state');
const chatForm = document.getElementById('chat-form');
const promptInput = document.getElementById('prompt-input');
const sendBtn = document.getElementById('send-btn');
const interruptBtn = document.getElementById('interrupt-btn');
const micBtn = document.getElementById('mic-btn');
const chips = document.getElementById('chips');

function hydrateStaticIcons() {
  for (const el of document.querySelectorAll('[data-icon]')) {
    const name = el.getAttribute('data-icon');
    if (!name) continue;
    const text = el.textContent.trim();
    const extraCls = name === 'live' ? 'sb-icon-pulse' : el.classList.contains('btn-icon') ? 'sb-icon-lg' : '';
    el.innerHTML = text ? withIcon(name, text, extraCls) : iconSvg(name, extraCls);
  }
}
hydrateStaticIcons();

const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
const clientSessionId =
  typeof crypto !== 'undefined' && crypto.randomUUID
    ? crypto.randomUUID()
    : `s_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;

const PAGE_BOOT_MS = Date.now();
const URL_PARAMS = new URLSearchParams(window.location.search);
const VISION_FORCE_CPU = URL_PARAMS.get('vision') === 'cpu';
const BARGE_IN_ENABLED = URL_PARAMS.get('bargein') !== '0';

let ws = null;
let wsConnectedAtMs = 0;
let liveMode = false;
let liveStartedAtMs = 0;
let liveConnectPromise = null;
let quizActive = false;
let activeQuizQuestionId = '';
let simActive = false;
let lastAttractWaveMs = 0;
let pttMode = localStorage.getItem('sibem_mic_mode') !== 'continuous';
let pttHolding = false;
let pttCommitGraceTimer = null;
let cameraActive = false;
let cameraToggling = false;
let lastPipLabelKey = '';
let lastAutoGreetMs = 0;
let mouseGazeActive = false;
let webcamStream = null;
let faceLandmarker = null;
let gestureRecognizer = null;
let webcamLoopId = null;
let lastGazeSentMs = 0;
let lastSmileSentMs = 0;

let avatarList = [];
let activeAvatarId = 'sibem';
let audience = 'adult';
let visitorGender = '';
let audienceManualOverride = false;
let lastAudienceCheckMs = 0;
let audienceCheckInFlight = false;
let faceMissingSinceMs = 0;
let visitorGreeted = false;
let stableFaceFrames = 0;
let awaitingNewVisitorGreet = false;
let hadPreviousVisitor = false;
let awaitingVisitorName = false;
let gestureHideTimer = null;
let lastVocalReactionMs = 0;
const lastGestureTriggerMs = {};
let candidateGesture = '';
let candidateGestureFrames = 0;
let candidateExpr = '';
let exprHoldStartMs = 0;
let lastDescriptorRefreshMs = 0;
let latestSceneSummary = '';
let swapMismatchFrames = 0;
let lastSwapCheckMs = 0;
let lastSwapTriggerMs = 0;
let visitorSwapInFlight = false;
let pendingQuizReset = false;
let latestFaceLandmarks = null;

const VISITOR_STORE_KEY = 'sibem_visitors_v3';
let lastUserInteractionMs = 0;
let lastDepartedVisitorId = '';
let lastDepartedAtMs = 0;
let audienceFlipStreak = 0;
let visitorProfiles = [];
try {
  const saved = JSON.parse(localStorage.getItem(VISITOR_STORE_KEY) || '[]');
  if (Array.isArray(saved)) visitorProfiles = saved;
} catch {
  visitorProfiles = [];
}
let currentVisitor = null;

const facePatchCanvas = document.createElement('canvas');
facePatchCanvas.width = 16;
facePatchCanvas.height = 16;
const facePatchCtx = facePatchCanvas.getContext('2d', { willReadFrequently: true });

/**
 * Extracts an eye-aligned 16x16 biometric face+hairline appearance signature from live webcam pixels.
 */
function extractFaceAppearance(landmarks) {
  if (!landmarks || !webcamVideo.videoWidth || !webcamVideo.videoHeight) return null;
  const le = landmarks[33];
  const re = landmarks[263];
  const fore = landmarks[10];
  const chin = landmarks[152];
  if (!le || !re || !fore || !chin) return null;

  const vw = webcamVideo.videoWidth;
  const vh = webcamVideo.videoHeight;
  const lex = le.x * vw;
  const ley = le.y * vh;
  const rex = re.x * vw;
  const rey = re.y * vh;
  const eyeDist = Math.hypot(rex - lex, rey - ley);
  if (eyeDist < 16) return null;

  const angle = Math.atan2(rey - ley, rex - lex);
  const cx = (lex + rex) * 0.5;
  const cy = (ley + rey) * 0.5 + eyeDist * 0.14;
  // Cover from hairline above forehead down to chin & beard
  const boxSize = Math.max(eyeDist * 2.55, Math.hypot((chin.x - fore.x) * vw, (chin.y - fore.y) * vh) * 1.25);

  facePatchCtx.save();
  facePatchCtx.clearRect(0, 0, 16, 16);
  facePatchCtx.translate(8, 8);
  facePatchCtx.scale(16 / boxSize, 16 / boxSize);
  facePatchCtx.rotate(-angle);
  facePatchCtx.drawImage(webcamVideo, -cx, -cy, vw, vh);
  facePatchCtx.restore();

  const imgData = facePatchCtx.getImageData(0, 0, 16, 16);
  return computeFaceAppearanceFromRgba(imgData.data, 16, 16);
}

function saveVisitorProfiles() {
  try {
    localStorage.setItem(VISITOR_STORE_KEY, JSON.stringify(visitorProfiles.slice(-30)));
  } catch {
    // Ignore storage quota errors
  }
}

function bindCurrentVisitorFromLandmarks(landmarks, { appearance = null, gender = '', audienceHint = '' } = {}) {
  const desc = computeFaceDescriptor(landmarks);
  const liveApp = appearance || extractFaceAppearance(landmarks);
  const matched = matchVisitorProfile(visitorProfiles, desc, {
    appearance: liveApp,
    gender,
    audience: audienceHint,
  });
  if (matched) {
    matched.profile.lastSeenAt = Date.now();
    if (desc) matched.profile.descriptor = updateRunningDescriptor(matched.profile.descriptor, desc, 0.15);
    if (liveApp) {
      matched.profile.appearance = updateRunningAppearance(matched.profile.appearance, liveApp, 0.15);
      matched.profile.appearances = addAppearanceTemplate(matched.profile.appearances, liveApp, 5);
    }
    currentVisitor = matched.profile;
    saveVisitorProfiles();
    return { profile: currentVisitor, isReturning: true };
  }
  const newProfile = {
    id: `v_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
    name: '',
    gender: gender || '',
    audience: audienceHint || audience || 'adult',
    descriptor: desc,
    appearance: liveApp,
    appearances: liveApp ? addAppearanceTemplate([], liveApp, 5) : [],
    history: [],
    lastSeenAt: Date.now(),
  };
  visitorProfiles.push(newProfile);
  if (visitorProfiles.length > 30) visitorProfiles = visitorProfiles.slice(-30);
  currentVisitor = newProfile;
  saveVisitorProfiles();
  return { profile: newProfile, isReturning: false };
}

function rememberVisitorName(name) {
  const clean = String(name || '').trim();
  if (!clean) return;
  if (!currentVisitor) {
    currentVisitor = {
      id: `v_${Date.now().toString(36)}`,
      name: clean,
      audience,
      descriptor: null,
      history: [],
      lastSeenAt: Date.now(),
    };
    visitorProfiles.push(currentVisitor);
  } else {
    currentVisitor.name = clean;
    currentVisitor.lastSeenAt = Date.now();
  }
  awaitingVisitorName = false;
  saveVisitorProfiles();
}

let activeAudio = null;
let audioWatchdogTimer = null;
let audioSyncInterval = null;
const audioQueue = [];
let speaking = false;
let busy = false;
let activeAbort = null;
let history = [];
let micPaused = false;
let recognition = null;
let recognitionActive = false;
let micRestartTimer = null;
let speechCommitTimer = null;
let speechTurnPendingText = '';
let userSpeaking = false;
let lastSpeakEndedMs = 0;

function setUiState(state, label) {
  statusDot.className = `dot ${state}`;
  statusBadge.textContent = label;
  videoFrameEl.classList.toggle('speaking', state === 'speaking');
}

function setBanner(visible, text = '') {
  bannerEl.classList.toggle('hidden', !visible);
  if (text) bannerText.textContent = text;
}

function updateLiveButton() {
  if (liveMode) {
    liveBtn.innerHTML = withIcon('stop', 'Encerrar');
    liveBtn.classList.remove('btn-accent');
    liveBtn.classList.add('btn-live-on');
  } else {
    liveBtn.innerHTML = withIcon('live', 'Iniciar Conversa', 'sb-icon-pulse');
    liveBtn.classList.remove('btn-live-on');
    liveBtn.classList.add('btn-accent');
  }
  livePill.classList.toggle('hidden', !liveMode);
}

function sendWsJson(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(obj));
  }
}

function reportClientEvent(event, detail = {}, level = 'info') {
  try {
    const body = JSON.stringify({
      sessionId: clientSessionId,
      event,
      level,
      detail,
    });
    if (navigator.sendBeacon) {
      const blob = new Blob([body], { type: 'application/json' });
      if (navigator.sendBeacon('/api/client-log', blob)) return;
    }
    void fetch('/api/client-log', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body,
      keepalive: true,
    }).catch(() => {});
  } catch {
    // Never interrupt UX on telemetry failure
  }
}

function sendGaze(nx, ny, detected, source) {
  const now = performance.now();
  if (now - lastGazeSentMs < 50 && detected) return; // ~20 Hz throttle
  lastGazeSentMs = now;
  gazePill.classList.toggle('hidden', !detected);
  sendWsJson({ type: 'gaze', x: nx, y: ny, detected, source });
}

function clearAudioWatchdog() {
  if (audioWatchdogTimer) {
    clearTimeout(audioWatchdogTimer);
    audioWatchdogTimer = null;
  }
}

function clearAudioSyncInterval() {
  if (audioSyncInterval) {
    clearInterval(audioSyncInterval);
    audioSyncInterval = null;
  }
}

function stopAudioPlayback() {
  clearAudioWatchdog();
  clearAudioSyncInterval();
  while (audioQueue.length > 0) {
    const dropped = audioQueue.shift();
    if (dropped?.url) {
      try {
        URL.revokeObjectURL(dropped.url);
      } catch {
        // ignore
      }
    }
  }
  if (activeAudio) {
    const prevSid = activeAudio._speechId || '';
    try {
      activeAudio.onended = null;
      activeAudio.onerror = null;
      activeAudio.onstalled = null;
      activeAudio.onplaying = null;
      activeAudio.onloadedmetadata = null;
      activeAudio.pause();
      URL.revokeObjectURL(activeAudio.src);
    } catch {
      // Ignore audio cleanup issues
    }
    activeAudio = null;
    if (prevSid) {
      sendWsJson({ type: 'audio_end', speechId: prevSid });
    }
  }
}

function finishSpeakingUi() {
  if (activeAudio || audioQueue.length > 0) return;
  stopBargeInWatch();
  speaking = false;
  lastSpeakEndedMs = Date.now();
  interruptBtn.classList.add('hidden');
  if (liveMode && !busy) {
    setUiState('ready', 'Ao vivo');
    scheduleMicRestart(480);
  }
}

function scheduleMicRestart(delayMs = 480) {
  if (micRestartTimer) {
    clearTimeout(micRestartTimer);
    micRestartTimer = null;
  }
  if (pttMode) {
    updatePttUi();
    return;
  }
  if (!liveMode || micPaused || busy || speaking || quizViewMode === 'lobby') return;
  micRestartTimer = setTimeout(() => {
    micRestartTimer = null;
    ensureLiveMicRunning();
  }, delayMs);
}

let speakStartedAtMs = 0;
let bargeInTimerId = null;
let bargeInSpeechStartMs = 0;

function stopBargeInWatch() {
  if (bargeInTimerId) {
    clearTimeout(bargeInTimerId);
    bargeInTimerId = null;
  }
  bargeInSpeechStartMs = 0;
}

function triggerVoiceBargeIn(rms = 0) {
  stopBargeInWatch();
  stopAudioPlayback();
  speaking = false;
  lastSpeakEndedMs = 0;
  interruptBtn.classList.add('hidden');
  sendWsJson({ type: 'interrupt' });
  void fetch('/api/interrupt', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sessionId: clientSessionId }),
  }).catch(() => {});
  setUiState('ready', 'Ouvindo você');
  reportClientEvent(
    'barge_in_voice',
    { rms: Number(rms.toFixed(4)), floor: Number(vadNoiseFloor.toFixed(4)) },
    'info',
  );
  vadLastVoiceMs = Date.now();
  void startScribeRecording({ isPtt: false }).then(() => {
    startScribeVadLoop();
  });
}

function startBargeInWatch() {
  stopBargeInWatch();
  if (!BARGE_IN_ENABLED || !liveMode || pttMode || micPaused || !canUseScribeStt()) return;
  if (!micAnalyser || !micTimeData) return;

  const step = () => {
    bargeInTimerId = null;
    if (!speaking || !liveMode || pttMode || micPaused || !micAnalyser || !micTimeData) {
      bargeInSpeechStartMs = 0;
      return;
    }
    if (busy || quizViewMode === 'lobby' || Date.now() - speakStartedAtMs < 500) {
      bargeInSpeechStartMs = 0;
      bargeInTimerId = setTimeout(step, 80);
      return;
    }
    micAnalyser.getFloatTimeDomainData(micTimeData);
    let sumSq = 0;
    for (let i = 0; i < micTimeData.length; i += 1) {
      const v = micTimeData[i];
      sumSq += v * v;
    }
    const rms = Math.sqrt(sumSq / micTimeData.length);
    const now = Date.now();
    // Calibrated for headset mic in noisy booth: ignores "aham" & distant chatter, triggers on clear near-field speech
    const bargeThreshold = Math.max(0.080, vadNoiseFloor * 3.5);
    if (rms >= bargeThreshold) {
      if (!bargeInSpeechStartMs) bargeInSpeechStartMs = now;
      else if (now - bargeInSpeechStartMs >= 320) {
        triggerVoiceBargeIn(rms);
        return;
      }
    } else {
      bargeInSpeechStartMs = 0;
    }
    bargeInTimerId = setTimeout(step, 75);
  };
  bargeInTimerId = setTimeout(step, 200);
}

async function startNextQueuedSpeech({ isFreshStart = false } = {}) {
  if (activeAudio || audioQueue.length === 0) return;
  const next = audioQueue.shift();
  const url = next.url;
  const audio = next.audio;
  const speechId = String(next.speechId || '');
  audio._speechId = speechId;
  activeAudio = audio;
  speaking = true;
  if (isFreshStart) speakStartedAtMs = Date.now();
  interruptBtn.classList.remove('hidden');
  setUiState('speaking', 'Falando');
  stopLiveMic();
  startBargeInWatch();

  let settledAudio = false;
  const settleAudio = (reason = 'ended') => {
    if (settledAudio) return;
    settledAudio = true;
    clearAudioWatchdog();
    clearAudioSyncInterval();
    audio.onended = null;
    audio.onerror = null;
    audio.onstalled = null;
    audio.onplaying = null;
    audio.onloadedmetadata = null;
    if (speechId) {
      sendWsJson({ type: 'audio_end', speechId });
    }
    if (reason !== 'ended') {
      try {
        audio.pause();
      } catch {
        // ignore
      }
      reportClientEvent('audio_recovery', { reason }, 'warn');
    }
    if (activeAudio === audio) activeAudio = null;
    try {
      URL.revokeObjectURL(url);
    } catch {
      // ignore
    }
    if (audioQueue.length > 0) {
      void startNextQueuedSpeech({ isFreshStart: false });
    } else {
      finishSpeakingUi();
    }
  };

  const armWatchdog = (ms) => {
    clearAudioWatchdog();
    audioWatchdogTimer = setTimeout(() => {
      if (activeAudio === audio) {
        settleAudio('watchdog_timeout');
      }
    }, ms);
  };

  audio.onplaying = () => {
    if (settledAudio || activeAudio !== audio || !speechId) return;
    sendWsJson({ type: 'audio_sync', speechId, t: Number(audio.currentTime || 0) });
    clearAudioSyncInterval();
    audioSyncInterval = setInterval(() => {
      if (settledAudio || activeAudio !== audio || audio.paused || audio.ended) {
        clearAudioSyncInterval();
        return;
      }
      sendWsJson({ type: 'audio_sync', speechId, t: Number(audio.currentTime || 0) });
    }, 220);
  };

  audio.onended = () => settleAudio('ended');
  audio.onerror = () => settleAudio('audio_error');
  audio.onstalled = () => {
    // Allow brief recovery; if still stalled after 5s, advance queue so speaking never locks up
    armWatchdog(5000);
  };
  audio.onloadedmetadata = () => {
    if (Number.isFinite(audio.duration) && audio.duration > 0) {
      armWatchdog(Math.min(35000, Math.max(8000, Math.ceil((audio.duration + 4.5) * 1000))));
    }
  };
  armWatchdog(28000);

  void audio.play().catch((err) => {
    console.warn('[audio play]', err);
    reportClientEvent('audio_play_error', { message: String(err?.message || err) }, 'error');
    settleAudio('play_rejected');
  });
}

function playSpeechBase64(b64, mime = 'audio/mpeg', speechId = '') {
  if (!b64) return;
  if (audioQueue.length >= 6) {
    const dropped = audioQueue.shift();
    if (dropped?.url) {
      try {
        URL.revokeObjectURL(dropped.url);
      } catch {
        // ignore
      }
    }
  }
  // Decode & preload immediately so chained sentences start in <10ms with zero inter-chunk stutter
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
  const blob = new Blob([bytes], { type: mime });
  const url = URL.createObjectURL(blob);
  const audio = new Audio(url);
  audio.playsInline = true;
  audio.preload = 'auto';
  audioQueue.push({ url, audio, speechId });
  if (!activeAudio) {
    void startNextQueuedSpeech({ isFreshStart: true });
  }
}

let frameRendering = false;
let pendingFrameBuffer = null;
let framePaintWaiters = [];
let wsFramesReceived = 0;
let wsLastAckedFrame = 0;
let wsLastAckSentMs = 0;

function flushWsFrameAck(force = false) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  if (wsFramesReceived <= wsLastAckedFrame) return;
  const now = performance.now();
  if (!force && wsFramesReceived - wsLastAckedFrame < 5 && now - wsLastAckSentMs < 180) return;
  wsLastAckedFrame = wsFramesReceived;
  wsLastAckSentMs = now;
  sendWsJson({ type: 'ack', n: wsFramesReceived });
}

function enqueueIncomingFrame(arrayBuffer) {
  wsFramesReceived += 1;
  // Overwrite any un-decoded older burst frame immediately so TCP bursts NEVER play in fast-forward
  pendingFrameBuffer = arrayBuffer;
  flushWsFrameAck(false);
  if (!frameRendering) {
    void drawLatestPendingFrame();
  }
}

function waitForNextCanvasFrame(maxWaitMs = 55) {
  return new Promise((resolve) => {
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(finish, maxWaitMs);
    framePaintWaiters.push(finish);
  });
}

async function drawLatestPendingFrame() {
  if (frameRendering || !pendingFrameBuffer) return;
  frameRendering = true;
  try {
    while (pendingFrameBuffer) {
      const nextBuf = pendingFrameBuffer;
      pendingFrameBuffer = null;
      let bmp = null;
      try {
        const blob = new Blob([nextBuf], { type: 'image/jpeg' });
        bmp = await createImageBitmap(blob);
        if (avatarCanvas.width !== bmp.width || avatarCanvas.height !== bmp.height) {
          avatarCanvas.width = bmp.width;
          avatarCanvas.height = bmp.height;
        }
        avatarCtx.drawImage(bmp, 0, 0);
        avatarCanvas.classList.add('live');
        if (framePaintWaiters.length > 0) {
          const waiters = framePaintWaiters.splice(0, framePaintWaiters.length);
          for (const fn of waiters) fn();
        }
      } catch {
        // Ignore single corrupted frame without breaking render loop
      } finally {
        if (bmp) {
          try {
            bmp.close();
          } catch {
            // ignore
          }
        }
      }
      // If a burst arrived during decode, yield one animation frame so it coalesces cleanly without fast-forward
      if (pendingFrameBuffer) {
        await new Promise((r) => requestAnimationFrame(r));
      }
    }
  } finally {
    frameRendering = false;
    if (pendingFrameBuffer) {
      void drawLatestPendingFrame();
    }
  }
}

let cachedWorkerWsUrl = null;
let serverSttAvailable = false;
async function resolveAvatarWsUrl() {
  if (!cachedWorkerWsUrl) {
    try {
      const r = await fetch('/api/livez', { cache: 'no-store' });
      if (r.ok) {
        const info = await r.json();
        if (info?.workerWsUrl) cachedWorkerWsUrl = info.workerWsUrl;
        serverSttAvailable = info?.sttProvider === 'elevenlabs-scribe-v2';
      }
    } catch {
      // fall back to local/same-origin proxy below
    }
  }
  const sidParam = `sessionId=${encodeURIComponent(clientSessionId)}`;
  if (
    cachedWorkerWsUrl &&
    (cachedWorkerWsUrl.startsWith('wss://') ||
      (cachedWorkerWsUrl.startsWith('ws://') &&
        ['localhost', '127.0.0.1'].includes(location.hostname)))
  ) {
    const sep = cachedWorkerWsUrl.includes('?') ? '&' : '?';
    return `${cachedWorkerWsUrl}${sep}${sidParam}`;
  }
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${location.host}/ws/avatar?${sidParam}`;
}

function connectAvatarWs() {
  return new Promise((resolve, reject) => {
    const startedAt = Date.now();
    let settled = false;
    let retryTimer = null;

    const fail = (message) => {
      if (settled) return;
      settled = true;
      if (retryTimer) {
        clearTimeout(retryTimer);
        retryTimer = null;
      }
      reject(new Error(message));
    };

    const tryConnect = async () => {
      if (settled || !liveMode) {
        fail('A conexão com a Sibem foi encerrada antes de iniciar. Tente novamente.');
        return;
      }
      const wsUrl = await resolveAvatarWsUrl();
      if (settled || !liveMode) {
        fail('A conexão com a Sibem foi encerrada antes de iniciar. Tente novamente.');
        return;
      }

      const socket = new WebSocket(wsUrl);
      socket.binaryType = 'arraybuffer';
      ws = socket;
      let retryScheduled = false;

      const scheduleRetryOrFail = (errMsg) => {
        if (settled || retryScheduled) return;
        if (liveMode && Date.now() - startedAt < 150000) {
          retryScheduled = true;
          setBanner(true, 'Ligando a Sibem... aguarde alguns instantes.');
          retryTimer = setTimeout(() => {
            retryTimer = null;
            void tryConnect();
          }, 2500);
          return;
        }
        fail(errMsg);
      };

      socket.onmessage = (ev) => {
        if (typeof ev.data !== 'string') {
          enqueueIncomingFrame(ev.data);
          return;
        }
        const msg = JSON.parse(ev.data);
        if (msg.type === 'ready') {
          wsConnectedAtMs = Date.now();
          wsFramesReceived = 0;
          wsLastAckedFrame = 0;
          wsLastAckSentMs = 0;
          if (!settled) {
            settled = true;
            if (retryTimer) {
              clearTimeout(retryTimer);
              retryTimer = null;
            }
            resolve(socket);
          }
          setBanner(false);
          setUiState('ready', 'Ao vivo');
        } else if (msg.type === 'status') {
          if (msg.message) setBanner(true, msg.message);
        } else if (msg.type === 'telemetry') {
          // Telemetry omitted from end-user UI
        } else if (msg.type === 'speech_start') {
          playSpeechBase64(msg.audioBase64, msg.mime || 'audio/mpeg', msg.speechId || '');
        } else if (msg.type === 'speech_end') {
          if (!activeAudio && audioQueue.length === 0) {
            finishSpeakingUi();
          }
        }
      };

      socket.onerror = () => {
        scheduleRetryOrFail('Não foi possível conectar ao atendimento ao vivo. Tente novamente.');
      };

      socket.onclose = (ev) => {
        if (ws === socket) {
          ws = null;
          wsConnectedAtMs = 0;
        }
        if (telemetryBadge) telemetryBadge.classList.add('hidden');
        pendingFrameBuffer = null;
        if (!liveMode) {
          avatarCanvas.classList.remove('live');
        }
        if (!settled) {
          scheduleRetryOrFail('A conexão com a Sibem foi encerrada antes de iniciar. Tente novamente.');
          return;
        }
        if (liveMode) {
          const isProactive = ev?.code === 4000;
          if (!isProactive) {
            reportClientEvent('ws_closed_unexpected', { code: ev?.code, reason: ev?.reason || '' }, 'warn');
          }
          scheduleSilentWsReconnect({ silent: isProactive });
        }
      };
    };

    void tryConnect();
  });
}

let wsReconnectTimer = null;
let wsReconnectAttempt = 0;
let screenWakeLock = null;

async function acquireScreenWakeLock() {
  try {
    if ('wakeLock' in navigator && !screenWakeLock) {
      screenWakeLock = await navigator.wakeLock.request('screen');
      screenWakeLock.addEventListener('release', () => {
        screenWakeLock = null;
      });
    }
  } catch {
    // Wake Lock not supported or blocked in background tab
  }
}

function releaseScreenWakeLock() {
  if (screenWakeLock) {
    try {
      void screenWakeLock.release();
    } catch {
      // ignore
    }
    screenWakeLock = null;
  }
}

document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && liveMode) {
    void acquireScreenWakeLock();
  }
});

function scheduleSilentWsReconnect({ silent = false } = {}) {
  if (!liveMode || wsReconnectTimer) return;
  wsReconnectAttempt += 1;
  const delayMs = silent ? 250 : Math.min(6000, 1000 * wsReconnectAttempt);
  if (!silent) {
    setUiState('connecting', 'Reconectando...');
    setBanner(true, 'Oscilação de rede detectada — reconectando com a Sibem automaticamente...');
  }
  wsReconnectTimer = setTimeout(async () => {
    wsReconnectTimer = null;
    if (!liveMode) return;
    try {
      await connectAvatarWs();
      wsReconnectAttempt = 0;
      setBanner(false);
      setUiState('ready', 'Ao vivo');
      ensureLiveMicRunning();
      if (!silent) {
        reportClientEvent('ws_reconnected', { ok: true }, 'info');
      }
    } catch {
      if (liveMode) scheduleSilentWsReconnect({ silent: false });
    }
  }, delayMs);
}

async function startLive({ greet = true } = {}) {
  if (liveMode) {
    if (liveConnectPromise) {
      await liveConnectPromise.catch(() => {});
    }
    return;
  }
  liveMode = true;
  wsReconnectAttempt = 0;
  if (wsReconnectTimer) {
    clearTimeout(wsReconnectTimer);
    wsReconnectTimer = null;
  }
  updateLiveButton();
  setUiState('connecting', 'Ligando...');
  setBanner(true, 'Ligando a Sibem... na primeira conexão pode levar cerca de 30 segundos.');
  void acquireScreenWakeLock();

  const connectPromise = connectAvatarWs();
  liveConnectPromise = connectPromise;
  try {
    await connectPromise;
    if (liveConnectPromise === connectPromise) liveConnectPromise = null;
    liveStartedAtMs = Date.now();
    reportClientEvent('session_start', { pttMode, tvMode: stageEl.classList.contains('expanded') });
    ensureLiveMicRunning();
    if (greet) {
      if (!currentVisitor?.name) awaitingVisitorName = true;
      void runTurn({ mode: 'greet' });
    }
  } catch (err) {
    if (liveConnectPromise === connectPromise) liveConnectPromise = null;
    liveMode = false;
    releaseScreenWakeLock();
    updateLiveButton();
    setBanner(false);
    setUiState('error', 'Indisponível');
    transcriptText.textContent = err.message;
    reportClientEvent('session_start_error', { message: String(err?.message || err) }, 'error');
  }
}

function stopLive() {
  const wasActive = liveMode || Boolean(ws);
  liveMode = false;
  if (wsReconnectTimer) {
    clearTimeout(wsReconnectTimer);
    wsReconnectTimer = null;
  }
  wsReconnectAttempt = 0;
  releaseScreenWakeLock();
  updateLiveButton();
  stopLiveMic();
  releaseScribeMic();
  stopAudioPlayback();
  if (activeAbort) activeAbort.abort();
  if (ws) {
    try {
      ws.close(1000, 'user_stop');
    } catch {
      // ignore
    }
    ws = null;
  }
  if (cameraActive && wasActive) {
    void toggleWebcam();
  }
  saveVisitorProfiles();
  currentVisitor = null;
  visitorGender = '';
  renderQuizPanel({ active: false });
  setSimulatorOpen(false);
  if (attractPill) attractPill.classList.add('hidden');
  pendingFrameBuffer = null;
  avatarCanvas.classList.remove('live');
  if (telemetryBadge) telemetryBadge.classList.add('hidden');
  gazePill.classList.add('hidden');
  visitorGreeted = false;
  stableFaceFrames = 0;
  awaitingNewVisitorGreet = false;
  awaitingVisitorName = false;
  candidateExpr = '';
  exprHoldStartMs = 0;
  setUiState('ready', 'Aguardando');
  statusDot.className = 'dot';
}

const cleanupSessionOnExit = () => {
  if (liveMode || ws || cameraActive) {
    stopLive();
  }
};
window.addEventListener('pagehide', cleanupSessionOnExit);
window.addEventListener('beforeunload', cleanupSessionOnExit);

function disposeVisionModels() {
  if (faceLandmarker) {
    try {
      faceLandmarker.close();
    } catch {
      // ignore
    }
    faceLandmarker = null;
  }
  if (gestureRecognizer) {
    try {
      gestureRecognizer.close();
    } catch {
      // ignore
    }
    gestureRecognizer = null;
  }
}

let visionFilesetPromise = null;
let gestureLoadingPromise = null;
let lastFaceInferMs = 8;

async function getVisionFileset() {
  if (!visionFilesetPromise) {
    visionFilesetPromise = FilesetResolver.forVisionTasks('/mediapipe/wasm');
  }
  return visionFilesetPromise;
}

async function ensureGestureRecognizer({ forceCpu = false } = {}) {
  if (gestureRecognizer) return gestureRecognizer;
  if (gestureLoadingPromise) return gestureLoadingPromise;
  gestureLoadingPromise = (async () => {
    const vision = await getVisionFileset();
    const useGpuFirst = !VISION_FORCE_CPU && !forceCpu;
    if (useGpuFirst) {
      try {
        gestureRecognizer = await GestureRecognizer.createFromOptions(vision, {
          baseOptions: { modelAssetPath: '/mediapipe/gesture_recognizer.task', delegate: 'GPU' },
          runningMode: 'VIDEO',
          numHands: 1,
        });
        return gestureRecognizer;
      } catch {
        // fallback below
      }
    }
    gestureRecognizer = await GestureRecognizer.createFromOptions(vision, {
      baseOptions: { modelAssetPath: '/mediapipe/gesture_recognizer.task', delegate: 'CPU' },
      runningMode: 'VIDEO',
      numHands: 1,
    });
    return gestureRecognizer;
  })().finally(() => {
    gestureLoadingPromise = null;
  });
  return gestureLoadingPromise;
}

async function ensureVisionModels({ forceCpu = false } = {}) {
  if (faceLandmarker) return;
  const vision = await getVisionFileset();
  const useGpuFirst = !VISION_FORCE_CPU && !forceCpu;
  const createFace = async (delegate) =>
    FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: '/mediapipe/face_landmarker.task',
        delegate,
      },
      runningMode: 'VIDEO',
      numFaces: 1,
      outputFaceBlendshapes: true,
    });

  if (useGpuFirst) {
    try {
      faceLandmarker = await createFace('GPU');
      return;
    } catch {
      // Fall back to CPU delegate if WebGL is unavailable
    }
  }
  faceLandmarker = await createFace('CPU');
}

const CHIPS_BY_AUDIENCE = {
  adult: [
    {
      icon: 'building',
      label: 'Trabalho do MCTI e Lei do Bem',
      q: 'Como funciona o trabalho do MCTI com a Lei do Bem e os números do Guia 2026?',
    },
    {
      label: 'Regra de Ouro PD&I',
      q: 'Qual é a Regra de Ouro da PD&I segundo o Guia MCTI/UFF?',
    },
    {
      label: 'Software e TIC',
      q: 'Projeto de software ERP ou tecnologia madura entra na Lei do Bem?',
    },
    {
      label: 'TRL e FORMP&D',
      q: 'Como funciona o TRL e os limites de caracteres do FORMP&D?',
    },
    {
      icon: 'spark',
      label: 'Como a Sibem funciona?',
      q: 'Como você foi criada e quais tecnologias de inteligência artificial fazem você funcionar?',
    },
    {
      icon: 'quiz',
      label: 'Meu projeto entra?',
      q: 'Como sei se o projeto da minha empresa entra na Lei do Bem? Pode fazer uma simulação rápida comigo e dar exemplos?',
    },
  ],
  child: [
    {
      icon: 'rocket',
      label: 'História de foguetes',
      q: 'Me conta uma história bem legal e completa sobre foguetes e viagens ao espaço!',
    },
    {
      icon: 'spark',
      label: 'História da Lei do Bem',
      q: 'Me conta uma história divertida sobre como a Lei do Bem ajuda inventores a criar coisas incríveis!',
    },
    {
      icon: 'quiz',
      label: 'Quiz de ciência!',
      q: 'Vamos jogar um quiz bem divertido de ciência, espaço, robôs e Lei do Bem valendo estrelas!',
    },
    {
      icon: 'atom',
      label: 'Curiosidade de ciência',
      q: 'Me conta uma curiosidade surpreendente sobre dinossauros, planetas ou robôs!',
    },
    {
      icon: 'bot',
      label: 'Como você ganha vida?',
      q: 'Sibem, como você foi criada e como consegue me ver, ouvir e conversar comigo?',
    },
  ],
};

function renderChipsForAudience(nextAudience) {
  const list = CHIPS_BY_AUDIENCE[nextAudience === 'child' ? 'child' : 'adult'];
  chips.innerHTML = '';
  for (const item of list) {
    const btn = document.createElement('button');
    btn.className = 'chip';
    btn.type = 'button';
    btn.setAttribute('data-q', item.q);
    btn.innerHTML = item.icon ? withIcon(item.icon, item.label, 'sb-icon-sm') : escapeHtml(item.label);
    chips.appendChild(btn);
  }
}

function updateAudienceUi(nextAudience) {
  audience = nextAudience === 'child' ? 'child' : 'adult';
  audiencePill.classList.remove('hidden');
  audiencePill.classList.toggle('child', audience === 'child');
  audiencePill.innerHTML =
    audience === 'child' ? withIcon('child', 'Infantil', 'sb-icon-sm') : withIcon('adult', 'Adulto', 'sb-icon-sm');
  renderChipsForAudience(audience);
}

function showGestureUi(label, iconName = 'spark') {
  gesturePill.innerHTML = withIcon(iconName, label, 'sb-icon-sm');
  gesturePill.classList.remove('hidden');
  if (gestureHideTimer) clearTimeout(gestureHideTimer);
  gestureHideTimer = setTimeout(() => {
    gesturePill.classList.add('hidden');
  }, 2400);
}

const GESTURE_LABELS = {
  thumbs_up: 'Joinha!',
  thumbs_down: 'Negativo!',
  head_yes: 'Sim (Aceno)!',
  head_no: 'Não (Cabeça)!',
  wave: 'Aceno!',
  victory: 'Vitória!',
  smile: 'Sorriso!',
  joy: 'Alegria / Felicidade!',
  sadness: 'Tristeza',
  surprise: 'Surpresa!',
};

const GESTURE_ICONS = {
  thumbs_up: 'thumbUp',
  thumbs_down: 'thumbDown',
  head_yes: 'check',
  head_no: 'headNo',
  wave: 'wave',
  victory: 'victory',
  smile: 'smile',
  joy: 'joy',
  sadness: 'sad',
  surprise: 'surprise',
};

const headMotionHistory = [];
let lastHeadDetectCooldownMs = 0;

function detectHeadGestureFromLandmarks(landmarks, tsMs) {
  if (busy || speaking || userSpeaking) {
    headMotionHistory.length = 0;
    return '';
  }

  const noseTip = landmarks[1];
  const leftCheek = landmarks[234];
  const rightCheek = landmarks[454];
  const leftEye = landmarks[33];
  const rightEye = landmarks[263];
  if (!noseTip || !leftCheek || !rightCheek || !leftEye || !rightEye) return '';

  const faceW = Math.hypot(rightCheek.x - leftCheek.x, rightCheek.y - leftCheek.y);
  if (faceW < 0.06) return '';

  const midCheekX = (leftCheek.x + rightCheek.x) * 0.5;
  const midEyeY = (leftEye.y + rightEye.y) * 0.5;
  const yawRel = (noseTip.x - midCheekX) / faceW;
  const pitchRel = (noseTip.y - midEyeY) / faceW;

  headMotionHistory.push({ t: tsMs, yawRel, pitchRel });
  while (headMotionHistory.length > 0 && tsMs - headMotionHistory[0].t > 850) {
    headMotionHistory.shift();
  }
  if (headMotionHistory.length < 10 || tsMs - lastHeadDetectCooldownMs < 4500) return '';

  let minY = Infinity, maxY = -Infinity, sumY = 0;
  let minP = Infinity, maxP = -Infinity, sumP = 0;
  for (const s of headMotionHistory) {
    if (s.yawRel < minY) minY = s.yawRel;
    if (s.yawRel > maxY) maxY = s.yawRel;
    sumY += s.yawRel;
    if (s.pitchRel < minP) minP = s.pitchRel;
    if (s.pitchRel > maxP) maxP = s.pitchRel;
    sumP += s.pitchRel;
  }
  const meanY = sumY / headMotionHistory.length;
  const meanP = sumP / headMotionHistory.length;
  const yawRange = maxY - minY;
  const pitchRange = maxP - minP;

  const countCrossings = (key, mean, deadband) => {
    let prevSign = 0;
    let flips = 0;
    for (const s of headMotionHistory) {
      const d = s[key] - mean;
      const sign = d > deadband ? 1 : d < -deadband ? -1 : 0;
      if (sign !== 0 && prevSign !== 0 && sign !== prevSign) flips += 1;
      if (sign !== 0) prevSign = sign;
    }
    return flips;
  };

  const yawFlips = countCrossings('yawRel', meanY, 0.055);
  const pitchFlips = countCrossings('pitchRel', meanP, 0.032);

  if (
    pitchRange >= 0.115 &&
    pitchFlips >= 3 &&
    maxP - meanP > 0.04 &&
    meanP - minP > 0.04 &&
    pitchRange > yawRange * 1.5
  ) {
    headMotionHistory.length = 0;
    lastHeadDetectCooldownMs = tsMs;
    return 'head_yes';
  }
  if (
    yawRange >= 0.24 &&
    yawFlips >= 3 &&
    maxY - meanY > 0.085 &&
    meanY - minY > 0.085 &&
    yawRange > pitchRange * 1.6
  ) {
    headMotionHistory.length = 0;
    lastHeadDetectCooldownMs = tsMs;
    return 'head_no';
  }
  return '';
}

function mapMediaPipeGesture(rawName) {
  if (rawName === 'Thumb_Up') return 'thumbs_up';
  if (rawName === 'Thumb_Down') return 'thumbs_down';
  if (rawName === 'Open_Palm') return 'wave';
  if (rawName === 'Victory') return 'victory';
  return '';
}

const VOCAL_GESTURES = new Set(['wave', 'thumbs_up', 'victory', 'thumbs_down', 'head_yes', 'head_no']);

function handleConfirmedGesture(kind) {
  if (!kind || userSpeaking) return;
  const now = Date.now();
  const prev = lastGestureTriggerMs[kind] || 0;
  if (now - prev < 9000) return;
  lastGestureTriggerMs[kind] = now;

  showGestureUi(GESTURE_LABELS[kind] || kind, GESTURE_ICONS[kind] || 'spark');
  // Map expanded facial expressions safely to Modal worker reaction kinds
  const workerReactionKind = kind === 'joy' || kind === 'surprise' ? 'smile' : kind;
  if (kind !== 'sadness') {
    sendWsJson({ type: 'reaction', kind: workerReactionKind, strength: 1.0, duration: 2.1 });
    if (!liveMode || !ws || ws.readyState !== WebSocket.OPEN) {
      void fetch('/api/reaction', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sessionId: clientSessionId, kind: workerReactionKind, strength: 1.0, duration: 2.1 }),
      }).catch(() => {});
    }
  } else {
    sendWsJson({ type: 'smile', level: 0 });
  }

  // Only react vocally to explicit intentional hand/head gestures (never while mic/STT is active or right after startup)
  if (
    VOCAL_GESTURES.has(kind) &&
    liveMode &&
    !busy &&
    !speaking &&
    !userSpeaking &&
    !scribeTranscribing &&
    !quizActive &&
    Date.now() - liveStartedAtMs > 5000 &&
    now - lastVocalReactionMs > 16000
  ) {
    lastVocalReactionMs = now;
    void runTurn({ mode: 'gesture', gesture: kind });
  }
}

const audienceCanvas = document.createElement('canvas');
audienceCanvas.width = 384;
audienceCanvas.height = 288;
const audienceCtx = audienceCanvas.getContext('2d');

function captureWebcamSnapshotBase64(quality = 0.76) {
  if (!cameraActive || !webcamVideo.videoWidth || !webcamVideo.videoHeight) return '';
  try {
    audienceCtx.drawImage(webcamVideo, 0, 0, audienceCanvas.width, audienceCanvas.height);
    const dataUrl = audienceCanvas.toDataURL('image/jpeg', quality);
    return dataUrl.split(',')[1] || '';
  } catch {
    return '';
  }
}

async function checkAudienceFromVideo(
  _landmarks = null,
  { force = false, timeoutMs = 4000, allowChildToAdult = false, applyToCurrent = true } = {},
) {
  if (!webcamVideo.videoWidth) return { audience, gender: visitorGender, sceneSummary: latestSceneSummary };
  if (audienceCheckInFlight && !force) return { audience, gender: visitorGender, sceneSummary: latestSceneSummary };
  const now = Date.now();
  if (!force && now - lastAudienceCheckMs < 18000) {
    return { audience, gender: visitorGender, sceneSummary: latestSceneSummary };
  }
  lastAudienceCheckMs = now;
  audienceCheckInFlight = true;
  let detectedAudience = audience;
  let detectedGender = '';
  let detectedScene = latestSceneSummary;
  try {
    const b64 = captureWebcamSnapshotBase64(0.76);
    if (!b64) return { audience, gender: visitorGender, sceneSummary: latestSceneSummary };
    const r = await fetch('/api/audience', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ imageBase64: b64 }),
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (r.ok) {
      const data = await r.json();
      if (data.sceneSummary) {
        detectedScene = String(data.sceneSummary).trim();
        latestSceneSummary = detectedScene;
      }
      if (data.gender === 'female' || data.gender === 'male') {
        detectedGender = data.gender;
      }
      if (data.audience === 'child' || data.audience === 'adult') {
        detectedAudience = data.audience;
      }

      // Background vision NEVER triggers a swap from a noisy single-frame gender guess!
      // Only trigger a swap if child <-> adult flips TWICE consecutively (and visitor is idle).
      if (
        applyToCurrent &&
        currentVisitor &&
        latestFaceLandmarks &&
        !audienceManualOverride &&
        !visitorSwapInFlight &&
        !busy &&
        !speaking &&
        !userSpeaking &&
        !pttHolding &&
        !scribeTranscribing
      ) {
        const audienceFlipped = Boolean(
          currentVisitor.audience && detectedAudience && currentVisitor.audience !== detectedAudience,
        );
        if (audienceFlipped) {
          audienceFlipStreak += 1;
          if (audienceFlipStreak >= 2 && Date.now() - lastSwapTriggerMs > 15000 && Date.now() - lastSpeakEndedMs > 3500) {
            audienceFlipStreak = 0;
            audienceCheckInFlight = false;
            void handleForegroundVisitorSwap(latestFaceLandmarks, {
              preAudience: detectedAudience,
              preGender: detectedGender,
              preScene: detectedScene,
            });
            return { audience: detectedAudience, gender: detectedGender, sceneSummary: detectedScene };
          }
        } else {
          audienceFlipStreak = 0;
        }
      }

      if (applyToCurrent) {
        if (detectedGender && !currentVisitor?.genderManual && !currentVisitor?.gender) {
          visitorGender = detectedGender;
          if (currentVisitor) currentVisitor.gender = detectedGender;
        }
        if (!audienceManualOverride && detectedAudience) {
          const inActiveChildChat =
            !allowChildToAdult && audience === 'child' && Date.now() - lastUserInteractionMs < 20000;
          if (!(inActiveChildChat && detectedAudience === 'adult')) {
            updateAudienceUi(detectedAudience);
            if (currentVisitor) currentVisitor.audience = audience;
          }
        }
      }
    }
  } catch {
    // Keep existing audience on network errors or timeout
  } finally {
    audienceCheckInFlight = false;
  }
  return { audience: detectedAudience, gender: detectedGender, sceneSummary: detectedScene };
}

function clearDepartedVisitorState() {
  if (currentVisitor) {
    currentVisitor.history = history.slice(-16);
    currentVisitor.audience = audience;
    lastDepartedVisitorId = currentVisitor.id;
    lastDepartedAtMs = Date.now();
    saveVisitorProfiles();
  }
  currentVisitor = null;
  visitorGreeted = false;
  awaitingNewVisitorGreet = false;
  awaitingVisitorName = false;
  history = [];
  visitorGender = '';
  latestSceneSummary = '';
  lastAudienceCheckMs = 0;
  audienceManualOverride = false;
  swapMismatchFrames = 0;
  audienceFlipStreak = 0;
  if (quizActive) {
    renderQuizPanel({ active: false });
    pendingQuizReset = true;
  }
  if (quizRankNameInput) quizRankNameInput.value = '';
  if (quizRankMsg) quizRankMsg.classList.add('hidden');
}

async function handleForegroundVisitorSwap(landmarks, { preAudience = '', preGender = '', preScene = '' } = {}) {
  if (visitorSwapInFlight || busy || speaking || userSpeaking || pttHolding || scribeTranscribing) return;
  visitorSwapInFlight = true;
  lastSwapTriggerMs = Date.now();
  swapMismatchFrames = 0;
  audienceFlipStreak = 0;
  const previousId = currentVisitor?.id || lastDepartedVisitorId;
  const prevHistorySnapshot = history.slice(-16);
  const prevVisitorRef = currentVisitor;
  try {
    // Classify incoming foreground person FIRST without immediately destroying state if it turns out to be the same person!
    const liveAppearance = extractFaceAppearance(landmarks);
    const vis =
      preAudience && preGender
        ? { audience: preAudience, gender: preGender, sceneSummary: preScene }
        : await checkAudienceFromVideo(landmarks, {
            force: true,
            allowChildToAdult: true,
            applyToCurrent: false,
            timeoutMs: 2800,
          });

    const detectedAudience = vis.audience || 'adult';
    const detectedGender = vis.gender || '';
    if (vis.sceneSummary) latestSceneSummary = vis.sceneSummary;

    // Abort swap silently if user started speaking or Sibem became busy while vision was checking
    if (busy || speaking || userSpeaking || pttHolding || scribeTranscribing) return;

    const liveDesc = computeFaceDescriptor(landmarks);
    const matched = matchVisitorProfile(visitorProfiles, liveDesc, {
      appearance: liveAppearance,
      gender: detectedGender,
      audience: detectedAudience,
    });

    // If re-check still matches the SAME person, just learn this new head pose and DO NOT interrupt them!
    if (matched && prevVisitorRef && matched.profile.id === prevVisitorRef.id) {
      if (liveAppearance) {
        prevVisitorRef.appearances = addAppearanceTemplate(prevVisitorRef.appearances, liveAppearance, 5);
        prevVisitorRef.appearance = updateRunningAppearance(prevVisitorRef.appearance, liveAppearance, 0.12);
      }
      saveVisitorProfiles();
      return;
    }

    // Confirmed genuine swap to a DIFFERENT person -> archive old visitor cleanly!
    if (prevVisitorRef) {
      prevVisitorRef.history = prevHistorySnapshot;
      prevVisitorRef.audience = audience;
      lastDepartedVisitorId = prevVisitorRef.id;
      lastDepartedAtMs = Date.now();
      saveVisitorProfiles();
    }
    if (quizActive) {
      renderQuizPanel({ active: false });
      pendingQuizReset = true;
    }
    audienceManualOverride = false;
    updateAudienceUi(detectedAudience);

    const { profile, isReturning } = bindCurrentVisitorFromLandmarks(landmarks, {
      appearance: liveAppearance,
      gender: detectedGender,
      audienceHint: detectedAudience,
    });
    if (isReturning && Array.isArray(profile.history)) {
      history = profile.history.slice(-12);
    } else {
      history = [];
    }

    visitorGender = profile.gender || detectedGender || '';
    if (profile.name) {
      awaitingVisitorName = false;
      topicTag.textContent = `Olá novamente, ${profile.name}`;
    } else {
      awaitingVisitorName = true;
      topicTag.textContent = 'Novo visitante • Estande MCTI';
    }
    profile.audience = detectedAudience;
    if (visitorGender && !profile.genderManual) profile.gender = visitorGender;
    saveVisitorProfiles();

    const visitorPrefix = profile.name ? `${profile.name} • ` : '';
    pipLabel.innerHTML = withIcon(audience === 'child' ? 'child' : 'adult', `${visitorPrefix}Presente`, 'sb-icon-sm');

    if (profile.id !== previousId) {
      lastUserInteractionMs = 0;
      pendingQuizReset = true;
    }
    if (
      cameraActive &&
      liveMode &&
      ws?.readyState === WebSocket.OPEN &&
      !quizActive &&
      !simActive &&
      !busy &&
      !speaking &&
      !userSpeaking &&
      !pttHolding &&
      !scribeTranscribing &&
      Date.now() - lastSpeakEndedMs > 3000 &&
      Date.now() - lastAutoGreetMs > 25000
    ) {
      visitorGreeted = true;
      hadPreviousVisitor = true;
      lastAutoGreetMs = Date.now();
      void runTurn({ mode: 'greet' });
    }
  } finally {
    visitorSwapInFlight = false;
  }
}

async function greetNewVisitor(landmarks) {
  if (awaitingNewVisitorGreet || visitorGreeted || busy || speaking || userSpeaking || pttHolding || scribeTranscribing) return;
  awaitingNewVisitorGreet = true;
  try {
    // 1) Classify foreground person FIRST (adult/child + male/female + clothes/scene)
    const liveAppearance = extractFaceAppearance(landmarks);
    const vis = await checkAudienceFromVideo(landmarks, {
      force: true,
      allowChildToAdult: true,
      applyToCurrent: false,
      timeoutMs: 2600,
    });
    const detectedAudience = vis.audience || 'adult';
    const detectedGender = vis.gender || '';
    if (vis.sceneSummary) latestSceneSummary = vis.sceneSummary;
    updateAudienceUi(detectedAudience);

    // 2) Match against saved biometric profiles WITH strict gender + audience + appearance checks
    const { profile, isReturning } = bindCurrentVisitorFromLandmarks(landmarks, {
      appearance: liveAppearance,
      gender: detectedGender,
      audienceHint: detectedAudience,
    });

    const sameAsJustDeparted = Boolean(isReturning && lastDepartedVisitorId && profile.id === lastDepartedVisitorId);
    const awayMs = lastDepartedAtMs ? Date.now() - lastDepartedAtMs : Number.POSITIVE_INFINITY;

    if (isReturning && Array.isArray(profile.history)) {
      history = profile.history.slice(-12);
    } else {
      history = [];
    }

    visitorGender = profile.gender || detectedGender || '';
    profile.audience = detectedAudience;
    if (visitorGender && !profile.genderManual) profile.gender = visitorGender;
    saveVisitorProfiles();

    if (profile.name) {
      awaitingVisitorName = false;
      topicTag.textContent = `Olá novamente, ${profile.name}`;
    } else {
      awaitingVisitorName = true;
      topicTag.textContent = 'Boas-vindas • Estande MCTI';
    }

    if (
      !cameraActive ||
      !liveMode ||
      ws?.readyState !== WebSocket.OPEN ||
      quizActive ||
      simActive ||
      busy ||
      speaking ||
      userSpeaking ||
      pttHolding ||
      scribeTranscribing
    ) {
      return;
    }
    visitorGreeted = true;
    hadPreviousVisitor = true;

    // Never re-greet the exact same person who just glanced away briefly (<20s)!
    if (sameAsJustDeparted && awayMs < 20000) {
      return;
    }
    if (!sameAsJustDeparted) {
      lastUserInteractionMs = 0;
      pendingQuizReset = true;
    }
    lastAutoGreetMs = Date.now();
    void runTurn({ mode: 'greet' });
  } finally {
    awaitingNewVisitorGreet = false;
  }
}

audiencePill.addEventListener('click', () => {
  audienceManualOverride = true;
  updateAudienceUi(audience === 'adult' ? 'child' : 'adult');
});

function setPipLabelCached(iconName, text) {
  const key = `${iconName || ''}|${text}`;
  if (key === lastPipLabelKey) return;
  lastPipLabelKey = key;
  if (iconName) {
    pipLabel.innerHTML = withIcon(iconName, text, 'sb-icon-sm');
  } else {
    pipLabel.textContent = text;
  }
}

async function toggleWebcam() {
  if (cameraToggling) return;
  cameraToggling = true;
  try {
    if (cameraActive) {
      cameraActive = false;
      saveVisitorProfiles();
      currentVisitor = null;
      visitorGreeted = false;
      stableFaceFrames = 0;
      awaitingNewVisitorGreet = false;
      awaitingVisitorName = false;
      candidateExpr = '';
      exprHoldStartMs = 0;
      faceMissingSinceMs = 0;
      latestSceneSummary = '';
      swapMismatchFrames = 0;
      lastPipLabelKey = '';
      cameraBtn.innerHTML = withIcon('cameraOff', 'Câmera: OFF');
      cameraBtn.classList.remove('active');
      cameraPip.classList.add('hidden');
      if (webcamLoopId) clearTimeout(webcamLoopId);
      webcamLoopId = null;
      if (webcamStream) {
        webcamStream.getTracks().forEach((t) => t.stop());
        webcamStream = null;
      }
      webcamVideo.srcObject = null;
      disposeVisionModels();
      sendWsJson({ type: 'reset_gaze' });
      gazePill.classList.add('hidden');
      gesturePill.classList.add('hidden');
      return;
    }

    setBanner(true, 'Ativando câmera...');
    webcamStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 320 }, height: { ideal: 240 }, frameRate: { ideal: 15, max: 20 }, facingMode: 'user' },
      audio: false,
    });
    webcamVideo.srcObject = webcamStream;
    await webcamVideo.play();
    await ensureVisionModels();
    setBanner(false);

    if (mouseGazeActive) {
      mouseGazeActive = false;
      if (mouseBtn) mouseBtn.classList.remove('active');
    }

    cameraActive = true;
    visitorGreeted = false;
    stableFaceFrames = 0;
    awaitingNewVisitorGreet = false;
    faceMissingSinceMs = 0;
    lastPipLabelKey = '';
    cameraBtn.innerHTML = withIcon('camera', 'Câmera: ON');
    cameraBtn.classList.add('active');
    cameraPip.classList.remove('hidden');
    updateAudienceUi(audience);

    if (!liveMode) {
      void startLive({ greet: false });
    }

    let lastVideoTime = -1;
    let lastGestureRunMs = 0;
    let consecutiveCamErrors = 0;
    let visionRecovering = false;
    let runGestureNext = false;

    const scheduleNextDetect = (delayMs) => {
      if (!cameraActive) return;
      webcamLoopId = setTimeout(detectLoop, Math.max(90, Math.min(900, Math.round(delayMs))));
    };

    const detectLoop = () => {
      if (!cameraActive) return;
      let nextDelayMs = speaking || busy || quizActive ? 220 : 135;
      try {
        const tsMs = performance.now();
        if (!visionRecovering && faceLandmarker && webcamVideo.readyState >= 2) {
          const canRunGestures =
            !quizActive &&
            !simActive &&
            !busy &&
            !speaking &&
            !userSpeaking &&
            lastFaceInferMs < 35;

          // Lazy-load GestureRecognizer only when idle & GPU inference is fast (never slows down Quiz or weak CPUs)
          if (canRunGestures && !gestureRecognizer && !gestureLoadingPromise) {
            void ensureGestureRecognizer().catch(() => {});
          }

          if (runGestureNext && canRunGestures && gestureRecognizer && tsMs - lastGestureRunMs >= 320) {
            runGestureNext = false;
            lastGestureRunMs = tsMs;
            const gT0 = performance.now();
            const gRes = gestureRecognizer.recognizeForVideo(webcamVideo, tsMs);
            const gInferMs = performance.now() - gT0;
            nextDelayMs = Math.max(nextDelayMs, gInferMs * 4.5);
            consecutiveCamErrors = 0;
            const topGesture = gRes?.gestures?.[0]?.[0];
            const topRaw = topGesture?.categoryName || '';
            const topScore = Number(topGesture?.score || 0);
            const minScore = topRaw === 'Thumb_Down' ? 0.78 : 0.72;
            const mapped = topScore >= minScore ? mapMediaPipeGesture(topRaw) : '';
            if (mapped && !busy && !speaking && !userSpeaking) {
              if (candidateGesture === mapped) {
                candidateGestureFrames += 1;
                if (candidateGestureFrames >= 3) {
                  candidateGestureFrames = 0;
                  handleConfirmedGesture(mapped);
                }
              } else {
                candidateGesture = mapped;
                candidateGestureFrames = 1;
              }
            } else {
              candidateGesture = '';
              candidateGestureFrames = 0;
            }
          } else if (webcamVideo.currentTime !== lastVideoTime) {
            lastVideoTime = webcamVideo.currentTime;
            runGestureNext = canRunGestures;
            const fT0 = performance.now();
            const faceRes = faceLandmarker.detectForVideo(webcamVideo, tsMs);
            const fInferMs = performance.now() - fT0;
            lastFaceInferMs = lastFaceInferMs * 0.7 + fInferMs * 0.3;
            // Adaptive budget: guarantee camera detection never consumes >20% of the Chrome main thread
            nextDelayMs = Math.max(nextDelayMs, lastFaceInferMs * 4.5);
            consecutiveCamErrors = 0;
            webcamOverlayCtx.clearRect(0, 0, webcamOverlay.width, webcamOverlay.height);

            const allFaces = faceRes?.faceLandmarks || [];
            const landmarks = allFaces[0]?.length ? allFaces[0] : null;
            const lc = landmarks?.[234];
            const rc = landmarks?.[454];
            const faceW = lc && rc ? Math.hypot(rc.x - lc.x, rc.y - lc.y) : landmarks ? 0.14 : 0;
            const blendshapes = landmarks ? faceRes?.faceBlendshapes?.[0]?.categories || [] : [];

            if (landmarks?.length && faceW >= 0.08) {
              latestFaceLandmarks = landmarks;
              const inQuizUi = quizActive || quizViewMode !== 'closed';
              if (!inQuizUi && !simActive && faceMissingSinceMs && Date.now() - faceMissingSinceMs > 8000) {
                clearDepartedVisitorState();
              }
              faceMissingSinceMs = 0;

              if (!visitorGreeted && !awaitingNewVisitorGreet && !inQuizUi && !simActive && !userSpeaking && !pttHolding && !scribeTranscribing) {
                stableFaceFrames += 1;
                if (
                  stableFaceFrames >= 6 &&
                  liveMode &&
                  ws?.readyState === WebSocket.OPEN &&
                  !busy &&
                  !speaking &&
                  !userSpeaking &&
                  !pttHolding &&
                  !scribeTranscribing &&
                  Date.now() - lastAutoGreetMs > 25000
                ) {
                  void greetNewVisitor(landmarks);
                }
              } else if (!inQuizUi && !simActive) {
                // Only check for foreground person-swap while completely idle (never during quiz/simulator/speech!)
                const idleForSwap =
                  !busy &&
                  !speaking &&
                  !userSpeaking &&
                  !pttHolding &&
                  !scribeTranscribing &&
                  Date.now() - lastSpeakEndedMs > 3500;
                if (!idleForSwap) {
                  swapMismatchFrames = 0;
                } else if (currentVisitor && !visitorSwapInFlight && tsMs - lastSwapCheckMs >= 400) {
                  lastSwapCheckMs = tsMs;
                  const liveDesc = computeFaceDescriptor(landmarks);
                  const liveApp = extractFaceAppearance(landmarks);
                  if (liveDesc || liveApp) {
                    const same = isSameForegroundPerson(
                      { descriptor: liveDesc, appearance: liveApp },
                      currentVisitor,
                    );
                    if (!same) {
                      swapMismatchFrames += 1;
                      if (swapMismatchFrames >= 8 && Date.now() - lastSwapTriggerMs > 25000 && Date.now() - lastAutoGreetMs > 25000) {
                        void handleForegroundVisitorSwap(landmarks);
                      }
                    } else {
                      swapMismatchFrames = 0;
                    }
                  }
                }
                void checkAudienceFromVideo(landmarks);
              }

              const leftEye = landmarks[33] || landmarks[168];
              const rightEye = landmarks[263] || landmarks[168];
              const cx = (leftEye.x + rightEye.x) * 0.5;
              const cy = (leftEye.y + rightEye.y) * 0.5;
              const nx = Math.max(-1, Math.min(1, (0.5 - cx) * 2.2));
              const ny = Math.max(-1, Math.min(1, (cy - 0.5) * 2.2));

              const ox = cx * webcamOverlay.width;
              const oy = cy * webcamOverlay.height;
              webcamOverlayCtx.strokeStyle = '#34d399';
              webcamOverlayCtx.lineWidth = 2;
              webcamOverlayCtx.beginPath();
              webcamOverlayCtx.arc(ox, oy, 9, 0, Math.PI * 2);
              webcamOverlayCtx.stroke();

              // Classify facial expressions (alegria/felicidade, sorriso, tristeza, surpresa)
              const { expression, smileAvg } = classifyFaceExpression(blendshapes);
              if (tsMs - lastSmileSentMs > 180) {
                lastSmileSentMs = tsMs;
                sendWsJson({ type: 'smile', level: smileAvg > 0.35 ? Math.min(1, (smileAvg - 0.3) * 1.6) : 0 });
              }

              if (currentVisitor && !quizActive && !simActive && !expression && swapMismatchFrames === 0 && tsMs - lastDescriptorRefreshMs > 3000) {
                const sampleDesc = computeFaceDescriptor(landmarks);
                const sampleApp = extractFaceAppearance(landmarks);
                if ((sampleDesc || sampleApp) && isSameForegroundPerson({ descriptor: sampleDesc, appearance: sampleApp }, currentVisitor)) {
                  if (sampleDesc) {
                    currentVisitor.descriptor = updateRunningDescriptor(currentVisitor.descriptor, sampleDesc, 0.1);
                  }
                  if (sampleApp) {
                    currentVisitor.appearance = updateRunningAppearance(currentVisitor.appearance, sampleApp, 0.1);
                    currentVisitor.appearances = addAppearanceTemplate(currentVisitor.appearances, sampleApp, 5);
                  }
                  lastDescriptorRefreshMs = tsMs;
                }
              }

              candidateExpr = '';
              exprHoldStartMs = 0;

              const exprTag =
                expression === 'joy'
                  ? 'Alegre'
                  : expression === 'sadness'
                    ? 'Triste'
                    : expression === 'surprise'
                      ? 'Surpreso'
                      : expression === 'smile' || smileAvg > 0.55
                        ? 'Sorrindo'
                        : 'Presente';
              const visitorPrefix = currentVisitor?.name ? `${currentVisitor.name} • ` : '';
              setPipLabelCached(audience === 'child' ? 'child' : 'adult', `${visitorPrefix}${exprTag}`);
              sendGaze(nx, ny, true, 'webcam');

              if (!inQuizUi && !simActive) {
                const headGest = detectHeadGestureFromLandmarks(landmarks, tsMs);
                if (headGest) {
                  handleConfirmedGesture(headGest);
                }
              }
            } else {
              latestFaceLandmarks = null;
              headMotionHistory.length = 0;
              stableFaceFrames = 0;
              candidateExpr = '';
              exprHoldStartMs = 0;
              if (!quizActive && quizViewMode === 'closed' && !simActive && !busy && !speaking && !userSpeaking && !pttHolding && !scribeTranscribing) {
                if (!faceMissingSinceMs) faceMissingSinceMs = Date.now();
                else if (Date.now() - faceMissingSinceMs > 8000 && (visitorGreeted || currentVisitor)) {
                  clearDepartedVisitorState();
                }
              }
              setPipLabelCached('', 'Aguardando visitante...');
              sendGaze(0, 0, false, 'webcam');
            }
          }
        }
      } catch (loopErr) {
        consecutiveCamErrors += 1;
        console.warn('[camera detectLoop]', loopErr);
        if (consecutiveCamErrors >= 5 && !visionRecovering) {
          visionRecovering = true;
          consecutiveCamErrors = 0;
          reportClientEvent('camera_loop_error', { message: String(loopErr?.message || loopErr) }, 'warn');
          disposeVisionModels();
          void ensureVisionModels({ forceCpu: true })
            .catch((reErr) => {
              reportClientEvent('camera_recover_failed', { message: String(reErr?.message || reErr) }, 'error');
            })
            .finally(() => {
              visionRecovering = false;
            });
        }
      } finally {
        scheduleNextDetect(nextDelayMs);
      }
    };
    scheduleNextDetect(120);
  } catch (camErr) {
    setBanner(false);
    cameraActive = false;
    cameraBtn.innerHTML = withIcon('cameraOff', 'Câmera: OFF');
    transcriptText.textContent = 'Não foi possível acessar a câmera. Você pode continuar conversando digitando ou usando o microfone!';
    reportClientEvent('camera_error', { message: String(camErr?.message || camErr) }, 'error');
  } finally {
    cameraToggling = false;
  }
}

if (mouseBtn) {
  stageEl.addEventListener('pointermove', (ev) => {
    if (!mouseGazeActive || !liveMode) return;
    const rect = stageEl.getBoundingClientRect();
    const nx = Math.max(-1, Math.min(1, ((ev.clientX - rect.left) / rect.width) * 2 - 1));
    const ny = Math.max(-1, Math.min(1, ((ev.clientY - rect.top) / rect.height) * 2 - 1));
    sendGaze(nx, ny, true, 'mouse');
  });

  stageEl.addEventListener('pointerleave', () => {
    if (mouseGazeActive && liveMode) {
      sendGaze(0, 0, false, 'mouse');
    }
  });

  mouseBtn.addEventListener('click', () => {
    if (cameraActive) void toggleWebcam();
    mouseGazeActive = !mouseGazeActive;
    mouseBtn.classList.toggle('active', mouseGazeActive);
    if (mouseGazeActive && !liveMode) {
      void startLive({ greet: false });
    } else if (!mouseGazeActive) {
      sendWsJson({ type: 'reset_gaze' });
      gazePill.classList.add('hidden');
    }
  });
}

cameraBtn.addEventListener('click', () => void toggleWebcam());

liveBtn.addEventListener('click', () => {
  if (liveMode) stopLive();
  else void startLive({ greet: true });
});

function updateFullscreenBtnUi() {
  const isExpanded = stageEl.classList.contains('expanded');
  fullscreenBtn.innerHTML = isExpanded ? withIcon('close', 'Sair TV 16:9') : withIcon('tv', 'TV 16:9');
  fullscreenBtn.classList.toggle('active', isExpanded);
}

fullscreenBtn.addEventListener('click', () => {
  const nextExpanded = !stageEl.classList.contains('expanded');
  stageEl.classList.toggle('expanded', nextExpanded);
  updateFullscreenBtnUi();
  if (nextExpanded) {
    if (document.fullscreenElement == null && document.documentElement.requestFullscreen) {
      document.documentElement.requestFullscreen().catch(() => {});
    }
  } else if (document.fullscreenElement && document.exitFullscreen) {
    document.exitFullscreen().catch(() => {});
  }
});

document.addEventListener('fullscreenchange', () => {
  if (!document.fullscreenElement && stageEl.classList.contains('expanded')) {
    stageEl.classList.remove('expanded');
    updateFullscreenBtnUi();
  }
});

function updatePttUi() {
  if (pttBtn) {
    pttBtn.classList.toggle('active', pttMode);
    pttBtn.innerHTML = pttMode ? withIcon('mic', 'PTT (Espaço)') : withIcon('waveAudio', 'Contínuo');
  }
  micBtn.title = pttMode
    ? 'Segure este botão (ou a barra de Espaço) para falar'
    : 'Pausar ou retomar microfone contínuo';
  if (!recognitionActive && !pttHolding) {
    if (pttMode) {
      micStateEl.innerHTML = liveMode
        ? withIcon('mic', 'Segure Espaço ou o botão de microfone para falar', 'sb-icon-sm')
        : escapeHtml('Modo feira (Push-to-Talk ativo)');
    } else {
      micStateEl.textContent = liveMode && micPaused ? 'Microfone pausado' : '';
    }
  }
}

if (pttBtn) {
  pttBtn.addEventListener('click', () => {
    pttMode = !pttMode;
    localStorage.setItem('sibem_mic_mode', pttMode ? 'ptt' : 'continuous');
    pttHolding = false;
    micBtn.classList.remove('ptt-hold');
    if (pttMode) {
      stopLiveMic();
    } else {
      micPaused = false;
      if (liveMode && !busy && !speaking) {
        ensureLiveMicRunning();
      }
    }
    updatePttUi();
  });
}

if (portraitInput) {
  portraitInput.addEventListener('change', async (ev) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    const buf = await file.arrayBuffer();
    const bytes = new Uint8Array(buf);
    let bin = '';
    for (let i = 0; i < bytes.length; i += 1) bin += String.fromCharCode(bytes[i]);
    const b64 = btoa(bin);
    setBanner(true, 'Atualizando imagem da Sibem...');
    try {
      const r = await fetch('/api/portrait', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ imageBase64: b64 }),
      });
      if (!r.ok) throw new Error('Não foi possível atualizar a imagem');
      fallbackEl.src = `/api/portrait/current?t=${Date.now()}`;
    } finally {
      setBanner(false);
      portraitInput.value = '';
    }
  });
}

function clearSpeechCommitTimer() {
  if (speechCommitTimer) {
    clearTimeout(speechCommitTimer);
    speechCommitTimer = null;
  }
}

function commitSpokenTurn() {
  clearSpeechCommitTimer();
  const text = speechTurnPendingText.trim();
  speechTurnPendingText = '';
  userSpeaking = false;
  if (!text || busy || speaking) return;
  stopLiveMic();
  promptInput.value = '';
  void runTurn({ userMessage: text, mode: 'chat' });
}

// --- High-accuracy ElevenLabs Scribe v2 STT (MediaRecorder + adaptive VAD) ---
let micAudioStream = null;
let micAudioCtx = null;
let micAnalyser = null;
let micTimeData = null;
let scribeRecorder = null;
let scribeChunks = [];
let scribeRecordStartedMs = 0;
let scribeCancelNext = false;
let scribeTranscribing = false;
let vadLoopId = null;
let vadNoiseFloor = 0.008;
let vadSpeechStartMs = 0;
let vadLastVoiceMs = 0;

function canUseScribeStt() {
  return (
    serverSttAvailable &&
    typeof MediaRecorder !== 'undefined' &&
    Boolean(navigator.mediaDevices?.getUserMedia)
  );
}

function pickRecorderMimeType() {
  const candidates = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg;codecs=opus'];
  for (const m of candidates) {
    if (typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported?.(m)) return m;
  }
  return '';
}

async function ensureScribeMicStream() {
  if (micAudioStream && micAudioStream.active) return micAudioStream;
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
      channelCount: 1,
    },
  });
  micAudioStream = stream;
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (AudioCtx && !micAudioCtx) {
    micAudioCtx = new AudioCtx();
    const src = micAudioCtx.createMediaStreamSource(stream);
    micAnalyser = micAudioCtx.createAnalyser();
    micAnalyser.fftSize = 1024;
    src.connect(micAnalyser);
    micTimeData = new Float32Array(micAnalyser.fftSize);
  }
  return stream;
}

function stopScribeVadLoop() {
  if (vadLoopId) {
    cancelAnimationFrame(vadLoopId);
    vadLoopId = null;
  }
  vadSpeechStartMs = 0;
  vadLastVoiceMs = 0;
}

function abortScribeRecorder() {
  if (scribeRecorder && scribeRecorder.state !== 'inactive') {
    scribeCancelNext = true;
    try {
      scribeRecorder.stop();
    } catch {
      // ignore
    }
  }
  scribeRecorder = null;
  scribeChunks = [];
}

function releaseScribeMic() {
  stopScribeVadLoop();
  abortScribeRecorder();
  if (micAudioCtx) {
    try {
      void micAudioCtx.close();
    } catch {
      // ignore
    }
    micAudioCtx = null;
    micAnalyser = null;
    micTimeData = null;
  }
  if (micAudioStream) {
    for (const track of micAudioStream.getTracks()) track.stop();
    micAudioStream = null;
  }
}

async function blobToBase64(blob) {
  const buf = await blob.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let bin = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

async function transcribeAndSendBlob(blob, durationMs) {
  if (!blob || blob.size < 600 || durationMs < 240) {
    userSpeaking = false;
    updatePttUi();
    return;
  }
  if (scribeTranscribing || busy || speaking) {
    userSpeaking = false;
    return;
  }
  scribeTranscribing = true;
  micStateEl.innerHTML = withIcon('waveAudio', 'Entendendo o que você disse...', 'sb-icon-sm sb-icon-pulse');
  try {
    const audioBase64 = await blobToBase64(blob);
    const res = await fetch('/api/stt', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        audioBase64,
        mimeType: blob.type || 'audio/webm',
        sessionId: clientSessionId,
      }),
    });
    if (!res.ok) throw new Error(`STT HTTP ${res.status}`);
    const data = await res.json();
    const text = String(data?.text || '').trim();
    userSpeaking = false;
    if (text && !busy && !speaking) {
      micStateEl.innerHTML = withIcon('mic', `"${text}"`, 'sb-icon-sm');
      promptInput.value = '';
      void runTurn({ userMessage: text, mode: 'chat' });
    } else {
      updatePttUi();
      if (!pttMode && liveMode && !micPaused && !busy && !speaking) {
        startScribeVadLoop();
      }
    }
  } catch (err) {
    userSpeaking = false;
    console.warn('[scribe stt]', err);
    reportClientEvent('scribe_stt_fallback', { message: String(err?.message || err) }, 'warn');
    serverSttAvailable = false;
    updatePttUi();
    if (!pttMode && liveMode && !micPaused && !busy && !speaking) {
      ensureLiveMicRunning();
    }
  } finally {
    scribeTranscribing = false;
  }
}

async function startScribeRecording({ isPtt = false } = {}) {
  if (scribeRecorder && scribeRecorder.state !== 'inactive') return;
  try {
    const stream = await ensureScribeMicStream();
    if (isPtt && !pttHolding) return;
    if (!liveMode || busy || speaking) return;
    const mimeType = pickRecorderMimeType();
    const rec = mimeType ? new MediaRecorder(stream, { mimeType, audioBitsPerSecond: 32000 }) : new MediaRecorder(stream);
    scribeRecorder = rec;
    scribeChunks = [];
    scribeCancelNext = false;
    scribeRecordStartedMs = Date.now();
    userSpeaking = true;

    rec.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) scribeChunks.push(ev.data);
    };
    rec.onstop = () => {
      const wasCanceled = scribeCancelNext;
      const dur = Date.now() - scribeRecordStartedMs;
      const chunksCopy = scribeChunks.slice();
      scribeChunks = [];
      if (scribeRecorder === rec) scribeRecorder = null;
      micBtn.classList.remove('recording', 'ptt-hold');
      if (wasCanceled || !liveMode) {
        userSpeaking = false;
        updatePttUi();
        return;
      }
      const blob = new Blob(chunksCopy, { type: rec.mimeType || mimeType || 'audio/webm' });
      void transcribeAndSendBlob(blob, dur);
    };

    rec.start(150);
    micBtn.classList.add('recording');
    if (isPtt) {
      micBtn.classList.add('ptt-hold');
      micStateEl.innerHTML = withIcon('micRec', 'Gravando em alta precisão... solte para enviar', 'sb-icon-sm sb-icon-pulse');
    } else {
      micStateEl.innerHTML = withIcon('mic', 'Ouvindo você falar...', 'sb-icon-sm sb-icon-pulse');
    }
  } catch (err) {
    userSpeaking = false;
    pttHolding = false;
    micBtn.classList.remove('recording', 'ptt-hold');
    reportClientEvent('mic_error', { error: String(err?.name || err?.message || err), pttMode, stt: 'scribe' }, 'error');
    if (err?.name === 'NotAllowedError' || err?.name === 'PermissionDeniedError') {
      micPaused = true;
      micStateEl.textContent = 'Microfone sem permissão (use o texto)';
    } else {
      serverSttAvailable = false;
      ensureLiveMicRunning();
    }
  }
}

function finishScribeRecording() {
  if (scribeRecorder && scribeRecorder.state !== 'inactive') {
    scribeCancelNext = false;
    try {
      scribeRecorder.stop();
    } catch {
      // ignore
    }
  }
}

function startScribeVadLoop() {
  if (vadLoopId || !liveMode || pttMode || micPaused || busy || speaking || quizViewMode === 'lobby' || !canUseScribeStt()) return;
  void (async () => {
    try {
      await ensureScribeMicStream();
      if (micAudioCtx && micAudioCtx.state === 'suspended') {
        await micAudioCtx.resume().catch(() => {});
      }
      if (!liveMode || pttMode || micPaused || busy || speaking || quizViewMode === 'lobby' || vadLoopId) return;
      if (!scribeRecorder || scribeRecorder.state !== 'recording') {
        micStateEl.innerHTML = withIcon('mic', 'Pode falar (escuta HD ativa)...', 'sb-icon-sm');
      }
      let lastCheck = 0;
      const tick = (ts) => {
        if (!liveMode || pttMode || micPaused || busy || speaking || quizViewMode === 'lobby' || !micAnalyser) {
          vadLoopId = null;
          return;
        }
        vadLoopId = requestAnimationFrame(tick);
        if (ts - lastCheck < 65) return;
        lastCheck = ts;
        if (scribeTranscribing || Date.now() - lastSpeakEndedMs < 320) return;

        micAnalyser.getFloatTimeDomainData(micTimeData);
        let sumSq = 0;
        for (let i = 0; i < micTimeData.length; i += 1) {
          const v = micTimeData[i];
          sumSq += v * v;
        }
        const rms = Math.sqrt(sumSq / micTimeData.length);
        const now = Date.now();
        const isRecording = Boolean(scribeRecorder && scribeRecorder.state === 'recording');
        const threshold = Math.max(0.028, vadNoiseFloor * 2.8);

        if (!isRecording) {
          // Track ambient noise floor smoothly when silent
          if (rms < threshold) {
            vadNoiseFloor = vadNoiseFloor * 0.94 + rms * 0.06;
            vadSpeechStartMs = 0;
          } else {
            if (!vadSpeechStartMs) vadSpeechStartMs = now;
            else if (now - vadSpeechStartMs >= 110) {
              vadLastVoiceMs = now;
              void startScribeRecording({ isPtt: false });
            }
          }
        } else {
          if (rms >= threshold * 0.72) {
            vadLastVoiceMs = now;
          }
          const silentFor = now - (vadLastVoiceMs || scribeRecordStartedMs);
          const recDuration = now - scribeRecordStartedMs;
          if ((recDuration >= 420 && silentFor >= 680) || recDuration >= 16000) {
            stopScribeVadLoop();
            finishScribeRecording();
          }
        }
      };
      vadLoopId = requestAnimationFrame(tick);
    } catch (err) {
      reportClientEvent('mic_error', { error: String(err?.name || err?.message || err), pttMode: false, stt: 'scribe' }, 'error');
      if (err?.name === 'NotAllowedError') {
        micPaused = true;
        micStateEl.textContent = 'Microfone sem permissão (use o texto)';
      } else {
        serverSttAvailable = false;
        ensureLiveMicRunning();
      }
    }
  })();
}

function stopLiveMic() {
  stopBargeInWatch();
  clearSpeechCommitTimer();
  stopScribeVadLoop();
  abortScribeRecorder();
  if (pttCommitGraceTimer) {
    clearTimeout(pttCommitGraceTimer);
    pttCommitGraceTimer = null;
  }
  speechTurnPendingText = '';
  userSpeaking = false;
  pttHolding = false;
  if (micRestartTimer) {
    clearTimeout(micRestartTimer);
    micRestartTimer = null;
  }
  if (recognition && recognitionActive) {
    try {
      recognition.abort();
    } catch {
      // ignore
    }
  }
  recognitionActive = false;
  micBtn.classList.remove('recording', 'ptt-hold');
  updatePttUi();
}

function ensureLiveMicRunning() {
  if (quizViewMode === 'lobby') return;
  if (canUseScribeStt()) {
    if (!liveMode || micPaused || busy || speaking) return;
    if (pttMode) {
      // Pre-warm mic stream silently on live start so PTT hold starts in 0ms
      void ensureScribeMicStream().catch(() => {});
      if (pttHolding) {
        void startScribeRecording({ isPtt: true });
      } else {
        updatePttUi();
      }
      return;
    }
    startScribeVadLoop();
    return;
  }

  if (!SpeechRecognition) {
    micStateEl.textContent = 'Microfone indisponível neste navegador — digite sua pergunta abaixo';
    return;
  }
  if (pttMode && !pttHolding) {
    updatePttUi();
    return;
  }
  if (!liveMode || micPaused || busy || speaking) return;
  if (recognitionActive) return;

  if (!recognition) {
    recognition = new SpeechRecognition();
    recognition.lang = 'pt-BR';
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;

    recognition.onstart = () => {
      recognitionActive = true;
      micBtn.classList.add('recording');
      if (pttMode) {
        micBtn.classList.add('ptt-hold');
        micStateEl.innerHTML = withIcon('micRec', 'Falando... solte para enviar', 'sb-icon-sm sb-icon-pulse');
      } else {
        micStateEl.innerHTML = withIcon('mic', 'Pode falar, estou ouvindo...', 'sb-icon-sm');
      }
    };

    recognition.onresult = (event) => {
      if (busy || speaking || (!pttMode && Date.now() - lastSpeakEndedMs < 250)) return;

      const finalParts = [];
      const interimParts = [];
      let lastWasFinal = false;
      for (let i = 0; i < event.results.length; i += 1) {
        const res = event.results[i];
        const txt = String(res?.[0]?.transcript || '').trim();
        if (!txt) continue;
        if (res.isFinal) {
          // Deduplicate Android Chrome cumulative repeats ("O O que O que é...")
          const prev = finalParts[finalParts.length - 1] || '';
          if (prev && txt.toLowerCase().startsWith(prev.toLowerCase())) {
            finalParts[finalParts.length - 1] = txt;
          } else if (txt.toLowerCase() !== prev.toLowerCase()) {
            finalParts.push(txt);
          }
          lastWasFinal = true;
        } else {
          interimParts.push(txt);
          lastWasFinal = false;
        }
      }
      const combined = [...finalParts, ...interimParts].join(' ').replace(/\s+/g, ' ').trim();
      if (!combined) return;

      // Mark userSpeaking immediately so gestures/greets don't talk over the user
      userSpeaking = true;
      speechTurnPendingText = combined;
      micStateEl.innerHTML = pttMode
        ? withIcon('micRec', `"${combined}"`, 'sb-icon-sm sb-icon-pulse')
        : withIcon('mic', `Ouvindo: "${combined}"`, 'sb-icon-sm');

      // In PTT mode, commit happens on release; in continuous mode, commit briskly on pause
      clearSpeechCommitTimer();
      if (!pttMode) {
        const delayMs = lastWasFinal ? 420 : 750;
        speechCommitTimer = setTimeout(() => {
          commitSpokenTurn();
        }, delayMs);
      }
    };

    recognition.onerror = (ev) => {
      recognitionActive = false;
      clearSpeechCommitTimer();
      userSpeaking = false;
      speechTurnPendingText = '';
      pttHolding = false;
      micBtn.classList.remove('recording', 'ptt-hold');
      if (ev.error && ev.error !== 'no-speech' && ev.error !== 'aborted') {
        reportClientEvent('mic_error', { error: ev.error, pttMode }, 'error');
      }
      if (ev.error === 'not-allowed' || ev.error === 'service-not-allowed') {
        micPaused = true;
        micStateEl.textContent = 'Microfone sem permissão (use o texto)';
        return;
      }
      if (!pttMode && liveMode && !micPaused && !busy && !speaking) {
        scheduleMicRestart(450);
      } else {
        updatePttUi();
      }
    };

    recognition.onend = () => {
      recognitionActive = false;
      micBtn.classList.remove('recording', 'ptt-hold');
      if (pttCommitGraceTimer) {
        clearTimeout(pttCommitGraceTimer);
        pttCommitGraceTimer = null;
      }
      if (speechTurnPendingText.trim() && !busy && !speaking) {
        commitSpokenTurn();
        return;
      }
      clearSpeechCommitTimer();
      userSpeaking = false;
      if (!pttMode && liveMode && !micPaused && !busy && !speaking) {
        scheduleMicRestart(300);
      } else {
        updatePttUi();
      }
    };
  }

  try {
    recognition.start();
  } catch {
    if (!pttMode) scheduleMicRestart(350);
  }
}

function startPttCapture() {
  if (!pttMode || pttHolding || busy) return;
  if (!liveMode) {
    micStateEl.textContent = 'Clique em Iniciar Conversa para usar o microfone';
    return;
  }
  if (speaking) {
    stopAudioPlayback();
    speaking = false;
    lastSpeakEndedMs = Date.now();
    interruptBtn.classList.add('hidden');
    sendWsJson({ type: 'interrupt' });
  }
  pttHolding = true;
  micPaused = false;
  speechTurnPendingText = '';
  micBtn.classList.add('ptt-hold');
  micStateEl.innerHTML = withIcon('micRec', 'Gravando... solte para enviar', 'sb-icon-sm sb-icon-pulse');
  ensureLiveMicRunning();
}

function endPttCapture() {
  if (!pttHolding) return;
  pttHolding = false;
  micBtn.classList.remove('ptt-hold');
  if (canUseScribeStt()) {
    finishScribeRecording();
    return;
  }
  if (recognition && recognitionActive) {
    try {
      recognition.stop();
    } catch {
      // ignore
    }
    if (pttCommitGraceTimer) clearTimeout(pttCommitGraceTimer);
    pttCommitGraceTimer = setTimeout(() => {
      pttCommitGraceTimer = null;
      if (speechTurnPendingText.trim() && !busy && !speaking) {
        commitSpokenTurn();
      } else {
        updatePttUi();
      }
    }, 220);
  } else if (speechTurnPendingText.trim() && !busy && !speaking) {
    commitSpokenTurn();
  } else {
    updatePttUi();
  }
}

micBtn.addEventListener('pointerdown', (ev) => {
  if (!pttMode) return;
  ev.preventDefault();
  startPttCapture();
});

micBtn.addEventListener('pointerup', () => {
  if (pttMode) endPttCapture();
});

micBtn.addEventListener('pointercancel', () => {
  if (pttMode) endPttCapture();
});

micBtn.addEventListener('pointerleave', () => {
  if (pttMode && pttHolding) endPttCapture();
});

micBtn.addEventListener('click', () => {
  if (pttMode) return;
  micPaused = !micPaused;
  if (micPaused) stopLiveMic();
  else if (liveMode) ensureLiveMicRunning();
});

function isTypingInField(target) {
  const tag = target?.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target?.isContentEditable;
}

window.addEventListener('keydown', (ev) => {
  if (ev.code !== 'Space' || ev.repeat || isTypingInField(ev.target)) return;
  if (pttMode) {
    ev.preventDefault();
    startPttCapture();
  } else if (speaking && liveMode && !busy) {
    ev.preventDefault();
    triggerVoiceBargeIn(0.1);
  }
});

window.addEventListener('keyup', (ev) => {
  if (ev.code !== 'Space' || !pttHolding) return;
  ev.preventDefault();
  endPttCapture();
});

window.addEventListener('blur', () => {
  if (pttHolding) endPttCapture();
});

updatePttUi();

interruptBtn.addEventListener('click', async () => {
  stopAudioPlayback();
  speaking = false;
  lastSpeakEndedMs = Date.now();
  interruptBtn.classList.add('hidden');
  sendWsJson({ type: 'interrupt' });
  await fetch('/api/interrupt', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sessionId: clientSessionId }),
  }).catch(() => {});
  if (liveMode && !busy) {
    setUiState('ready', 'Ao vivo');
    scheduleMicRestart(480);
  }
});

let quizViewMode = 'closed'; // 'closed' | 'lobby' | 'play' | 'ranking'
let quizPrevViewBeforeRank = 'lobby';
let quizRankingOpen = false;
let quizFinishedState = false;
let quizActivePlayerName = '';
let latestQuizStars = 0;
let latestQuizRanking = null;
let quizAccumulatedMs = 0;
let quizQuestionStartedAtMs = 0;
let quizTimerInterval = null;

function formatQuizSeconds(ms) {
  const sec = Math.max(0, Number(ms || 0) / 1000);
  if (sec < 60) return `${sec.toFixed(1)}s`;
  const m = Math.floor(sec / 60);
  const rem = (sec - m * 60).toFixed(1).padStart(4, '0');
  return `${m}m${rem}s`;
}

function stopQuizClock() {
  if (quizTimerInterval) {
    clearInterval(quizTimerInterval);
    quizTimerInterval = null;
  }
  quizQuestionStartedAtMs = 0;
}

function startQuizClock(baseMs = 0) {
  stopQuizClock();
  quizAccumulatedMs = Math.max(0, Number(baseMs || 0));
  quizQuestionStartedAtMs = Date.now();
  const paint = () => {
    if (!quizTimerEl) return;
    const liveMs = quizAccumulatedMs + (quizQuestionStartedAtMs ? Date.now() - quizQuestionStartedAtMs : 0);
    quizTimerEl.textContent = formatQuizSeconds(liveMs);
  };
  paint();
  quizTimerInterval = setInterval(paint, 250);
}

function setQuizPanelMode(mode) {
  if (mode === 'ranking' && quizViewMode !== 'ranking') {
    quizPrevViewBeforeRank = quizViewMode === 'play' ? 'play' : 'lobby';
  }
  quizViewMode = mode;
  quizRankingOpen = mode === 'ranking';

  if (mode === 'closed') {
    if (quizPanel) quizPanel.classList.add('hidden');
    if (quizBtn) quizBtn.classList.remove('active');
    if (liveMode && !busy && !speaking && !micPaused) scheduleMicRestart(300);
    return;
  }

  setSimulatorOpen(false);
  if (attractPill) attractPill.classList.add('hidden');
  if (quizPanel) quizPanel.classList.remove('hidden');
  if (quizBtn) quizBtn.classList.add('active');

  if (quizLobbyView) quizLobbyView.classList.toggle('hidden', mode !== 'lobby');
  if (quizPlayView) quizPlayView.classList.toggle('hidden', mode !== 'play');
  if (quizRankingView) quizRankingView.classList.toggle('hidden', mode !== 'ranking');
  if (quizRankBtn) quizRankBtn.classList.toggle('active', mode === 'ranking');

  const showRunBadges = mode === 'play' || (mode === 'ranking' && quizFinishedState);
  if (quizProgressEl) quizProgressEl.classList.toggle('hidden', !showRunBadges);
  if (quizStarsEl) quizStarsEl.classList.toggle('hidden', !showRunBadges);
  if (quizTimerEl) quizTimerEl.classList.toggle('hidden', !showRunBadges);

  if (quizRankBackBtn) {
    quizRankBackBtn.classList.toggle('hidden', quizFinishedState);
    quizRankBackBtn.textContent = quizPrevViewBeforeRank === 'play' ? 'Voltar ao Quiz' : 'Voltar';
  }
  if (quizNewRunBtn) quizNewRunBtn.classList.toggle('hidden', !quizFinishedState);

  if (mode === 'lobby') {
    stopLiveMic();
    if (quizCatEl) quizCatEl.innerHTML = withIcon('quiz', 'Quiz 23ª SNCT', 'sb-icon-sm');
    if (quizFinalBanner) quizFinalBanner.classList.add('hidden');
    if (quizRankMsg) quizRankMsg.classList.add('hidden');
    void fetchQuizRanking();
    if (quizLobbyNameInput) {
      setTimeout(() => quizLobbyNameInput.focus(), 60);
    }
  } else if (mode === 'ranking') {
    if (quizRankNameInput && !quizRankNameInput.value.trim()) {
      const pre = quizActivePlayerName || currentVisitor?.name || '';
      if (pre) quizRankNameInput.value = pre;
    }
    void fetchQuizRanking();
  }
}

function openQuizLobby({ resetForNewParticipant = false } = {}) {
  if (resetForNewParticipant) {
    stopAudioPlayback();
    sendWsJson({ type: 'interrupt' });
    quizActive = false;
    quizFinishedState = false;
    activeQuizQuestionId = '';
    quizActivePlayerName = '';
    latestQuizStars = 0;
    stopQuizClock();
    clearDepartedVisitorState();
    lastDepartedVisitorId = '';
    lastDepartedAtMs = 0;
    if (quizLobbyNameInput) quizLobbyNameInput.value = '';
    if (quizRankNameInput) quizRankNameInput.value = '';
    if (quizRankMsg) quizRankMsg.classList.add('hidden');
    if (quizFinalBanner) quizFinalBanner.classList.add('hidden');
    void fetch('/api/quiz/reset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sessionId: clientSessionId }),
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d?.ranking) renderQuizRanking(d.ranking);
      })
      .catch(() => {});
  } else if (quizLobbyNameInput && !quizLobbyNameInput.value.trim()) {
    const pre = quizActivePlayerName || currentVisitor?.name || '';
    if (pre) quizLobbyNameInput.value = pre;
  }
  setQuizPanelMode('lobby');
}

function buildRankingRowsHtml(entries, maxQ, myRunId) {
  if (!entries.length) {
    return '<div class="quiz-rank-empty">Ninguém entrou no ranking hoje ainda. Seja o 1º a completar as 15 questões!</div>';
  }
  return entries
    .map((entry, idx) => {
      const pos = idx + 1;
      const posCls = pos <= 3 ? ` rank-${pos}` : '';
      const meCls = myRunId && entry.runId === myRunId ? ' is-me' : '';
      const denom = Number(entry.maxQuestions || maxQ);
      const timeTxt =
        Number.isFinite(entry.totalTimeSec) && entry.totalTimeSec > 0
          ? `<span class="quiz-rank-acc">${entry.totalTimeSec.toFixed(1)}s</span>`
          : Number.isFinite(entry.accuracy)
            ? `<span class="quiz-rank-acc">${entry.accuracy}%</span>`
            : '';
      return `
        <div class="quiz-rank-row${posCls}${meCls}">
          <span class="quiz-rank-pos">${pos}º</span>
          <span class="quiz-rank-name">${escapeHtml(entry.name)}</span>
          <span class="quiz-rank-score">${entry.stars}/${denom}★${timeTxt}</span>
        </div>
      `;
    })
    .join('');
}

function renderQuizRanking(rankingData) {
  if (!rankingData) return;
  latestQuizRanking = rankingData;
  const top = Array.isArray(rankingData.top) ? rankingData.top : [];
  const leader = rankingData.leader || top[0] || null;
  const maxQ = Number(rankingData.maxQuestions || 15);

  const fmtLeaderTime = (entry) =>
    Number.isFinite(entry?.totalTimeSec) && entry.totalTimeSec > 0 ? ` · ${entry.totalTimeSec.toFixed(1)}s` : '';

  if (quizRankBtn) {
    const label = rankingData.myRank
      ? `#${rankingData.myRank} Hoje`
      : leader
        ? `Top ${leader.stars}/${maxQ}`
        : 'Ranking';
    quizRankBtn.innerHTML = withIcon('trophy', label, 'sb-icon-sm');
  }

  if (quizRecordBar) {
    if (rankingData.isNewRecord && latestQuizStars >= 1) {
      quizRecordBar.classList.remove('hidden');
      quizRecordBar.classList.add('new-record');
      quizRecordBar.innerHTML = `${withIcon('trophy', `Novo recorde: ${latestQuizStars}/${maxQ}★!`, 'sb-icon-sm')}`;
    } else if (leader) {
      quizRecordBar.classList.remove('hidden', 'new-record');
      quizRecordBar.innerHTML = `${withIcon('trophy', `Líder: ${leader.name} (${leader.stars}/${maxQ}${fmtLeaderTime(leader)})`, 'sb-icon-sm')}`;
    } else {
      quizRecordBar.classList.add('hidden');
    }
  }

  if (quizRankMeta) {
    const total = Number(rankingData.totalPlayers || top.length || 0);
    quizRankMeta.textContent = total === 1 ? '1 participante hoje' : `${total} participantes hoje`;
  }

  if (quizRankList) {
    quizRankList.innerHTML = buildRankingRowsHtml(top, maxQ, rankingData.myRunId);
  }
  if (quizLobbyPodium) {
    quizLobbyPodium.innerHTML = buildRankingRowsHtml(top.slice(0, 3), maxQ, rankingData.myRunId);
  }
}

async function fetchQuizRanking() {
  try {
    const r = await fetch(`/api/quiz/ranking?sessionId=${encodeURIComponent(clientSessionId)}`, { cache: 'no-store' });
    if (!r.ok) return;
    const data = await r.json();
    if (data?.ok) renderQuizRanking(data);
  } catch {
    // Ignore transient network errors
  }
}

function setQuizOptionsDisabled(disabled) {
  if (!quizOptionsEl) return;
  for (const b of quizOptionsEl.querySelectorAll('button')) {
    b.disabled = Boolean(disabled);
  }
}

function renderQuizPanel(payload) {
  if (!quizPanel) return;
  if (payload?.ranking) {
    renderQuizRanking(payload.ranking);
  }
  if (!payload || !payload.active) {
    quizActive = false;
    quizFinishedState = false;
    activeQuizQuestionId = '';
    stopQuizClock();
    if (quizFinalBanner) quizFinalBanner.classList.add('hidden');
    setQuizPanelMode('closed');
    return;
  }

  const maxQ = Number(payload.maxQuestions || 15);
  const answered = Number(payload.answered || 0);
  const stars = Number(payload.stars || 0);
  latestQuizStars = stars;
  if (payload.playerName) {
    quizActivePlayerName = String(payload.playerName).trim();
  }
  const displayPlayer = quizActivePlayerName || currentVisitor?.name || 'Visitante';

  if (quizStarsEl) {
    quizStarsEl.innerHTML = withIcon('star', `${stars}/${maxQ}`, 'sb-icon-sm');
  }
  if (quizPlayerChip) {
    quizPlayerChip.innerHTML = withIcon('adult', displayPlayer, 'sb-icon-sm');
  }

  // Completed all 15 questions -> open Final Result + Ranking view automatically!
  if (payload.finished) {
    quizActive = false;
    quizFinishedState = true;
    activeQuizQuestionId = '';
    stopQuizClock();
    if (quizProgressEl) quizProgressEl.textContent = `${maxQ}/${maxQ}`;
    const finalMs = payload.totalResponseMs || (payload.totalTimeSec || 0) * 1000;
    if (quizTimerEl) quizTimerEl.textContent = formatQuizSeconds(finalMs);
    if (quizFinalBanner) {
      const totalSec = Number(payload.totalTimeSec || 0).toFixed(1);
      const posStr = payload.ranking?.myRank ? `#${payload.ranking.myRank} Hoje` : 'Salve seu nome';
      const titleLine = payload.ranking?.isNewRecord
        ? `🏆 NOVO RECORDE DO DIA! (${escapeHtml(displayPlayer)})`
        : `Desafio concluído, ${escapeHtml(displayPlayer)}!`;
      quizFinalBanner.innerHTML = `
        <strong>${titleLine}</strong>
        <div class="quiz-final-metrics">
          <div class="quiz-final-metric"><strong>${stars}/${maxQ}</strong><span>Acertos</span></div>
          <div class="quiz-final-metric"><strong>${totalSec}s</strong><span>Tempo</span></div>
          <div class="quiz-final-metric"><strong>${escapeHtml(posStr)}</strong><span>Ranking</span></div>
        </div>
      `;
      quizFinalBanner.classList.remove('hidden');
    }
    if (quizRankNameInput && !quizRankNameInput.value.trim()) {
      const prefill = quizActivePlayerName || currentVisitor?.name || '';
      if (prefill) quizRankNameInput.value = prefill;
    }
    setQuizPanelMode('ranking');
    if (quizRankNameInput && !quizRankNameInput.value.trim()) {
      setTimeout(() => quizRankNameInput.focus(), 120);
    }
    if (payload.ranking) renderQuizRanking(payload.ranking);
    return;
  }

  const wasActive = quizActive;
  quizActive = true;
  quizFinishedState = false;
  activeQuizQuestionId = String(payload.questionId || '');
  if (quizFinalBanner) quizFinalBanner.classList.add('hidden');
  const curNum = Math.min(maxQ, answered + 1);
  if (quizProgressEl) quizProgressEl.textContent = `${curNum}/${maxQ}`;
  if (quizProgressFill) quizProgressFill.style.width = `${Math.max(6, Math.round((curNum / maxQ) * 100))}%`;
  startQuizClock(payload.totalResponseMs || 0);
  setQuizPanelMode('play');
  if (!wasActive && !payload.ranking) {
    void fetchQuizRanking();
  }
  if (quizRankNameInput && !quizRankNameInput.value.trim()) {
    const prefill = quizActivePlayerName || currentVisitor?.name || '';
    if (prefill) quizRankNameInput.value = prefill;
  }
  if (payload.ranking) {
    renderQuizRanking(payload.ranking);
  }
  if (quizCatEl) quizCatEl.innerHTML = withIcon('quiz', payload.category || 'Quiz 23ª SNCT', 'sb-icon-sm');
  if (quizFeedbackEl) {
    if (payload.lastResult) {
      quizFeedbackEl.classList.remove('hidden', 'correct', 'wrong');
      if (payload.lastResult.wasCorrect) {
        quizFeedbackEl.classList.add('correct');
        quizFeedbackEl.innerHTML = withIcon('check', `Acertou! ${payload.lastResult.funFact || ''}`, 'sb-icon-sm');
      } else {
        quizFeedbackEl.classList.add('wrong');
        quizFeedbackEl.innerHTML = withIcon(
          'bulb',
          `Era ${payload.lastResult.correctLabel}. ${payload.lastResult.funFact || ''}`,
          'sb-icon-sm',
        );
      }
    } else {
      quizFeedbackEl.classList.add('hidden');
    }
  }
  if (quizQuestionEl) {
    quizQuestionEl.textContent = payload.question || '';
  }
  if (quizOptionsEl) {
    quizOptionsEl.innerHTML = '';
    for (const opt of payload.options || []) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'quiz-opt-btn';
      btn.innerHTML = `<span class="quiz-opt-key">${opt.key}</span><span>${opt.label}</span>`;
      btn.addEventListener('click', () => {
        if (busy) return;
        setQuizOptionsDisabled(true);
        const spokenAnswer = opt.key === 'V' || opt.key === 'F' ? opt.label : `Opção ${opt.key}: ${opt.label}`;
        void runTurn({
          userMessage: spokenAnswer,
          mode: 'chat',
          quizAction: 'answer',
          quizAnswerKey: opt.key,
          quizQuestionId: activeQuizQuestionId,
        });
      });
      quizOptionsEl.appendChild(btn);
    }
  }
}

if (quizBtn) {
  quizBtn.addEventListener('click', () => {
    if (busy) return;
    if (quizViewMode !== 'closed') {
      const wasRunning = quizActive;
      renderQuizPanel({ active: false });
      if (wasRunning && liveMode) {
        void runTurn({ userMessage: 'Sair do quiz', mode: 'chat', quizAction: 'exit' });
      }
    } else {
      openQuizLobby({ resetForNewParticipant: false });
    }
  });
}

if (quizLobbyForm) {
  quizLobbyForm.addEventListener('submit', (ev) => {
    ev.preventDefault();
    if (busy) return;
    const typedName = String(quizLobbyNameInput?.value || '').trim().slice(0, 28);
    quizActivePlayerName = typedName;
    if (typedName.length >= 2) {
      rememberVisitorName(typedName);
      if (quizRankNameInput) quizRankNameInput.value = typedName;
    }
    const startMsg = typedName
      ? `Meu nome é ${typedName}, vamos começar o desafio de 15 questões da 23ª SNCT!`
      : 'Vamos começar o desafio de 15 questões da 23ª SNCT!';
    void runTurn({
      userMessage: startMsg,
      mode: 'chat',
      quizAction: 'start',
      quizPlayerName: typedName,
    });
  });
}

if (quizLobbyRankLink) {
  quizLobbyRankLink.addEventListener('click', () => {
    setQuizPanelMode('ranking');
  });
}

if (quizCloseBtn) {
  quizCloseBtn.addEventListener('click', () => {
    const wasRunning = quizActive;
    renderQuizPanel({ active: false });
    if (wasRunning && !busy && liveMode) {
      void runTurn({ userMessage: 'Sair do quiz', mode: 'chat', quizAction: 'exit' });
    }
  });
}

if (quizSkipBtn) {
  quizSkipBtn.addEventListener('click', () => {
    if (busy) return;
    void runTurn({ userMessage: 'Pular essa pergunta e mandar outra', mode: 'chat', quizAction: 'skip' });
  });
}

if (quizRestartBtn) {
  quizRestartBtn.addEventListener('click', () => {
    if (busy) return;
    quizFinishedState = false;
    const pName = quizActivePlayerName || currentVisitor?.name || '';
    void runTurn({
      userMessage: 'Reiniciar o desafio de 15 questões do começo!',
      mode: 'chat',
      quizAction: 'restart',
      quizPlayerName: pName,
    });
  });
}

if (quizNewPlayerBtn) {
  quizNewPlayerBtn.addEventListener('click', () => {
    if (busy) return;
    openQuizLobby({ resetForNewParticipant: true });
  });
}

if (quizNextPlayerBtn) {
  quizNextPlayerBtn.addEventListener('click', () => {
    if (busy) return;
    openQuizLobby({ resetForNewParticipant: true });
  });
}

if (quizRankBtn) {
  quizRankBtn.addEventListener('click', () => {
    if (quizViewMode === 'ranking') {
      setQuizPanelMode(quizFinishedState ? 'lobby' : quizPrevViewBeforeRank);
    } else {
      setQuizPanelMode('ranking');
    }
  });
}

if (quizRecordBar) {
  quizRecordBar.addEventListener('click', () => {
    setQuizPanelMode('ranking');
    if (quizRankNameInput && !quizRankNameInput.value.trim()) {
      quizRankNameInput.focus();
    }
  });
}

if (quizRankBackBtn) {
  quizRankBackBtn.addEventListener('click', () => {
    setQuizPanelMode(quizPrevViewBeforeRank);
  });
}

if (quizNewRunBtn) {
  quizNewRunBtn.addEventListener('click', () => {
    if (busy) return;
    quizFinishedState = false;
    if (quizRankMsg) quizRankMsg.classList.add('hidden');
    if (quizFinalBanner) quizFinalBanner.classList.add('hidden');
    const pName = quizActivePlayerName || String(quizRankNameInput?.value || '').trim() || currentVisitor?.name || '';
    quizActivePlayerName = pName;
    void runTurn({
      userMessage: 'Vamos começar um novo desafio de 15 questões!',
      mode: 'chat',
      quizAction: 'restart',
      quizPlayerName: pName,
    });
  });
}

if (quizRankForm) {
  quizRankForm.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const name = String(quizRankNameInput?.value || '').trim();
    if (!quizRankMsg) return;
    if (name.length < 2) {
      quizRankMsg.classList.remove('hidden');
      quizRankMsg.classList.add('error');
      quizRankMsg.textContent = 'Digite um nome ou apelido (mínimo 2 letras).';
      return;
    }
    if (quizRankSaveBtn) quizRankSaveBtn.disabled = true;
    quizRankMsg.classList.add('hidden');
    quizRankMsg.classList.remove('error');
    try {
      const r = await fetch('/api/quiz/ranking', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sessionId: clientSessionId, playerName: name }),
      });
      const data = await r.json();
      if (!r.ok || !data?.ok) {
        quizRankMsg.classList.remove('hidden');
        quizRankMsg.classList.add('error');
        quizRankMsg.textContent = data?.error || 'Não foi possível salvar no ranking agora.';
        return;
      }
      quizActivePlayerName = name;
      if (quizPlayerChip) quizPlayerChip.innerHTML = withIcon('adult', name, 'sb-icon-sm');
      rememberVisitorName(name);
      if (data.ranking) renderQuizRanking(data.ranking);
      quizRankMsg.classList.remove('hidden', 'error');
      const posTxt = data.ranking?.myRank ? ` (#${data.ranking.myRank} hoje!)` : '!';
      quizRankMsg.textContent = data.isNewRecord
        ? `Novo recorde do dia salvo para ${name}${posTxt}`
        : `Pontuação salva no Ranking de Hoje para ${name}${posTxt}`;
      if (data.isNewRecord) {
        sendWsJson({ type: 'reaction', kind: 'thumbs_up', strength: 1.0, duration: 2.3 });
      }
    } catch {
      quizRankMsg.classList.remove('hidden');
      quizRankMsg.classList.add('error');
      quizRankMsg.textContent = 'Falha de rede ao salvar no ranking. Tente novamente.';
    } finally {
      if (quizRankSaveBtn) quizRankSaveBtn.disabled = false;
    }
  });
}

// --- Lei do Bem Interactive Educational Simulator ---
function formatBrl(val) {
  return new Intl.NumberFormat('pt-BR', {
    style: 'currency',
    currency: 'BRL',
    maximumFractionDigits: 0,
  }).format(Math.max(0, Number(val) || 0));
}

function updateSimulatorUi() {
  if (!simPanel) return;
  const s1 = Boolean(simStep1?.checked);
  const s2 = Boolean(simStep2?.checked);
  const s3 = Boolean(simStep3?.checked);
  const count = (s1 ? 1 : 0) + (s2 ? 1 : 0) + (s3 ? 1 : 0);
  if (simStatusBadge) {
    simStatusBadge.innerHTML =
      count === 3
        ? withIcon('check', '3/3 elegível', 'sb-icon-sm')
        : withIcon('alert', `${count}/3 passos`, 'sb-icon-sm');
  }
  const invest = Math.max(0, Number(simInvestInput?.value || 0));
  if (simEco60) simEco60.textContent = formatBrl(invest * 0.204);
  if (simEco80) simEco80.textContent = formatBrl(invest * 0.272);
}

function setSimulatorOpen(open) {
  if (!simPanel) return;
  simActive = Boolean(open);
  simPanel.classList.toggle('hidden', !simActive);
  if (simBtn) simBtn.classList.toggle('active', simActive);
  if (simActive) {
    renderQuizPanel({ active: false });
    if (attractPill) attractPill.classList.add('hidden');
    updateSimulatorUi();
  }
}

if (simBtn) {
  simBtn.addEventListener('click', () => {
    setSimulatorOpen(!simActive);
  });
}

if (simCloseBtn) {
  simCloseBtn.addEventListener('click', () => setSimulatorOpen(false));
}

for (const el of [simStep1, simStep2, simStep3, simInvestInput]) {
  el?.addEventListener('input', updateSimulatorUi);
  el?.addEventListener('change', updateSimulatorUi);
}

if (simPanel) {
  for (const presetBtn of simPanel.querySelectorAll('.sim-preset')) {
    presetBtn.addEventListener('click', () => {
      const val = presetBtn.getAttribute('data-val') || '500000';
      if (simInvestInput) simInvestInput.value = val;
      for (const b of simPanel.querySelectorAll('.sim-preset')) b.classList.remove('active');
      presetBtn.classList.add('active');
      updateSimulatorUi();
    });
  }
}

if (simAskBtn) {
  simAskBtn.addEventListener('click', () => {
    if (busy) return;
    const invest = formatBrl(simInvestInput?.value || 500000);
    const missing = [];
    if (!simStep1?.checked) missing.push('Lucro Real e CND em dia');
    if (!simStep2?.checked) missing.push('incerteza tecnológica');
    if (!simStep3?.checked) missing.push('controle contábil de PD&I no Brasil');
    const summary =
      missing.length === 0
        ? `Fiz a simulação aqui com investimento anual de ${invest} em PD&I e cumpri os 3 passos. Explica de forma objetiva qual seria a economia estimada na Lei do Bem e os cuidados no FORMP&D.`
        : `Fiz a simulação aqui com investimento de ${invest} em PD&I, mas ainda falta atender: ${missing.join(', ')}. O que a empresa precisa ajustar para aproveitar a Lei do Bem?`;
    void runTurn({ userMessage: summary, mode: 'chat' });
  });
}

updateSimulatorUi();

// --- Booth Idle Attract Mode + 8h+ Kiosk Self-Healing (proactive WS recycle & idle auto-reload) ---
let kioskReloadScheduled = false;
setInterval(() => {
  if (!liveMode || !ws || ws.readyState !== WebSocket.OPEN) {
    if (attractPill) attractPill.classList.add('hidden');
    return;
  }
  const now = Date.now();
  const lastActivity = Math.max(liveStartedAtMs, lastUserInteractionMs, lastSpeakEndedMs);
  const idleMs = now - lastActivity;
  const completelyIdle =
    !busy && !speaking && !userSpeaking && !pttHolding && !scribeTranscribing && !quizActive && !simActive;
  const shouldAttract = idleMs >= 90000 && completelyIdle;
  if (attractPill) {
    attractPill.classList.toggle('hidden', !shouldAttract);
  }
  if (shouldAttract && now - lastAttractWaveMs >= 75000) {
    lastAttractWaveMs = now;
    sendWsJson({ type: 'reaction', kind: 'wave', strength: 1.0, duration: 2.6 });
  }

  // Keep continuous mic AudioContext awake across multi-hour runs
  if (!pttMode && !micPaused && completelyIdle && micAudioCtx?.state === 'suspended') {
    void micAudioCtx.resume().catch(() => {});
  }

  // Proactive silent WS recycle before Modal's ~9 min proxy cutoff (only when completely idle)
  if (wsConnectedAtMs > 0 && now - wsConnectedAtMs >= 7 * 60_000 && completelyIdle && idleMs >= 15_000) {
    try {
      ws.close(4000, 'proactive_recycle');
    } catch {
      // ignore
    }
    return;
  }

  // Silent self-healing reload during idle gaps to keep Chrome heap/WebGL/WASM fresh across 8+ hour shifts
  const uptimeMs = now - PAGE_BOOT_MS;
  const heapBytes = performance?.memory?.usedJSHeapSize || 0;
  const needsMaintenanceReload = uptimeMs >= 50 * 60_000 || heapBytes > 350 * 1024 * 1024;
  if (!kioskReloadScheduled && completelyIdle && idleMs >= 120_000 && needsMaintenanceReload) {
    kioskReloadScheduled = true;
    try {
      const url = new URL(window.location.href);
      if (stageEl.classList.contains('expanded') || url.searchParams.get('kiosk') === '1') {
        url.searchParams.set('kiosk', '1');
      }
      if (cameraActive) {
        url.searchParams.set('camera', '1');
      }
      url.searchParams.set('mic', pttMode ? 'ptt' : 'continuous');
      window.history.replaceState(null, '', url.toString());
    } catch {
      // ignore URL update issues
    }
    reportClientEvent(
      'auto_kiosk_reload',
      { uptimeMin: Math.round(uptimeMs / 60_000), heapMb: Math.round(heapBytes / (1024 * 1024)) },
      'info',
    );
    setTimeout(() => {
      window.location.reload();
    }, 350);
  }
}, 5000);

async function runTurn({
  userMessage = '',
  mode = 'chat',
  gesture = '',
  quizAction = '',
  quizAnswerKey = '',
  quizQuestionId = '',
  quizPlayerName = '',
} = {}) {
  if (busy) return;
  busy = true;
  sendBtn.disabled = true;
  const quizQidAtStart = activeQuizQuestionId;
  if (!liveMode || liveConnectPromise) {
    try {
      await startLive({ greet: false });
    } catch {
      busy = false;
      sendBtn.disabled = false;
      if (quizActive && activeQuizQuestionId === quizQidAtStart) setQuizOptionsDisabled(false);
      return;
    }
  }
  if (attractPill) attractPill.classList.add('hidden');
  stopAudioPlayback();
  sendWsJson({ type: 'interrupt' });
  stopLiveMic();

  if (mode === 'chat' && userMessage) {
    lastUserInteractionMs = Date.now();
    // If visitor says they are NOT the previous person (e.g. "não sou o Marcos", "não sou a Pedra de Lua mais"),
    // detach from the previous person's profile so we never overwrite their saved face descriptor!
    const negatedOldPerson =
      /\b(?:(?:eu\s+)?n[aã]o\s+sou\s+(?:a|o)\s+[\wÀ-ÿ]+|n[aã]o\s+[eé]\s+(?:mais\s+)?(?:a|o)\s+[\wÀ-ÿ]+|trocou\s+de\s+pessoa|sou\s+outra\s+pessoa|saiu\s+da\s+frente)\b/i.test(
        userMessage,
      );
    const inQuizTurn = quizActive || Boolean(quizAction);
    const detectedName = inQuizTurn ? '' : extractVisitorName(userMessage, awaitingVisitorName);
    if (negatedOldPerson) {
      saveVisitorProfiles();
      const freshDesc = latestFaceLandmarks ? computeFaceDescriptor(latestFaceLandmarks) : null;
      const freshApp = latestFaceLandmarks ? extractFaceAppearance(latestFaceLandmarks) : null;
      const existingByName = detectedName
        ? visitorProfiles.find((p) => p.name && p.name.toLowerCase() === detectedName.toLowerCase())
        : null;
      if (existingByName) {
        currentVisitor = existingByName;
        if (freshDesc) currentVisitor.descriptor = freshDesc;
        if (freshApp) currentVisitor.appearance = freshApp;
        currentVisitor.lastSeenAt = Date.now();
        history = Array.isArray(currentVisitor.history) ? currentVisitor.history.slice(-12) : [];
      } else {
        currentVisitor = {
          id: `v_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
          name: detectedName || '',
          audience,
          descriptor: freshDesc,
          appearance: freshApp,
          history: [],
          lastSeenAt: Date.now(),
        };
        visitorProfiles.push(currentVisitor);
        if (visitorProfiles.length > 30) visitorProfiles = visitorProfiles.slice(-30);
        history = [];
      }
      visitorGender = currentVisitor.gender || '';
      awaitingVisitorName = !currentVisitor.name;
      audienceManualOverride = false;
      if (quizActive) {
        renderQuizPanel({ active: false });
        pendingQuizReset = true;
      }
      saveVisitorProfiles();
      if (cameraActive) {
        void checkAudienceFromVideo(null, { force: true, allowChildToAdult: true, timeoutMs: 2500 });
      }
    } else if (detectedName) {
      rememberVisitorName(detectedName);
    }
    const inferredGender = inferGenderFromTextOrName(userMessage, detectedName || currentVisitor?.name || '');
    if (inferredGender) {
      visitorGender = inferredGender;
      if (currentVisitor) {
        currentVisitor.gender = inferredGender;
        currentVisitor.genderManual = true;
        saveVisitorProfiles();
      }
    }
  }
  const activeVisitorName = currentVisitor?.name || '';
  const activeVisitorGender = currentVisitor?.gender || visitorGender || inferGenderFromTextOrName('', activeVisitorName);

  // Capture a fresh live JPEG frame for native Claude Sonnet 5.5 vision whenever the user asks a visual question
  const asksVisualQuestion =
    mode === 'chat' &&
    /\b(me\s+ver|consegue\s+(?:me\s+)?ver|t[aá]\s+(?:me\s+)?vendo|est[aá]\s+(?:me\s+)?vendo|enxerga|vestindo|roupa|blusa|camisa|camiseta|jaqueta|casaco|cor\s+d|cabelo|[oó]culos|chap[eé]u|bon[eé]|quem\s+(?:est[aá]|t[aá])\s+(?:aqui|na\s+frente|comigo)|quantas?\s+pessoas|quantos\s+anos|minha\s+idade|atr[aá]s\s+de\s+mim|ambiente|pare[cç]o|me\s+descrev|como\s+eu\s+estou|olha\s+pra\s+mim|olhe\s+para\s+mim|segurando|na\s+minha\s+m[aã]o|o\s+que\s+voc[eê]\s+v[eê]|c[aâ]mera)\b/i.test(
      userMessage,
    );
  const liveSnapshotBase64 = cameraActive && asksVisualQuestion ? captureWebcamSnapshotBase64(0.76) : '';
  const shouldResetQuiz = pendingQuizReset;
  pendingQuizReset = false;

  setUiState('thinking', 'Pensando...');
  if (mode === 'chat') {
    sendWsJson({ type: 'reaction', kind: 'thinking', strength: 0.72, duration: 1.8 });
  }
  topicTag.textContent =
    mode === 'gesture'
      ? `${GESTURE_LABELS[gesture] || 'Expressão percebida'}${activeVisitorName ? ` • ${activeVisitorName}` : ''}`
      : mode === 'greet'
        ? activeVisitorName
          ? `Bem-vindo de volta, ${activeVisitorName}`
          : audience === 'child'
            ? 'Espaço Ciência • Modo Infantil'
            : 'Estande MCTI • Boas-vindas'
        : `${activeVisitorName ? `${activeVisitorName} • ` : ''}Buscando resposta...`;
  if (mode === 'chat') {
    transcriptText.textContent = 'Preparando resposta...';
  }

  activeAbort = new AbortController();
  let askTimeoutReason = '';
  let askWatchdog = setTimeout(() => {
    askTimeoutReason = 'timeout_initial';
    activeAbort?.abort();
  }, 25000);
  const bumpAskWatchdog = () => {
    if (askWatchdog) clearTimeout(askWatchdog);
    askWatchdog = setTimeout(() => {
      askTimeoutReason = 'timeout_stream_stall';
      activeAbort?.abort();
    }, 15000);
  };
  try {
    const res = await fetch('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        userMessage,
        history,
        mode,
        avatarId: activeAvatarId,
        audience,
        gesture,
        visitorName: activeVisitorName,
        visitorGender: activeVisitorGender,
        sessionId: clientSessionId,
        directWs: Boolean(ws && ws.readyState === WebSocket.OPEN),
        quizAction,
        quizAnswerKey,
        quizQuestionId,
        quizPlayerName: quizPlayerName || quizActivePlayerName,
        cameraActive,
        sceneSummary: latestSceneSummary,
        cameraSnapshotBase64: liveSnapshotBase64,
        resetQuiz: shouldResetQuiz,
      }),
      signal: activeAbort.signal,
    });
    if (!res.ok || !res.body) throw new Error('Instabilidade na conexão. Tente novamente.');
    bumpAskWatchdog();

    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    let finalReply = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      bumpAskWatchdog();
      buf += dec.decode(value, { stream: true });
      const blocks = buf.split('\n\n');
      buf = blocks.pop() || '';
      for (const block of blocks) {
        const lines = block.split('\n');
        let evName = 'message';
        let dataLine = '';
        for (const ln of lines) {
          if (ln.startsWith('event:')) evName = ln.slice(6).trim();
          else if (ln.startsWith('data:')) dataLine += ln.slice(5).trim();
        }
        if (!dataLine) continue;
        const payload = JSON.parse(dataLine);
        if (evName === 'quiz') {
          renderQuizPanel(payload);
          if (payload?.lastResult?.wasCorrect) {
            sendWsJson({ type: 'reaction', kind: 'thumbs_up', strength: 1.0, duration: 2.3 });
          }
        } else if (evName === 'simulator') {
          if (payload?.active) setSimulatorOpen(true);
        } else if (evName === 'knowledge') {
          if (payload.refs?.length && payload.webResults?.length) {
            topicTag.textContent = `Guia Lei do Bem 2026 (p. ${payload.refs[0].pages}) + Pesquisa`;
          } else if (payload.webResults?.length) {
            topicTag.innerHTML = withIcon('globe', `Pesquisa • ${payload.webResults[0].title.slice(0, 42)}`, 'sb-icon-sm');
          } else if (payload.refs?.length) {
            topicTag.textContent = `Guia MCTI • ${payload.refs[0].title.slice(0, 42)} (p. ${payload.refs[0].pages})`;
          }
        } else if (evName === 'delta') {
          transcriptText.textContent = payload.fullText;
        } else if (evName === 'spoken' || evName === 'spoken_chunk') {
          const wsOpen = Boolean(ws && ws.readyState === WebSocket.OPEN);
          if (payload?.reactKind && wsOpen) {
            sendWsJson({ type: 'reaction', kind: payload.reactKind, strength: 1.0, duration: 2.2 });
          }
          if (payload?.routed === false && payload?.audioBase64) {
            if (wsOpen) {
              sendWsJson({
                type: 'speak',
                audioBase64: payload.audioBase64,
                speechId: payload.speechId,
                emo: payload.emo,
              });
            } else {
              // Never stay silent if GPU WS is still reconnecting/warming up
              playSpeechBase64(payload.audioBase64, 'audio/mpeg');
            }
          }
        } else if (evName === 'reply') {
          finalReply = payload.text;
          transcriptText.textContent = finalReply;
        } else if (evName === 'error') {
          throw new Error(payload.error);
        }
      }
    }

    if (mode === 'chat' && userMessage && finalReply) {
      history.push({ role: 'user', content: userMessage }, { role: 'assistant', content: finalReply });
      if (history.length > 20) history = history.slice(-20);
      if (currentVisitor) {
        currentVisitor.history = history.slice(-16);
        currentVisitor.audience = audience;
        saveVisitorProfiles();
      }
    } else if (mode === 'greet' && finalReply) {
      history.push({ role: 'assistant', content: finalReply });
      if (currentVisitor) {
        currentVisitor.history = history.slice(-12);
        saveVisitorProfiles();
      }
    }
  } catch (err) {
    if (err.name !== 'AbortError' || askTimeoutReason) {
      transcriptText.textContent = 'Desculpe, não consegui responder agora. Tente perguntar novamente.';
      setUiState('error', 'Instabilidade');
      reportClientEvent('ask_error', { mode, message: askTimeoutReason || String(err?.message || err) }, 'error');
    }
  } finally {
    if (askWatchdog) {
      clearTimeout(askWatchdog);
      askWatchdog = null;
    }
    busy = false;
    sendBtn.disabled = false;
    activeAbort = null;
    if (quizActive && activeQuizQuestionId === quizQidAtStart) {
      setQuizOptionsDisabled(false);
    }
    if (liveMode && !speaking && !activeAudio && audioQueue.length === 0) {
      setUiState('ready', 'Ao vivo');
      scheduleMicRestart(480);
    }
  }
}

chatForm.addEventListener('submit', (ev) => {
  ev.preventDefault();
  const q = promptInput.value.trim();
  if (!q) return;
  promptInput.value = '';
  void runTurn({ userMessage: q, mode: 'chat' });
});

chips.addEventListener('click', (ev) => {
  const btn = ev.target.closest('.chip');
  if (!btn) return;
  const q = btn.getAttribute('data-q');
  if (q) void runTurn({ userMessage: q, mode: 'chat' });
});

function renderAvatarDock() {
  if (!avatarDock) return;
  avatarDock.innerHTML = '';
  avatarDock.classList.toggle('hidden', avatarList.length <= 1);
  if (avatarList.length <= 1) return;
  for (const av of avatarList) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `avatar-item${av.id === activeAvatarId ? ' active' : ''}`;
    btn.title = `${av.name} — ${av.role}`;
    btn.innerHTML = `
      <img src="${av.image}" alt="${av.name}" />
      <div class="avatar-item-meta">
        <span class="avatar-item-name">${av.name}</span>
        <span class="avatar-item-role">${av.role}</span>
      </div>
    `;
    btn.addEventListener('click', () => void selectAvatar(av.id));
    avatarDock.appendChild(btn);
  }
}

async function selectAvatar(avatarId) {
  if (!avatarId || avatarId === activeAvatarId) return;
  const target = avatarList.find((a) => a.id === avatarId);
  if (!target) return;
  activeAvatarId = target.id;
  brandTitle.textContent = `${target.name} • UFF / MCTI`;
  brandSub.textContent = target.role;
  fallbackEl.src = target.image;
  renderAvatarDock();
  try {
    const res = await fetch(`/api/avatar/${encodeURIComponent(avatarId)}`, { method: 'POST' });
    if (!res.ok) throw new Error('Não foi possível selecionar a assistente');
  } catch (err) {
    transcriptText.textContent = err.message;
  }
}

async function loadAvatars() {
  try {
    const res = await fetch('/api/avatars');
    if (!res.ok) return;
    const data = await res.json();
    avatarList = data.avatars || [];
    if (data.activeAvatarId) activeAvatarId = data.activeAvatarId;
    const current = avatarList.find((a) => a.id === activeAvatarId);
    if (current) {
      brandTitle.textContent = `${current.name} • UFF / MCTI`;
      brandSub.textContent = current.role;
    }
    renderAvatarDock();
  } catch {
    // Keep default avatar if offline
  }
}

// Operator quick-reset shortcut: press "N" (outside text inputs) for a clean "Novo visitante" booth reset
window.addEventListener('keydown', (ev) => {
  if (ev.repeat || ev.ctrlKey || ev.altKey || ev.metaKey || isTypingInField(ev.target)) return;
  if (ev.key === 'n' || ev.key === 'N') {
    clearDepartedVisitorState();
    lastDepartedVisitorId = '';
    lastDepartedAtMs = 0;
    lastUserInteractionMs = 0;
    setSimulatorOpen(false);
    topicTag.textContent = 'Pronto para novo visitante • Espaço Lei do Bem';
    transcriptText.textContent = 'Sessão limpa para o próximo visitante. Aproxime-se da câmera ou pressione Espaço para falar.';
    showGestureUi('Novo visitante', 'wave');
  }
});

// Kiosk / Booth TV auto-start via URL query params: ?kiosk=1&camera=1&mic=ptt|continuous
function initBoothKioskMode() {
  try {
    const params = new URLSearchParams(window.location.search);
    const micParam = (params.get('mic') || '').toLowerCase();
    if (micParam === 'continuous' || micParam === 'ptt') {
      pttMode = micParam === 'ptt';
      localStorage.setItem('sibem_mic_mode', pttMode ? 'ptt' : 'continuous');
      updatePttUi();
    }
    if (params.get('kiosk') === '1' || params.get('tv') === '1') {
      stageEl.classList.add('expanded');
      updateFullscreenBtnUi();
      const wantCam = params.get('camera') !== '0';
      if (wantCam && !cameraActive) {
        void toggleWebcam();
      } else if (!liveMode) {
        void startLive({ greet: true });
      }
    }
  } catch {
    // Ignore malformed query params
  }
}

void loadAvatars();
initBoothKioskMode();
