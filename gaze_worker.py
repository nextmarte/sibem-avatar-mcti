import os
import gc
import sys
import io
import time
import copy
import math
import uuid
import queue
import base64
import asyncio
import threading
import subprocess
import contextlib
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent
DITTO_DIR = Path(os.environ.get("DITTO_DIR", str(ROOT_DIR.parent / "talking-avatar-ditto")))
_default_engine_dir = (ROOT_DIR / "ditto_engine") if (ROOT_DIR / "ditto_engine").is_dir() else (DITTO_DIR / "ditto_engine")
DITTO_ENGINE_DIR = Path(os.environ.get("DITTO_ENGINE_DIR", str(_default_engine_dir)))
CHECKPOINTS_DIR = Path(os.environ.get("CHECKPOINTS_DIR", str(DITTO_DIR / "checkpoints")))
CFG_PKL = Path(os.environ.get("CFG_PKL", str(CHECKPOINTS_DIR / "ditto_cfg" / "v0.4_hubert_cfg_pytorch.pkl")))
DATA_ROOT = Path(os.environ.get("DATA_ROOT", str(CHECKPOINTS_DIR / "ditto_pytorch")))
DEFAULT_PORTRAIT = Path(os.environ.get("DEFAULT_PORTRAIT", str(ROOT_DIR / "public" / "sibem.jpg")))

if str(DITTO_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(DITTO_ENGINE_DIR))

from stream_pipeline_offline import StreamSDK
from core.atomic_components.avatar_registrar import smooth_x_s_info_lst
from core.atomic_components.motion_stitch import (
    _mix_s_d_info,
    _eye_delta,
    ctrl_motion,
    fade,
    transform_keypoint,
)
from core.utils.get_mask import get_mask

# Ditto trained 8-class emotion indices:
# 0: Angry, 1: Disgust, 2: Fear, 3: Happy, 4: Neutral, 5: Sad, 6: Surprise, 7: Contempt
EMOTION_PRESETS = {
    "warm": [3, 4],
    "happy": 3,
    "joy": 3,
    "child": 3,
    "excited": [3, 6],
    "surprise": 6,
    "curious": 6,
    "neutral": 4,
    "serious": 4,
    "technical": 4,
    "empathetic": [4, 5],
    "sad": 5,
}


def resolve_emotion_spec(emo) -> int | list[int]:
    if emo is None:
        return [3, 4]
    if isinstance(emo, int) and 0 <= emo < 8:
        return emo
    if isinstance(emo, (list, tuple)) and len(emo) > 0 and all(isinstance(x, int) and 0 <= x < 8 for x in emo):
        return list(emo)
    if isinstance(emo, str):
        key = emo.strip().lower()
        if key in EMOTION_PRESETS:
            return EMOTION_PRESETS[key]
        if key.isdigit() and 0 <= int(key) < 8:
            return int(key)
    return [3, 4]


def cv2_to_torch_theta(M_2x3_or_3x3: np.ndarray, src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> np.ndarray:
    """Convert OpenCV affine matrix (src -> dst) into PyTorch affine_grid theta (align_corners=False)."""
    M3 = np.eye(3, dtype=np.float64)
    M3[:2, :] = M_2x3_or_3x3[:2, :]
    M_inv = np.linalg.inv(M3)
    sh, sw = src_hw
    dh, dw = dst_hw
    N_dst = np.array(
        [[dw / 2.0, 0.0, (dw - 1.0) / 2.0], [0.0, dh / 2.0, (dh - 1.0) / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    N_src_inv = np.linalg.inv(
        np.array(
            [[sw / 2.0, 0.0, (sw - 1.0) / 2.0], [0.0, sh / 2.0, (sh - 1.0) / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
    )
    T = N_src_inv @ M_inv @ N_dst
    return T[:2, :].astype(np.float32)


def decode_audio_bytes_to_16k_f32(audio_bytes: bytes) -> np.ndarray:
    """Decode arbitrary MP3/WAV/OGG audio bytes into 16kHz mono float32 waveform via ffmpeg pipe."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"],
        input=audio_bytes,
        capture_output=True,
        check=True,
    )
    wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return wav


class GazeState:
    def __init__(self):
        self.lock = threading.Lock()
        self.target_x = 0.0  # -1 (left on screen) .. +1 (right on screen)
        self.target_y = 0.0  # -1 (top) .. +1 (bottom)
        self.cur_x = 0.0
        self.cur_y = 0.0
        self.detected = False
        self.source = "idle"
        self.last_update = 0.0
        self.last_t = 0.0

    def update(self, x: float, y: float, detected: bool, source: str = "webcam"):
        with self.lock:
            self.target_x = float(np.clip(x, -1.0, 1.0))
            self.target_y = float(np.clip(y, -1.0, 1.0))
            self.detected = bool(detected)
            self.source = source
            self.last_update = time.perf_counter()

    def reset(self):
        with self.lock:
            self.target_x = 0.0
            self.target_y = 0.0
            self.detected = False
            self.source = "reset"
            self.last_update = time.perf_counter()

    def step(self, t_now: float) -> tuple[float, float, bool]:
        with self.lock:
            if self.detected and (t_now - self.last_update) > 2.2:
                self.detected = False
                self.target_x = 0.0
                self.target_y = 0.0
            elif not self.detected:
                self.target_x = 0.0
                self.target_y = 0.0

            # Scale per-frame alpha so physical gaze velocity matches 10 FPS baseline
            dt = max(0.01, min(0.20, t_now - self.last_t)) if self.last_t > 0.0 else 0.05
            self.last_t = t_now
            base_alpha = 0.24 if self.detected else 0.12
            alpha = 1.0 - math.pow(1.0 - base_alpha, dt / 0.10)
            self.cur_x += (self.target_x - self.cur_x) * alpha
            self.cur_y += (self.target_y - self.cur_y) * alpha
            return self.cur_x, self.cur_y, self.detected


def gaze_to_motion_params(nx: float, ny: float, t_sec: float, tracked: bool) -> dict:
    """
    Map normalized viewer coordinates (nx in [-1,1], ny in [-1,1]) to safe Ditto pose & pupil offsets.
    For Sibem portrait:
      - Negative nx (viewer-left) -> positive delta_yaw (up to +11.5 deg), eye_dx > 0
      - Positive nx (viewer-right) -> negative delta_yaw (down to -9.0 deg), eye_dx < 0
      - Negative ny (top) -> negative delta_pitch (chin up -7.5 deg), eye_dy < 0
      - Positive ny (bottom) -> positive delta_pitch (chin down +6.5 deg), eye_dy > 0
    """
    micro_yaw = math.sin(t_sec * 0.75) * (0.25 if tracked else 0.7)
    micro_pitch = math.cos(t_sec * 0.95) * (0.2 if tracked else 0.5)
    micro_roll = math.sin(t_sec * 0.55) * (0.3 if tracked else 0.65)

    yaw_head = (-nx * 11.5 if nx < 0 else -nx * 9.0) + micro_yaw
    pitch_head = (ny * 7.5 if ny < 0 else ny * 6.5) + micro_pitch
    roll_head = (nx * 2.2) + micro_roll

    # Eye pupils lead slightly more strongly than head turn
    eye_dx = -nx * 12.0
    eye_dy = ny * 7.5

    return {
        "delta_yaw": float(np.clip(yaw_head, -9.5, 12.0)),
        "delta_pitch": float(np.clip(pitch_head, -8.0, 7.0)),
        "delta_roll": float(np.clip(roll_head, -3.5, 3.5)),
        "eye_dx": float(eye_dx),
        "eye_dy": float(eye_dy),
    }


class ReactionState:
    def __init__(self):
        self.lock = threading.Lock()
        self.kind = "none"
        self.start_at = 0.0
        self.duration = 0.0
        self.strength = 1.0
        self.smile_level = 0.0
        self.smile_target = 0.0
        self.smile_until = 0.0
        self.last_t = 0.0

    def trigger(self, kind: str, strength: float = 1.0, duration: float = 2.0):
        t_now = time.perf_counter()
        with self.lock:
            self.kind = str(kind or "none")
            self.start_at = t_now
            self.duration = float(duration)
            self.strength = float(np.clip(strength, 0.2, 1.5))
            if self.kind in ("smile", "thumbs_up", "wave", "victory", "head_yes", "nod"):
                self.smile_target = min(1.0, 0.75 * self.strength)
                self.smile_until = t_now + duration
            elif self.kind in ("thinking", "listening"):
                self.smile_target = min(0.42, 0.35 * self.strength)
                self.smile_until = t_now + duration

    def set_mirror_smile(self, level: float):
        t_now = time.perf_counter()
        with self.lock:
            val = float(np.clip(level, 0.0, 1.0))
            if val > 0.05:
                self.smile_target = val
                self.smile_until = t_now + 0.85

    def step(self, t_now: float) -> dict:
        with self.lock:
            dt = max(0.01, min(0.20, t_now - self.last_t)) if self.last_t > 0.0 else 0.05
            self.last_t = t_now
            if t_now > self.smile_until:
                self.smile_target = 0.0
            smile_alpha = 1.0 - math.pow(1.0 - 0.18, dt / 0.10)
            self.smile_level += (self.smile_target - self.smile_level) * smile_alpha

            active_kind = "none"
            nod_pitch = 0.0
            nod_yaw = 0.0
            nod_roll = 0.0
            if self.kind != "none" and self.duration > 0.0:
                u = (t_now - self.start_at) / self.duration
                if 0.0 <= u <= 1.0:
                    active_kind = self.kind
                    env = math.sin(math.pi * u)
                    if self.kind in ("head_yes", "thumbs_up", "nod", "victory"):
                        # Clear vertical affirmative double/triple nod (pitch up & down)
                        amp = 8.5 if self.kind in ("head_yes", "nod") else 5.2
                        nod_pitch = math.sin(u * math.pi * 4.5) * amp * env * self.strength
                        nod_roll = math.sin(u * math.pi * 2.0) * 1.6 * env
                    elif self.kind == "wave":
                        nod_yaw = math.sin(u * math.pi * 3.0) * 4.5 * env
                        nod_pitch = math.sin(u * math.pi * 2.0) * 3.0 * env
                        nod_roll = 3.2 * env
                    elif self.kind in ("head_no", "thumbs_down", "shake"):
                        # Clear horizontal negative head shake (yaw left & right)
                        amp = 11.0 if self.kind in ("head_no", "shake") else 6.5
                        nod_yaw = math.sin(u * math.pi * 5.0) * amp * env * self.strength
                        nod_roll = math.sin(u * math.pi * 2.5) * 2.2 * env
                        nod_pitch = 1.8 * env
                    elif self.kind in ("thinking", "listening"):
                        # Subtle attentive head tilt while processing user speech (eliminates frozen wait feel)
                        nod_roll = 4.2 * env * self.strength
                        nod_pitch = -2.2 * env * self.strength
                        nod_yaw = math.sin(u * math.pi * 1.5) * 2.6 * env * self.strength
                else:
                    self.kind = "none"

            return {
                "kind": active_kind,
                "smile": float(self.smile_level),
                "nod_pitch": float(nod_pitch),
                "nod_yaw": float(nod_yaw),
                "nod_roll": float(nod_roll),
            }


class BlinkState:
    def __init__(self):
        self.started_at = 0.0
        self.next_at = time.perf_counter() + float(np.random.uniform(1.5, 3.0))
        self.double_pending = False

    def trigger(self):
        t_now = time.perf_counter()
        if t_now - self.started_at > 0.55:
            self.started_at = t_now
            self.next_at = t_now + float(np.random.uniform(2.6, 4.4))


REACTION_TO_GESTURE_CLIP = {
    "wave": "wave",
    "thumbs_up": "thumbs_up",
    "victory": "thumbs_up",
    "welcome": "welcome",
    "greet": "wave",
    "explain": "explain",
    "one_hand": "one_hand",
}


class SessionState:
    """Isolated per-visitor avatar state so multiple simultaneous users never cross-talk."""

    def __init__(self):
        self.gaze = GazeState()
        self.reaction = ReactionState()
        self.blink = BlinkState()
        self.speech_queue: queue.Queue = queue.Queue()
        self.active_speech_cancel = threading.Event()
        self.speech_gen = 0
        self.gesture_lock = threading.Lock()
        self.pending_gesture: Optional[str] = None
        self.active_clip: str = "explain"
        self.speak_pool_idx: int = 0
        self.audio_sync_lock = threading.Lock()
        self.audio_sync_speech_id: Optional[str] = None
        self.audio_sync_started: bool = False
        self.audio_sync_ended_id: Optional[str] = None
        self.audio_sync_client_t: float = 0.0
        self.audio_sync_recv_at: float = 0.0
        self.client_acked_frames: int = 0
        self.client_ack_seen: bool = False
        self.last_client_ack_at: float = 0.0

    def cancel_and_rotate_speech(self) -> threading.Event:
        """Invalidate any in-flight speech generation with its own isolated Event so old bg threads die cleanly."""
        self.speech_gen += 1
        self.active_speech_cancel.set()
        self.active_speech_cancel = threading.Event()
        with self.audio_sync_lock:
            self.audio_sync_speech_id = None
            self.audio_sync_started = False
            self.audio_sync_ended_id = None
            self.audio_sync_client_t = 0.0
            self.audio_sync_recv_at = 0.0
        while not self.speech_queue.empty():
            try:
                self.speech_queue.get_nowait()
            except queue.Empty:
                break
        return self.active_speech_cancel

    def queue_gesture(self, kind: str):
        mapped = REACTION_TO_GESTURE_CLIP.get(str(kind or "").strip().lower())
        if mapped:
            with self.gesture_lock:
                self.pending_gesture = mapped

    def pop_pending_gesture(self) -> Optional[str]:
        with self.gesture_lock:
            g = self.pending_gesture
            self.pending_gesture = None
            return g


class SibemGazeEngine:
    def __init__(self):
        self.gpu_lock = threading.Lock()
        self.motion_lock = threading.Lock()
        self.render_lock = threading.Lock()
        self.gaze = GazeState()
        self.reaction = ReactionState()
        self.speech_queue: queue.Queue = queue.Queue()
        self.active_speech_cancel = threading.Event()
        self.ready = False
        self.portrait_path = str(DEFAULT_PORTRAIT)
        self.avatar_id = "sibem"
        self.portrait_cache: dict[str, dict] = {}
        self.width = 768
        self.height = 768
        self.is_video = False
        self.video_fps = 16.0
        self.frames_gpu: list[dict] = []
        self.gesture_clips: dict[str, list[dict]] = {}
        self.gesture_fps: dict[str, float] = {}
        self.fps_target = float(os.environ.get("GAZE_FPS_TARGET", "24.0"))
        self.device_name = "CPU"
        self.render_stream = None
        self._blink_started_at = 0.0
        self._next_blink_at = 0.0
        self._double_blink_pending = False
        self.eye_blink_mask = None
        self.smile_exp_delta = None

    def load(self):
        self.sdk = StreamSDK(str(CFG_PKL), str(DATA_ROOT))
        self.dk = self.sdk.default_kwargs
        self.warp_mod = self.sdk.warp_f3d.warp_net.model.half().eval()
        self.decode_mod = self.sdk.decode_f3d.decoder.model.half().eval()
        self.stitch_net = self.sdk.motion_stitch.stitch_net
        self.delta_eye_arr = self.dk.get("delta_eye_arr")

        # Build explicit eyelid keypoint mask ([11, 13, 15, 16, 18]); dk does not populate fix_exp_a3 on its own.
        eye_mask = np.zeros((21, 3), dtype=np.float32)
        eye_mask[[11, 13, 15, 16, 18]] = 1.0
        self.eye_blink_mask = eye_mask.reshape(1, -1)

        # Gentle closed-mouth warm smile deformation across mouth corners [6, 12] and cheeks [14, 17]
        smile = np.zeros((21, 3), dtype=np.float32)
        smile[6, 0] = 0.0045
        smile[6, 1] = -0.0065
        smile[12, 0] = -0.0045
        smile[12, 1] = -0.0065
        smile[14, 1] = -0.0025
        smile[17, 1] = -0.0025
        self.smile_exp_delta = smile.reshape(1, -1)

        if torch.cuda.is_available():
            torch.set_float32_matmul_precision("high")
            self.device_name = torch.cuda.get_device_name(0)
            self.render_stream = torch.cuda.Stream()

        # Configure Audio2Motion for crisp low-latency diffusion (6 steps balances consonant detail & speed)
        self.sampling_steps = int(os.environ.get("DITTO_SAMPLING_STEPS", "6"))
        self.sdk.audio2motion.lmdm.setup(self.sampling_steps)

        mask_np = get_mask(512, 512, 0.9, 0.9)  # [512, 512, 1] float32
        self.mask_512_half = torch.from_numpy(mask_np).permute(2, 0, 1)[None].cuda().half()

        self._next_blink_at = time.perf_counter() + 1.8
        loop_candidate = ROOT_DIR / "public" / "sibem_loop.mp4"
        initial_source = str(loop_candidate) if loop_candidate.is_file() else str(DEFAULT_PORTRAIT)
        self.set_portrait(initial_source, avatar_id="sibem")
        self._load_gesture_clips()
        if self.render_stream is not None:
            torch.cuda.synchronize()
        # Warmup CUDA graphs/kernels
        self._render_one_frame(copy.deepcopy(self.x_s_info), None, gaze_to_motion_params(0.0, 0.0, 0.0, False), 0.0)
        self.ready = True
        print(
            f"[gaze_worker] Ready on {self.device_name} | Source={Path(self.portrait_path).name} "
            f"({self.width}x{self.height}, frames={len(self.frames_gpu)}, video={self.is_video}) "
            f"| gestures={list(self.gesture_clips.keys())} | steps={self.sampling_steps}"
        )

    def _register_media_to_gpu(self, media_path: str) -> tuple[dict, list[dict], int, int, bool, float]:
        max_video_frames = int(os.environ.get("MAX_VIDEO_LOOP_FRAMES", "120"))
        info = self.sdk.avatar_registrar(
            media_path,
            max_dim=768,
            n_frames=max_video_frames,
            crop_scale=2.3,
            crop_vx_ratio=0,
            crop_vy_ratio=-0.125,
        )
        rgb_lst = info["img_rgb_lst"]
        is_video = (not info.get("is_image_flag", True)) and len(rgb_lst) > 1
        if is_video and len(info["x_s_info_lst"]) > 3:
            info["x_s_info_lst"] = smooth_x_s_info_lst(info["x_s_info_lst"], smo_k=9)

        video_fps = 16.0
        if is_video:
            cap = cv2.VideoCapture(media_path)
            try:
                detected_fps = cap.get(cv2.CAP_PROP_FPS)
                if detected_fps and 6.0 <= detected_fps <= 60.0:
                    video_fps = float(detected_fps)
            finally:
                cap.release()

        h, w = rgb_lst[0].shape[:2]
        frames_gpu: list[dict] = []
        for idx in range(len(rgb_lst)):
            rgb = rgb_lst[idx]
            M = info["M_c2o_lst"][idx]
            theta = cv2_to_torch_theta(M, (512, 512), (h, w))
            theta_t = torch.from_numpy(theta)[None].cuda()
            grid = F.affine_grid(theta_t, size=(1, 3, h, w), align_corners=False)

            bg_half = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None].cuda().half()
            mask_warped = F.grid_sample(
                self.mask_512_half, grid.to(dtype=self.mask_512_half.dtype), mode="bilinear", padding_mode="zeros", align_corners=False
            ).clamp_(0.0, 1.0)
            inv_mask_bg = (1.0 - mask_warped) * bg_half

            x_s_info = info["x_s_info_lst"][idx]
            x_s_kp = transform_keypoint(x_s_info)
            frames_gpu.append(
                {
                    "x_s_info": x_s_info,
                    "x_s_kp": x_s_kp,
                    "x_s_t": torch.from_numpy(x_s_kp).cuda().half(),
                    "f_s_t": torch.from_numpy(info["f_s_lst"][idx]).cuda().half(),
                    "grid_c2o_half": grid.half(),
                    "mask_warped_half": mask_warped,
                    "inv_mask_bg_half": inv_mask_bg,
                }
            )
        return info, frames_gpu, w, h, is_video, video_fps

    def _load_gesture_clips(self):
        if self.is_video and self.frames_gpu:
            self.gesture_clips["explain"] = self.frames_gpu
            self.gesture_fps["explain"] = self.video_fps
        gestures_dir = ROOT_DIR / "public" / "gestures"
        if not gestures_dir.is_dir():
            return
        for mp4 in sorted(gestures_dir.glob("*.mp4")):
            clip_name = mp4.stem.lower()
            try:
                _, frames_gpu, w, h, is_vid, fps = self._register_media_to_gpu(str(mp4))
                if is_vid and len(frames_gpu) > 1:
                    self.gesture_clips[clip_name] = frames_gpu
                    self.gesture_fps[clip_name] = fps
                    print(f"[gaze_worker] Loaded gesture clip '{clip_name}': {len(frames_gpu)} frames ({w}x{h} @ {fps:.1f}fps)")
            except Exception as exc:
                print(f"[gaze_worker] Skipped gesture clip '{mp4.name}': {exc}")

    def _apply_cached_portrait(self, entry: dict):
        self.source_info = entry["source_info"]
        self.frames_gpu = entry["frames_gpu"]
        first = self.frames_gpu[0]
        self.x_s_info = first["x_s_info"]
        self.x_s_kp = first["x_s_kp"]
        self.x_s_t = first["x_s_t"]
        self.f_s_t = first["f_s_t"]
        self.grid_c2o_half = first["grid_c2o_half"]
        self.mask_warped_half = first["mask_warped_half"]
        self.inv_mask_bg_half = first["inv_mask_bg_half"]
        self.width = entry["width"]
        self.height = entry["height"]
        self.is_video = entry["is_video"]
        self.video_fps = entry["video_fps"]
        self.portrait_path = entry["portrait_path"]
        self.avatar_id = entry["avatar_id"]

    def set_portrait(self, image_path: str, avatar_id: Optional[str] = None, use_cache: bool = True):
        cache_key = avatar_id or image_path
        with self.motion_lock, self.render_lock:
            if use_cache and cache_key in self.portrait_cache:
                self._apply_cached_portrait(self.portrait_cache[cache_key])
                return

            info, frames_gpu, w, h, is_video, video_fps = self._register_media_to_gpu(image_path)
            entry = {
                "source_info": info,
                "frames_gpu": frames_gpu,
                "width": w,
                "height": h,
                "is_video": is_video,
                "video_fps": video_fps,
                "portrait_path": image_path,
                "avatar_id": cache_key,
            }
            if use_cache:
                self.portrait_cache[cache_key] = entry
            self._apply_cached_portrait(entry)

    def prepare_speech(
        self,
        audio_bytes: bytes,
        speech_id: Optional[str] = None,
        emo=None,
        cancel_event: Optional[threading.Event] = None,
    ) -> dict:
        wav = decode_audio_bytes_to_16k_f32(audio_bytes)
        n_samples = len(wav)
        n_frames_audio = max(1, int(round(n_samples / 640.0)))
        aud_feat = self.sdk.wav2feat.wav2feat(wav, sr=16000)
        if len(aud_feat) == 0:
            aud_feat = np.zeros((1, self.sdk.wav2feat.feat_dim), dtype=np.float32)

        emo_val = resolve_emotion_spec(emo)

        def _run_first_clip():
            with self.motion_lock:
                self.sdk.condition_handler.setup(self.source_info, emo=emo_val, eye_f0_mode=False)
                self.sdk.audio2motion.setup(
                    self.x_s_info,
                    overlap_v2=10,
                    fix_kp_cond=1,
                    fix_kp_cond_dim=(0, 202),
                    sampling_timesteps=self.sampling_steps,
                    online_mode=False,
                    v_min_max_for_clip=self.dk.get("v_min_max_for_clip"),
                    smo_k_d=3,
                )
                seq_f = self.sdk.audio2motion.seq_frames  # 80
                valid_len = self.sdk.audio2motion.valid_clip_len  # 70
                chunk = aud_feat[0:seq_f]
                real_len = min(valid_len, len(chunk))
                if len(chunk) < seq_f:
                    pad = np.repeat(chunk[-1:], seq_f - len(chunk), axis=0)
                    chunk = np.concatenate([chunk, pad], axis=0)
                aud_cond = self.sdk.condition_handler(chunk, 0)
                res_kp_seq = self.sdk.audio2motion(aud_cond, None)
                valid_seq = res_kp_seq[:, 0:real_len]
                first_frames = self.sdk.audio2motion.cvt_fmt(valid_seq)
                if len(first_frames) > n_frames_audio:
                    first_frames = first_frames[:n_frames_audio]
                d0 = copy.deepcopy(first_frames[0]) if first_frames else copy.deepcopy(self.x_s_info)
                return first_frames, d0, res_kp_seq, real_len, seq_f, valid_len

        first_frames, d0, res_kp_seq, first_len, seq_frames, valid_clip_len = _run_first_clip()
        needs_more = first_len < len(aud_feat) and len(first_frames) < n_frames_audio

        job = {
            "speechId": speech_id or str(uuid.uuid4())[:8],
            "x_d_info_list": first_frames,
            "d0": d0,
            "durationSec": n_samples / 16000.0,
            "audioBase64": base64.b64encode(audio_bytes).decode("ascii"),
            "emo": emo or "warm",
            "done": not needs_more,
            "lock": threading.Lock(),
            "cancel_event": cancel_event,
        }

        if needs_more:
            def _finish_remaining_clips(init_res_kp_seq, start_idx):
                cur_res = init_res_kp_seq
                local_idx = start_idx
                res_start = start_idx
                try:
                    while local_idx < len(aud_feat):
                        if cancel_event is not None and cancel_event.is_set():
                            break
                        with self.motion_lock:
                            chunk = aud_feat[local_idx : local_idx + seq_frames]
                            real_len = min(valid_clip_len, len(chunk))
                            if len(chunk) < seq_frames:
                                pad = np.repeat(chunk[-1:], seq_frames - len(chunk), axis=0)
                                chunk = np.concatenate([chunk, pad], axis=0)
                            aud_cond = self.sdk.condition_handler(chunk, local_idx)
                            cur_res = self.sdk.audio2motion(aud_cond, cur_res)
                            valid_seq = cur_res[:, res_start : res_start + real_len]
                            more_frames = self.sdk.audio2motion.cvt_fmt(valid_seq)
                        with job["lock"]:
                            remaining = n_frames_audio - len(job["x_d_info_list"])
                            if remaining > 0:
                                job["x_d_info_list"].extend(more_frames[:remaining])
                            if len(job["x_d_info_list"]) >= n_frames_audio:
                                break
                        res_start += real_len
                        local_idx += real_len
                except Exception as exc:
                    print(f"[prepare_speech bg clip error] {exc}")
                finally:
                    job["done"] = True

            threading.Thread(
                target=_finish_remaining_clips,
                args=(res_kp_seq, first_len),
                daemon=True,
            ).start()

        return job

    def trigger_blink(self, blink_state: Optional[BlinkState] = None):
        if blink_state is not None:
            blink_state.trigger()
            return
        t_now = time.perf_counter()
        if t_now - self._blink_started_at > 0.55:
            self._blink_started_at = t_now
            self._next_blink_at = t_now + float(np.random.uniform(2.6, 4.4))

    def _blink_delta_exp(self, t_sec: float, blink_state: Optional[BlinkState] = None):
        if self.delta_eye_arr is None or len(self.delta_eye_arr) == 0:
            return None
        if blink_state is not None:
            if t_sec >= blink_state.next_at:
                blink_state.started_at = t_sec
                if blink_state.double_pending:
                    blink_state.double_pending = False
                    blink_state.next_at = t_sec + float(np.random.uniform(2.8, 4.6))
                else:
                    do_double = np.random.random() < 0.22
                    blink_state.double_pending = do_double
                    blink_state.next_at = t_sec + (0.48 if do_double else float(np.random.uniform(2.5, 4.5)))
            blink_dur = 0.36
            elapsed = t_sec - blink_state.started_at
        else:
            if t_sec >= self._next_blink_at:
                self._blink_started_at = t_sec
                if self._double_blink_pending:
                    self._double_blink_pending = False
                    self._next_blink_at = t_sec + float(np.random.uniform(2.8, 4.6))
                else:
                    do_double = np.random.random() < 0.22
                    self._double_blink_pending = do_double
                    self._next_blink_at = t_sec + (0.48 if do_double else float(np.random.uniform(2.5, 4.5)))

            blink_dur = 0.36
            elapsed = t_sec - self._blink_started_at
        if elapsed < 0.0 or elapsed >= blink_dur:
            return None
        # Focus on active blink frames [4..12] (peak eyelid closure at 6..7) with slight boost for crisp visibility
        active_slice = self.delta_eye_arr[4:13]
        idx = min(len(active_slice) - 1, int((elapsed / blink_dur) * len(active_slice)))
        return active_slice[idx][None] * 1.15

    def _render_one_frame(
        self,
        x_d_base: Optional[dict],
        d0: Optional[dict],
        gaze_params: dict,
        t_sec: float,
        fade_alpha: float = 1.0,
        react: Optional[dict] = None,
        blink_state: Optional[BlinkState] = None,
        source_frame_idx: int = 0,
        clip_name: Optional[str] = None,
        jpeg_quality_override: Optional[int] = None,
    ) -> bytes:
        with self.render_lock:
            clip_frames = (
                self.gesture_clips.get(clip_name)
                if (clip_name and clip_name in self.gesture_clips)
                else self.frames_gpu
            )
            n_src = len(clip_frames)
            src = clip_frames[source_frame_idx % n_src] if n_src > 0 else None
            cur_x_s_info = src["x_s_info"] if src is not None else self.x_s_info
            cur_x_s_kp = src["x_s_kp"] if src is not None else self.x_s_kp
            cur_x_s_t = src["x_s_t"] if src is not None else self.x_s_t
            cur_f_s_t = src["f_s_t"] if src is not None else self.f_s_t
            cur_grid = src["grid_c2o_half"] if src is not None else self.grid_c2o_half
            cur_mask = src["mask_warped_half"] if src is not None else self.mask_warped_half
            cur_inv_bg = src["inv_mask_bg_half"] if src is not None else self.inv_mask_bg_half

            if d0 is not None and x_d_base is not None:
                if self.is_video:
                    # Preserve organic body/neck motion from the looping video while driving crisp facial speech
                    use_keys = {"exp": 1.08, "pitch": 0.25, "yaw": 0.16, "roll": 0.22, "t": 0.10}
                else:
                    # Expressive talking-head dynamics for static portrait mode
                    use_keys = {"exp": 1.06, "pitch": 0.65, "yaw": 0.38, "roll": 0.55, "t": 0.45}
                x_d = _mix_s_d_info(
                    cur_x_s_info,
                    x_d_base,
                    use_keys,
                    d0,
                )
            else:
                x_d = copy.deepcopy(cur_x_s_info if x_d_base is None else x_d_base)

            if fade_alpha < 1.0:
                x_d = fade(x_d, cur_x_s_info, fade_alpha, keys=("exp", "pitch", "yaw", "roll", "t"))

            # Natural blinking on eye keypoints [11, 13, 15, 16, 18]
            delta_eye = self._blink_delta_exp(t_sec, blink_state=blink_state)
            if delta_eye is not None and self.eye_blink_mask is not None:
                x_d["exp"] = x_d["exp"] + delta_eye * self.eye_blink_mask

            if react and react.get("smile", 0.0) > 0.02 and self.smile_exp_delta is not None:
                # Apply gentler mouth-corner warmth while speaking so speech articulation stays clear
                smile_scale = react["smile"] * (0.45 if d0 is not None else 1.0)
                x_d["exp"] = x_d["exp"] + self.smile_exp_delta * smile_scale

            nod_p = react["nod_pitch"] if react else 0.0
            nod_y = react["nod_yaw"] if react else 0.0
            nod_r = react["nod_roll"] if react else 0.0

            pose_scale = 0.65 if self.is_video else 1.0
            x_d = ctrl_motion(
                x_d,
                delta_yaw=float(np.clip(gaze_params["delta_yaw"] * pose_scale + nod_y, -15.0, 16.0)),
                delta_pitch=float(np.clip(gaze_params["delta_pitch"] * pose_scale + nod_p, -13.0, 12.0)),
                delta_roll=float(np.clip(gaze_params["delta_roll"] * pose_scale + nod_r, -9.0, 9.0)),
            )
            x_d["exp"] = _eye_delta(
                x_d["exp"].copy(),
                dx=gaze_params["eye_dx"],
                dy=gaze_params["eye_dy"],
            )

            x_d_kp = transform_keypoint(x_d)
            x_d_kp = self.stitch_net(cur_x_s_kp, x_d_kp)

            stream_ctx = (
                torch.cuda.stream(self.render_stream)
                if self.render_stream is not None
                else contextlib.nullcontext()
            )
            with torch.inference_mode(), stream_ctx:
                x_d_t = torch.from_numpy(x_d_kp).cuda().half()
                f3d = self.warp_mod(cur_f_s_t, cur_x_s_t, x_d_t)
                pred = self.decode_mod(f3d).clamp_(0.0, 1.0)
                warped = F.grid_sample(
                    pred, cur_grid, mode="bilinear", padding_mode="zeros", align_corners=False
                )
                out_t = (warped * cur_mask + cur_inv_bg).clamp_(0.0, 1.0)
                max_dim = int(os.environ.get("STREAM_MAX_DIM", "768"))
                cur_h, cur_w = out_t.shape[2], out_t.shape[3]
                if max_dim > 0 and max(cur_h, cur_w) > max_dim:
                    scale = max_dim / float(max(cur_h, cur_w))
                    new_h = max(2, int(round(cur_h * scale)) & ~1)
                    new_w = max(2, int(round(cur_w * scale)) & ~1)
                    out_t = F.interpolate(out_t, size=(new_h, new_w), mode="bilinear", align_corners=False)
                out_u8 = (out_t[0].permute(1, 2, 0) * 255.0).byte().cpu().numpy()

        bgr = cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)
        base_q = int(os.environ.get("STREAM_JPEG_QUALITY", "70"))
        jpeg_quality = int(jpeg_quality_override) if jpeg_quality_override is not None else base_q
        jpeg_quality = max(48, min(92, jpeg_quality))
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return buf.tobytes()

    def render_frame_snapshot(self) -> tuple[bytes, dict]:
        t_now = time.perf_counter()
        nx, ny, tracked = self.gaze.step(t_now)
        gp = gaze_to_motion_params(nx, ny, t_now, tracked)
        jpg = self._render_one_frame(self.x_s_info, None, gp, t_now, 1.0)
        return jpg, gp


engine = SibemGazeEngine()
ACTIVE_SESSIONS: dict[str, dict] = {}
app = FastAPI(title="Sibem Gaze Worker (Ditto GPU)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class GazePayload(BaseModel):
    x: float = 0.0
    y: float = 0.0
    detected: bool = True
    source: str = "api"


class SpeakPayload(BaseModel):
    audioBase64: str
    speechId: Optional[str] = None
    sessionId: Optional[str] = None
    emo: Optional[str] = None


class ReactionPayload(BaseModel):
    kind: str = "smile"
    strength: float = 1.0
    duration: float = 2.0
    sessionId: Optional[str] = None


class InterruptPayload(BaseModel):
    sessionId: Optional[str] = None


@app.on_event("startup")
def on_startup():
    engine.load()


@app.get("/health")
def health():
    return {
        "ok": engine.ready,
        "device": engine.device_name,
        "width": engine.width,
        "height": engine.height,
        "fpsTarget": engine.fps_target,
        "portrait": Path(engine.portrait_path).name,
        "avatarId": engine.avatar_id,
        "isVideo": engine.is_video,
        "sourceFrames": len(engine.frames_gpu),
        "videoFps": engine.video_fps,
        "gestures": list(engine.gesture_clips.keys()),
        "samplingSteps": getattr(engine, "sampling_steps", 6),
    }


@app.post("/gaze")
def post_gaze(payload: GazePayload):
    engine.gaze.update(payload.x, payload.y, payload.detected, payload.source)
    return {"ok": True}


@app.post("/reaction")
def post_reaction(payload: ReactionPayload):
    if not engine.ready:
        raise HTTPException(status_code=503, detail="Worker warming up")
    if payload.sessionId:
        entry = ACTIVE_SESSIONS.get(payload.sessionId)
        if not entry:
            return {"ok": True, "routed": False, "kind": payload.kind, "sessionId": payload.sessionId}
        target_sess = entry["sess"]
        if payload.kind == "blink":
            engine.trigger_blink(target_sess.blink)
        else:
            target_sess.reaction.trigger(payload.kind, payload.strength, payload.duration)
            target_sess.queue_gesture(payload.kind)
            if payload.kind in ("thumbs_up", "wave", "victory", "head_yes", "nod"):
                engine.trigger_blink(target_sess.blink)
        return {"ok": True, "routed": True, "kind": payload.kind, "sessionId": payload.sessionId}
    if payload.kind == "blink":
        engine.trigger_blink()
    else:
        engine.reaction.trigger(payload.kind, payload.strength, payload.duration)
        if payload.kind in ("thumbs_up", "wave", "victory", "head_yes", "nod"):
            engine.trigger_blink()
    return {"ok": True, "routed": True, "kind": payload.kind}


@app.post("/avatar/{avatar_id}")
def post_avatar(avatar_id: str):
    if not engine.ready:
        raise HTTPException(status_code=503, detail="Worker warming up")
    safe_id = "".join(ch for ch in avatar_id.lower() if ch.isalnum() or ch in ("-", "_"))
    candidate_mp4 = ROOT_DIR / "public" / "avatars" / f"{safe_id}.mp4"
    candidate_jpg = ROOT_DIR / "public" / "avatars" / f"{safe_id}.jpg"
    if candidate_mp4.is_file():
        candidate = candidate_mp4
    elif candidate_jpg.is_file():
        candidate = candidate_jpg
    elif safe_id == "sibem":
        loop_candidate = ROOT_DIR / "public" / "sibem_loop.mp4"
        candidate = loop_candidate if loop_candidate.is_file() else DEFAULT_PORTRAIT
    else:
        raise HTTPException(status_code=404, detail=f"Avatar '{safe_id}' not found")
    engine.set_portrait(str(candidate), avatar_id=safe_id, use_cache=True)
    return {
        "ok": True,
        "avatarId": engine.avatar_id,
        "width": engine.width,
        "height": engine.height,
        "isVideo": engine.is_video,
        "sourceFrames": len(engine.frames_gpu),
    }


def _clear_session_speech(entry: dict):
    target_sess = entry["sess"]
    raw_q = entry["raw_speak_queue"]
    target_sess.cancel_and_rotate_speech()
    while not raw_q.empty():
        try:
            raw_q.get_nowait()
            raw_q.task_done()
        except asyncio.QueueEmpty:
            break


@app.post("/speak")
def post_speak(payload: SpeakPayload):
    if not engine.ready:
        raise HTTPException(status_code=503, detail="Worker warming up")
    if payload.sessionId:
        entry = ACTIVE_SESSIONS.get(payload.sessionId)
        if not entry:
            return {"ok": True, "routed": False, "sessionId": payload.sessionId}
        target_sess = entry["sess"]
        gen = target_sess.speech_gen
        cancel_ev = target_sess.active_speech_cancel
        entry["loop"].call_soon_threadsafe(
            entry["raw_speak_queue"].put_nowait,
            (payload.audioBase64, payload.speechId, gen, payload.emo, cancel_ev),
        )
        return {"ok": True, "routed": True, "sessionId": payload.sessionId}
    audio_bytes = base64.b64decode(payload.audioBase64)
    job = engine.prepare_speech(audio_bytes, payload.speechId, emo=payload.emo)
    engine.speech_queue.put(job)
    return {"ok": True, "routed": True, "speechId": job["speechId"], "durationSec": job["durationSec"], "emo": job["emo"]}


@app.post("/interrupt")
def post_interrupt(payload: Optional[InterruptPayload] = None):
    if payload and payload.sessionId:
        entry = ACTIVE_SESSIONS.get(payload.sessionId)
        if not entry:
            return {"ok": True, "routed": False, "sessionId": payload.sessionId}
        entry["loop"].call_soon_threadsafe(_clear_session_speech, entry)
        return {"ok": True, "routed": True, "sessionId": payload.sessionId}
    engine.active_speech_cancel.set()
    while not engine.speech_queue.empty():
        try:
            engine.speech_queue.get_nowait()
        except queue.Empty:
            break
    return {"ok": True, "routed": True}


@app.post("/portrait")
async def post_portrait(file: UploadFile = File(...)):
    data = await file.read()
    tmp_path = Path("/tmp") / "_custom_portrait.jpg" if os.name != "nt" else (ROOT_DIR / "public" / "_custom_portrait.jpg")
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image")
    cv2.imwrite(str(tmp_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    engine.set_portrait(str(tmp_path), avatar_id="custom", use_cache=False)
    return {"ok": True, "avatarId": "custom", "width": engine.width, "height": engine.height}


@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket):
    await websocket.accept()
    session_id = websocket.query_params.get("sessionId") or ""
    sess = SessionState()
    stop_flag = asyncio.Event()
    raw_speak_queue: asyncio.Queue[tuple[str, Optional[str], int, Optional[str], threading.Event]] = asyncio.Queue()
    session_entry = {"sess": sess, "loop": asyncio.get_running_loop(), "raw_speak_queue": raw_speak_queue}
    if session_id:
        ACTIVE_SESSIONS[session_id] = session_entry
    await websocket.send_json(
        {
            "type": "ready",
            "width": engine.width,
            "height": engine.height,
            "fps": engine.fps_target,
            "device": engine.device_name,
            "avatarId": engine.avatar_id,
            "isVideo": engine.is_video,
            "sourceFrames": len(engine.frames_gpu),
        }
    )

    async def speak_worker_loop():
        while not stop_flag.is_set():
            try:
                audio_b64, speech_id, gen, emo, cancel_ev = await raw_speak_queue.get()
                try:
                    if stop_flag.is_set() or gen != sess.speech_gen or cancel_ev.is_set():
                        continue
                    audio_bytes = base64.b64decode(audio_b64)
                    job = await asyncio.to_thread(
                        engine.prepare_speech,
                        audio_bytes,
                        speech_id,
                        emo,
                        cancel_ev,
                    )
                    if not stop_flag.is_set() and gen == sess.speech_gen and not cancel_ev.is_set():
                        sess.speech_queue.put(job)
                except Exception as exc:
                    print(f"[ws_stream speak error] {exc}")
                finally:
                    raw_speak_queue.task_done()
            except asyncio.CancelledError:
                break

    async def rx_loop():
        try:
            while not stop_flag.is_set():
                msg = await websocket.receive_json()
                mtype = msg.get("type")
                if mtype == "gaze":
                    sess.gaze.update(
                        float(msg.get("x", 0.0)),
                        float(msg.get("y", 0.0)),
                        bool(msg.get("detected", True)),
                        str(msg.get("source", "webcam")),
                    )
                elif mtype == "smile":
                    sess.reaction.set_mirror_smile(float(msg.get("level", 0.0)))
                elif mtype == "reaction":
                    kind = str(msg.get("kind", "smile"))
                    if kind == "blink":
                        engine.trigger_blink(sess.blink)
                    else:
                        sess.reaction.trigger(kind, float(msg.get("strength", 1.0)), float(msg.get("duration", 2.0)))
                        sess.queue_gesture(kind)
                        if kind in ("thumbs_up", "wave", "victory", "head_yes", "nod"):
                            engine.trigger_blink(sess.blink)
                elif mtype == "reset_gaze":
                    sess.gaze.reset()
                elif mtype == "interrupt":
                    sess.cancel_and_rotate_speech()
                    while not raw_speak_queue.empty():
                        try:
                            raw_speak_queue.get_nowait()
                            raw_speak_queue.task_done()
                        except asyncio.QueueEmpty:
                            break
                elif mtype == "speak":
                    audio_b64 = msg.get("audioBase64") or ""
                    if audio_b64:
                        cancel_ev = sess.active_speech_cancel
                        await raw_speak_queue.put(
                            (audio_b64, msg.get("speechId"), sess.speech_gen, msg.get("emo"), cancel_ev)
                        )
                elif mtype == "audio_sync":
                    sid = str(msg.get("speechId") or "")
                    if sid:
                        client_t = max(0.0, float(msg.get("t", 0.0)))
                        with sess.audio_sync_lock:
                            sess.audio_sync_speech_id = sid
                            sess.audio_sync_started = True
                            sess.audio_sync_client_t = client_t
                            sess.audio_sync_recv_at = time.perf_counter()
                elif mtype == "audio_end":
                    sid = str(msg.get("speechId") or "")
                    if sid:
                        with sess.audio_sync_lock:
                            sess.audio_sync_ended_id = sid
                elif mtype == "ack":
                    n_ack = int(msg.get("n", 0))
                    if n_ack > sess.client_acked_frames:
                        sess.client_acked_frames = n_ack
                    sess.client_ack_seen = True
                    sess.last_client_ack_at = time.perf_counter()
        except (WebSocketDisconnect, Exception):
            stop_flag.set()

    async def tx_loop():
        active_job = None
        speech_t0 = 0.0
        job_dispatched_at = 0.0
        job_audio_playing = False
        lipsync_lead_sec = float(os.environ.get("LIPSYNC_LEAD_SEC", "0.08"))
        idle_fps_target = float(os.environ.get("IDLE_FPS_TARGET", "14.0"))
        base_jpeg_q = int(os.environ.get("STREAM_JPEG_QUALITY", "70"))
        adaptive_jpeg_q = base_jpeg_q
        max_in_flight = int(os.environ.get("MAX_IN_FLIGHT_FRAMES", "5"))
        frames_sent = 0
        last_gaze_ack = 0.0
        last_loop_t = time.perf_counter()
        slow_send_streak = 0
        # Seamless anchor-frame multi-gesture state machine:
        # Every clip starts & ends at frame 0 (hands clasped cleanly on the desk).
        # Mode: "rest" (gentle breathing on explain rest window) | "playing_clip" (one full gesture 0 -> N-1)
        gesture_mode = "rest"
        active_clip = "explain"
        loop_pos = 0.0
        idle_dir = 1.0
        rest_hold_until = 0.0

        def _interp_x_d(x0: dict, x1: dict, frac: float) -> dict:
            if frac <= 0.001 or x0 is x1:
                return x0
            if frac >= 0.999:
                return x1
            out = {}
            for k, v0 in x0.items():
                v1 = x1.get(k)
                if v1 is not None and k in ("exp", "pitch", "yaw", "roll", "t"):
                    out[k] = v0 * (1.0 - frac) + v1 * frac
                else:
                    out[k] = v0
            return out

        while not stop_flag.is_set():
            try:
                frame_t0 = time.perf_counter()
                dt_loop = max(0.0, min(0.15, frame_t0 - last_loop_t))
                last_loop_t = frame_t0
                pending_speech_start = None

                # Check if a new speech job arrived when idle (pull before gesture decision so speaking starts gesturing immediately)
                if active_job is None and not sess.speech_queue.empty():
                    try:
                        cand_job = sess.speech_queue.get_nowait()
                        cand_cancel = cand_job.get("cancel_event")
                        if cand_cancel is not None and cand_cancel.is_set():
                            active_job = None
                        else:
                            active_job = cand_job
                            speech_t0 = frame_t0
                            job_dispatched_at = frame_t0
                            job_audio_playing = False
                            pending_speech_start = {
                                "type": "speech_start",
                                "speechId": active_job["speechId"],
                                "durationSec": active_job["durationSec"],
                                "audioBase64": active_job["audioBase64"],
                                "emo": active_job.get("emo", "warm"),
                                "mime": "audio/mpeg",
                            }
                    except queue.Empty:
                        active_job = None

                # Sliding-window flow control: never stuff stale frames into TCP when Wi-Fi stalls.
                # Pause rendering until browser ACKs arrive so recovery jumps straight to live real-time frame!
                if (
                    pending_speech_start is None
                    and sess.client_ack_seen
                    and (frames_sent - sess.client_acked_frames) >= max_in_flight
                ):
                    if (frame_t0 - sess.last_client_ack_at) < 1.8:
                        adaptive_jpeg_q = max(54, adaptive_jpeg_q - 4)
                        await asyncio.sleep(0.02)
                        continue
                    # Safety valve if an ACK packet was delayed >1.8s: allow 1 probe frame to resync window
                    sess.client_acked_frames = frames_sent - max(0, max_in_flight - 1)

                if engine.is_video and engine.gesture_clips:
                    clip_frames = engine.gesture_clips.get(active_clip) or engine.frames_gpu
                    clip_fps = engine.gesture_fps.get(active_clip, engine.video_fps)
                    cycle_len = max(1, len(clip_frames) - 1)
                    step = dt_loop * clip_fps

                    if gesture_mode == "playing_clip":
                        loop_pos += step
                        if loop_pos >= cycle_len:
                            # Returned cleanly to anchor frame 0 (hands clasped on desk)
                            loop_pos = 0.0
                            gesture_mode = "rest"
                            active_clip = "explain"
                            idle_dir = 1.0
                            # Brief calm rest pause between consecutive speaking gestures so motion feels natural
                            rest_hold_until = frame_t0 + (0.75 if active_job is not None else 1.4)
                    else:
                        # Currently in calm resting window around anchor frame 0 on 'explain'
                        active_clip = "explain"
                        clip_frames = engine.gesture_clips.get("explain") or engine.frames_gpu
                        cycle_len = max(1, len(clip_frames) - 1)
                        step = dt_loop * engine.gesture_fps.get("explain", engine.video_fps)

                        pending = sess.pop_pending_gesture()
                        if pending and pending not in engine.gesture_clips:
                            # Graceful fallback if clip not present
                            if pending == "wave" and "welcome" in engine.gesture_clips:
                                pending = "welcome"
                            else:
                                pending = "explain" if "explain" in engine.gesture_clips else None

                        wants_speak_gesture = (
                            active_job is not None and frame_t0 >= rest_hold_until and pending is None
                        )
                        rel = loop_pos - cycle_len if loop_pos > cycle_len * 0.5 else loop_pos

                        if pending or wants_speak_gesture:
                            # Walk smoothly to exact anchor frame 0 before switching clips (takes <= 0.4s max)
                            if abs(rel) <= max(1.8, step * 1.6):
                                if pending:
                                    chosen = pending
                                else:
                                    speak_pool = [
                                        c for c in ("explain", "one_hand", "welcome") if c in engine.gesture_clips
                                    ] or ["explain"]
                                    chosen = speak_pool[sess.speak_pool_idx % len(speak_pool)]
                                    sess.speak_pool_idx += 1
                                active_clip = chosen
                                sess.active_clip = chosen
                                loop_pos = 0.0
                                gesture_mode = "playing_clip"
                            else:
                                # Re-queue pending while finishing the tiny walk back to frame 0
                                if pending:
                                    sess.queue_gesture(pending)
                                rel += (-1.0 if rel > 0 else 1.0) * min(abs(rel), step * 1.4)
                                loop_pos = rel % cycle_len
                        else:
                            # Gentle calm breathing ping-pong on resting window [-12..+10] around anchor 0
                            sess.active_clip = "rest"
                            rel += idle_dir * step * 0.6
                            if rel >= 10.0:
                                rel = 10.0
                                idle_dir = -1.0
                            elif rel <= -12.0:
                                rel = -12.0
                                idle_dir = 1.0
                            loop_pos = rel % cycle_len

                    cur_frames = engine.gesture_clips.get(active_clip) or engine.frames_gpu
                    src_fidx = int(round(loop_pos)) % max(1, len(cur_frames))
                    render_clip = active_clip
                else:
                    src_fidx = 0
                    render_clip = None

                nx, ny, tracked = sess.gaze.step(frame_t0)
                gp = gaze_to_motion_params(nx, ny, frame_t0, tracked)
                react = sess.reaction.step(frame_t0)

                if active_job is not None:
                    job_cancel = active_job.get("cancel_event")
                    is_cancelled = (job_cancel.is_set() if job_cancel is not None else False) or sess.active_speech_cancel.is_set()
                    if is_cancelled:
                        sid = active_job["speechId"]
                        active_job = None
                        job_audio_playing = False
                        pending_speech_start = None
                        await websocket.send_json({"type": "speech_end", "speechId": sid, "interrupted": True})
                        jpg = await asyncio.to_thread(
                            engine._render_one_frame, None, None, gp, frame_t0, 1.0, react, sess.blink, src_fidx, render_clip
                        )
                    else:
                        # Sync lip animation clock directly to the browser's real <audio>.currentTime
                        cur_sid = active_job["speechId"]
                        client_ended = False
                        with sess.audio_sync_lock:
                            if sess.audio_sync_ended_id == cur_sid:
                                client_ended = True
                            if sess.audio_sync_speech_id == cur_sid and sess.audio_sync_started:
                                synced_elapsed = max(0.0, sess.audio_sync_client_t + (frame_t0 - sess.audio_sync_recv_at))
                                target_t0 = frame_t0 - synced_elapsed
                                if not job_audio_playing:
                                    job_audio_playing = True
                                    speech_t0 = target_t0
                                else:
                                    # Smoothly correct minor jitter; snap on larger drift
                                    drift = abs(target_t0 - speech_t0)
                                    speech_t0 = target_t0 if drift > 0.08 else (speech_t0 * 0.5 + target_t0 * 0.5)

                        # Soft start after 0.22s if audio_sync hasn't arrived yet (avoids late mouth onset on high-RTT Wi-Fi),
                        # then audio_sync smoothly locks the exact millisecond as soon as it arrives.
                        if not job_audio_playing and not client_ended and (frame_t0 - job_dispatched_at) >= 0.22:
                            job_audio_playing = True
                            speech_t0 = frame_t0

                        if not job_audio_playing and not client_ended:
                            # Wait cleanly with closed resting mouth until browser confirms audio onset
                            jpg = await asyncio.to_thread(
                                engine._render_one_frame,
                                None,
                                None,
                                gp,
                                frame_t0,
                                1.0,
                                react,
                                sess.blink,
                                src_fidx,
                                render_clip,
                                adaptive_jpeg_q,
                            )
                        else:
                            elapsed = max(0.0, time.perf_counter() - speech_t0)
                            f_float = (elapsed + lipsync_lead_sec) * 25.0
                            i0 = max(0, int(math.floor(f_float)))
                            frac = f_float - i0
                            with active_job["lock"]:
                                cur_len = len(active_job["x_d_info_list"])
                                job_done = active_job["done"]
                                if cur_len == 0:
                                    x_d_frame = None
                                elif i0 >= cur_len - 1:
                                    x_d_frame = active_job["x_d_info_list"][-1]
                                else:
                                    x_d_frame = _interp_x_d(
                                        active_job["x_d_info_list"][i0],
                                        active_job["x_d_info_list"][i0 + 1],
                                        frac,
                                    )

                            finished = (
                                client_ended
                                or elapsed >= active_job["durationSec"] + 0.35
                                or (job_done and int(elapsed * 25.0) >= cur_len + 6)
                            )
                            if finished:
                                sid = active_job["speechId"]
                                has_next = not sess.speech_queue.empty()
                                active_job = None
                                job_audio_playing = False
                                await websocket.send_json({"type": "speech_end", "speechId": sid, "interrupted": False, "chained": has_next})
                                if has_next:
                                    try:
                                        cand_job = sess.speech_queue.get_nowait()
                                        cand_cancel = cand_job.get("cancel_event")
                                        if cand_cancel is not None and cand_cancel.is_set():
                                            raise queue.Empty()
                                        active_job = cand_job
                                        speech_t0 = time.perf_counter()
                                        job_dispatched_at = speech_t0
                                        job_audio_playing = False
                                        pending_speech_start = {
                                            "type": "speech_start",
                                            "speechId": active_job["speechId"],
                                            "durationSec": active_job["durationSec"],
                                            "audioBase64": active_job["audioBase64"],
                                            "emo": active_job.get("emo", "warm"),
                                            "mime": "audio/mpeg",
                                        }
                                        jpg = await asyncio.to_thread(
                                            engine._render_one_frame,
                                            None,
                                            None,
                                            gp,
                                            frame_t0,
                                            1.0,
                                            react,
                                            sess.blink,
                                            src_fidx,
                                            render_clip,
                                            adaptive_jpeg_q,
                                        )
                                    except queue.Empty:
                                        jpg = await asyncio.to_thread(
                                            engine._render_one_frame,
                                            None,
                                            None,
                                            gp,
                                            frame_t0,
                                            1.0,
                                            react,
                                            sess.blink,
                                            src_fidx,
                                            render_clip,
                                            adaptive_jpeg_q,
                                        )
                                else:
                                    jpg = await asyncio.to_thread(
                                        engine._render_one_frame,
                                        None,
                                        None,
                                        gp,
                                        frame_t0,
                                        1.0,
                                        react,
                                        sess.blink,
                                        src_fidx,
                                        render_clip,
                                        adaptive_jpeg_q,
                                    )
                            else:
                                fade_in = min(1.0, (elapsed * 25.0 + 1.5) / 2.0)
                                fade_out = (
                                    1.0
                                    if (not job_done or not sess.speech_queue.empty())
                                    else min(1.0, max(0.0, (cur_len - int(elapsed * 25.0)) / 4.0))
                                )
                                f_alpha = min(fade_in, fade_out)
                                jpg = await asyncio.to_thread(
                                    engine._render_one_frame,
                                    x_d_frame,
                                    active_job["d0"],
                                    gp,
                                    frame_t0,
                                    f_alpha,
                                    react,
                                    sess.blink,
                                    src_fidx,
                                    render_clip,
                                    adaptive_jpeg_q,
                                )
                else:
                    jpg = await asyncio.to_thread(
                        engine._render_one_frame,
                        None,
                        None,
                        gp,
                        frame_t0,
                        1.0,
                        react,
                        sess.blink,
                        src_fidx,
                        render_clip,
                        adaptive_jpeg_q,
                    )

                send_timeout = 1.5 if pending_speech_start is not None else 0.30
                send_t0 = time.perf_counter()
                try:
                    await asyncio.wait_for(websocket.send_bytes(jpg), timeout=send_timeout)
                    frames_sent += 1
                    send_dt = time.perf_counter() - send_t0
                    slow_send_streak = 0
                    # Dynamically step down JPEG quality when Wi-Fi slows down so TCP never builds a lag queue
                    if send_dt > 0.025 or (sess.client_ack_seen and (frames_sent - sess.client_acked_frames) >= max_in_flight - 1):
                        adaptive_jpeg_q = max(54, adaptive_jpeg_q - 4)
                    elif send_dt < 0.010 and adaptive_jpeg_q < base_jpeg_q:
                        adaptive_jpeg_q = min(base_jpeg_q, adaptive_jpeg_q + 2)
                except asyncio.TimeoutError:
                    slow_send_streak += 1
                    adaptive_jpeg_q = max(54, adaptive_jpeg_q - 10)
                    if pending_speech_start is not None:
                        job_dispatched_at = time.perf_counter()
                        speech_t0 = job_dispatched_at
                        await asyncio.wait_for(websocket.send_json(pending_speech_start), timeout=2.0)
                    if slow_send_streak >= 12:
                        print(f"[ws_stream] Backpressure timeout ({slow_send_streak} frames), closing socket cleanly.")
                        stop_flag.set()
                        break
                    await asyncio.sleep(0.05)
                    continue

                if pending_speech_start is not None:
                    # Dispatch audio payload to browser; lip motion begins as soon as audio_sync confirms real playback.
                    job_dispatched_at = time.perf_counter()
                    speech_t0 = job_dispatched_at
                    await websocket.send_json(pending_speech_start)
                if frame_t0 - last_gaze_ack > 1.0:
                    last_gaze_ack = frame_t0
                    await websocket.send_json(
                        {
                            "type": "telemetry",
                            "yaw": round(gp["delta_yaw"] + react["nod_yaw"], 2),
                            "pitch": round(gp["delta_pitch"] + react["nod_pitch"], 2),
                            "tracked": tracked,
                            "speaking": active_job is not None,
                            "blinking": (0.06 <= (frame_t0 - sess.blink.started_at) <= 0.24),
                            "reaction": react["kind"],
                            "clip": sess.active_clip,
                            "avatarId": engine.avatar_id,
                            "renderMs": round((time.perf_counter() - frame_t0) * 1000.0, 1),
                        }
                    )

                dt = time.perf_counter() - frame_t0
                target_fps = engine.fps_target if active_job is not None else min(engine.fps_target, idle_fps_target)
                sleep_for = max(0.002, (1.0 / target_fps) - dt)
                await asyncio.sleep(sleep_for)
            except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
                stop_flag.set()
                break
            except Exception as exc:
                print(f"[ws_stream tx error] {exc}")
                stop_flag.set()
                break

    speak_task = asyncio.create_task(speak_worker_loop())
    rx_task = asyncio.create_task(rx_loop())
    tx_task = asyncio.create_task(tx_loop())
    try:
        await stop_flag.wait()
    finally:
        sess.cancel_and_rotate_speech()
        if session_id and ACTIVE_SESSIONS.get(session_id) is session_entry:
            ACTIVE_SESSIONS.pop(session_id, None)
        speak_task.cancel()
        rx_task.cancel()
        tx_task.cancel()
        if not ACTIVE_SESSIONS and torch.cuda.is_available():
            try:
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("GAZE_WORKER_PORT", "8766"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
