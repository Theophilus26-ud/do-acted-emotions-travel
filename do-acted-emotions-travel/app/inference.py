"""Standalone offline CPU inference module for the F3 Dual-Head SER model."""
from pathlib import Path
from math import gcd
import json
import time
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Wav2Vec2Config, Wav2Vec2Model

try:
    from torch.ao.quantization import quantize_dynamic
except ImportError:
    from torch.quantization import quantize_dynamic

TARGET_SR = 16000
MIN_SEC = 0.25
MAX_SEC = 30.0
EMO_ORDER = ["anger", "disgust", "fear", "happy", "neutral", "sad"]


class SER(nn.Module):
    """Dual-head wav2vec 2.0 Speech Emotion Recognition model (F3)."""

    def __init__(self, config_path: Path, heads=("voice", "hard"), dropout: float = 0.2):
        super().__init__()
        cfg = Wav2Vec2Config.from_json_file(str(config_path))
        cfg.layerdrop = 0.0
        self.w2v = Wav2Vec2Model(cfg)
        self.heads = list(heads)
        self.layer_w = nn.Parameter(torch.zeros(13))
        self.norm = nn.LayerNorm(cfg.hidden_size)
        self.drop = nn.Dropout(dropout)
        self.out = nn.ModuleDict({h: nn.Linear(cfg.hidden_size, 6) for h in self.heads})

    def forward(self, x: torch.Tensor) -> dict:
        hs = torch.stack(self.w2v(x, output_hidden_states=True).hidden_states, dim=1)
        pooled = hs.mean(dim=2)
        w = torch.softmax(self.layer_w, dim=0)
        z = self.drop(self.norm((pooled * w[None, :, None]).sum(dim=1)))
        return {h: self.out[h](z) for h in self.heads}


def preprocess_audio(audio_path: Path) -> tuple:
    """Load audio, mix to mono, resample to 16 kHz, validate bounds, and standardize."""
    audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    orig_sr = int(sr)
    if orig_sr != TARGET_SR:
        g = gcd(orig_sr, TARGET_SR)
        audio = resample_poly(audio, TARGET_SR // g, orig_sr // g).astype(np.float32)

    duration = len(audio) / float(TARGET_SR)
    if duration < MIN_SEC:
        raise ValueError(f"Audio clip too short ({duration:.2f}s). Minimum length is {MIN_SEC}s.")
    if duration > MAX_SEC:
        audio = audio[: int(MAX_SEC * TARGET_SR)]
        duration = MAX_SEC

    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < 1e-5:
        raise ValueError("Audio appears silent (RMS energy below threshold).")

    std_audio = ((audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)).astype(np.float32)
    return std_audio, {
        "original_sr": orig_sr,
        "resampled": orig_sr != TARGET_SR,
        "duration_s": round(duration, 2),
        "rms_db": round(20.0 * float(np.log10(rms + 1e-12)), 1),
    }


class SERPredictor:
    """Offline CPU inference engine for Flask deployment."""

    def __init__(self, artifacts_dir: Path, use_int8: bool = False):
        self.artifacts_dir = Path(artifacts_dir)
        self.meta = json.loads((self.artifacts_dir / "model_meta.json").read_text())
        self.emotions = self.meta["emotions"]
        self.use_int8 = use_int8

        cfg_path = self.artifacts_dir / self.meta["config_file"]
        weights_path = self.artifacts_dir / self.meta["weights_file"]

        model = SER(cfg_path, heads=self.meta["heads"])
        raw_state = torch.load(weights_path, map_location="cpu", weights_only=True)
        fp32_state = {k: (v.float() if v.is_floating_point() else v) for k, v in raw_state.items()}
        model.load_state_dict(fp32_state, strict=True)
        model.eval()

        if use_int8:
            model = quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8).eval()

        self.model = model

    @torch.no_grad()
    def predict_file(self, audio_path: Path) -> dict:
        std_audio, audio_stats = preprocess_audio(Path(audio_path))
        x = torch.from_numpy(std_audio)[None]

        t0 = time.perf_counter()
        out = self.model(x)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        p_hard = F.softmax(out["hard"].float(), dim=1)[0].numpy()
        p_voice = F.softmax(out["voice"].float(), dim=1)[0].numpy()

        intended_idx = int(p_hard.argmax())
        voice_idx = int(p_voice.argmax())
        intended_label = self.emotions[intended_idx]
        voice_label = self.emotions[voice_idx]

        # Plain-English interpretation comparing speaker expression vs. predicted listener perception
        travel_prob = float(p_voice[intended_idx])
        head_gap_tvd = round(float(0.5 * np.abs(p_hard - p_voice).sum()), 3)
        if intended_label == voice_label and travel_prob >= 0.50:
            travel_level = "high"
            travel_verdict = (
                f"Likely {intended_label.capitalize()} — comes through clearly in voice alone "
                f"(listeners are predicted to agree)."
            )
        elif intended_label == voice_label:
            travel_level = "moderate"
            travel_verdict = (
                f"Likely {intended_label.capitalize()} — leads in voice perception, "
                f"though human listeners may split votes."
            )
        else:
            travel_level = "low"
            travel_verdict = (
                f"Subtle {intended_label.capitalize()} — vocal cues suggest {intended_label}, "
                f"but most voice-only listeners would likely hear {voice_label}."
            )

        return {
            "intended": {
                "top_emotion": intended_label,
                "confidence": round(float(p_hard[intended_idx]) * 100.0, 1),
                "probs": {e: round(float(p_hard[i]) * 100.0, 1) for i, e in enumerate(self.emotions)},
            },
            "voice_listeners": {
                "top_emotion": voice_label,
                "confidence": round(float(p_voice[voice_idx]) * 100.0, 1),
                "probs": {e: round(float(p_voice[i]) * 100.0, 1) for i, e in enumerate(self.emotions)},
            },
            "travel_analysis": {
                "level": travel_level,
                "intended_share_in_listener_votes": round(travel_prob * 100.0, 1),
                "head_divergence_tvd": head_gap_tvd,
                "verdict": travel_verdict,
            },
            "audio": audio_stats,
            "inference_ms": latency_ms,
            "runtime_mode": "CPU (Dynamic INT8)" if self.use_int8 else "CPU (FP32)",
        }
