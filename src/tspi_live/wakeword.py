"""Pluggable Wake-Word / VAD layer with RK3576 NPU (RKNN) extension seam."""

from __future__ import annotations

import abc
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .audio_io import pcm16_rms


@dataclass(frozen=True)
class WakeWordDetection:
    """Positive wake-word detection event."""

    keyword: str
    confidence: float
    detector: str
    timestamp: float = field(default_factory=time.time)


class WakeWordDetector(abc.ABC):
    """Abstract local wake-word / speech-trigger detector consuming 16kHz PCM16 frames."""

    @abc.abstractmethod
    def process_frame(self, pcm_16k: bytes) -> WakeWordDetection | None: ...

    def reset(self) -> None:
        return None

    def close(self) -> None:
        return None


class ManualWakeWordDetector(WakeWordDetector):
    """No-op audio detector triggered explicitly via UI Bus `wake` command or CLI."""

    def __init__(self, keyword: str = "manual") -> None:
        self.keyword = keyword
        self._armed_trigger: str | None = None

    def trigger(self, keyword: str | None = None) -> None:
        self._armed_trigger = keyword or self.keyword

    def process_frame(self, pcm_16k: bytes) -> WakeWordDetection | None:
        if self._armed_trigger is not None:
            kw = self._armed_trigger
            self._armed_trigger = None
            return WakeWordDetection(keyword=kw, confidence=1.0, detector="manual")
        return None

    def reset(self) -> None:
        self._armed_trigger = None


class EnergyVadDetector(WakeWordDetector):
    """Pure-Python RMS energy detector for lightweight local speech-activity wake or idle tracking."""

    def __init__(
        self,
        *,
        rms_threshold: float = 0.035,
        consecutive_frames: int = 4,
        cooldown_sec: float = 2.0,
    ) -> None:
        self.rms_threshold = max(0.001, float(rms_threshold))
        self.consecutive_frames = max(1, int(consecutive_frames))
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self._streak = 0
        self._last_fire = 0.0

    def process_frame(self, pcm_16k: bytes) -> WakeWordDetection | None:
        rms = pcm16_rms(pcm_16k)
        if rms >= self.rms_threshold:
            self._streak += 1
            now = time.monotonic()
            if self._streak >= self.consecutive_frames and (now - self._last_fire) >= self.cooldown_sec:
                self._streak = 0
                self._last_fire = now
                conf = min(1.0, rms / (self.rms_threshold * 3.0))
                return WakeWordDetection(keyword="voice_activity", confidence=round(conf, 3), detector="energy_vad")
        else:
            self._streak = 0
        return None

    def reset(self) -> None:
        self._streak = 0


def probe_rk3576_npu() -> dict[str, Any]:
    """Non-destructive probe for RK3576 RKNPU device node and runtime library."""
    render_node = Path("/dev/dri/renderD129")
    librknn = Path("/usr/lib/librknnrt.so")
    return {
        "render_node": str(render_node),
        "render_node_exists": render_node.exists(),
        "render_node_accessible": os.access(render_node, os.R_OK | os.W_OK) if render_node.exists() else False,
        "librknnrt_path": str(librknn),
        "librknnrt_exists": librknn.is_file(),
        "ready": bool(render_node.exists() and os.access(render_node, os.R_OK | os.W_OK) and librknn.is_file()),
    }


class RknnWakeWordDetector(WakeWordDetector):
    """Reserved RK3576 NPU (`librknnrt.so` + `.rknn`) wake-word detector seam.

    Verifies RK3576 NPU hardware availability cleanly now and holds the exact
    `WakeWordDetector` contract so dropping in a compiled `.rknn` KWS model
    (e.g. openWakeWord / Sherpa-ONNX RKNN) requires zero changes to the orchestrator.
    """

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        keyword: str = "hey_taishan",
        threshold: float = 0.65,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        self.keyword = keyword
        self.threshold = float(threshold)
        self.npu_status = probe_rk3576_npu()
        self._loaded = False

    @property
    def is_ready(self) -> bool:
        return bool(self.npu_status.get("ready") and self.model_path is not None and self.model_path.is_file())

    def load(self) -> None:
        if not self.npu_status.get("ready"):
            raise RuntimeError(
                f"RK3576 NPU not ready (renderD129/librknnrt.so): {self.npu_status}"
            )
        if self.model_path is None or not self.model_path.is_file():
            raise FileNotFoundError(
                "RKNN wake-word `.rknn` model not configured yet; pass model_path when deploying Stage-2.2 KWS."
            )
        raise NotImplementedError(
            "RknnWakeWordDetector ctypes binding for `.rknn` KWS graph is reserved for Stage-2.2 model deployment."
        )

    def process_frame(self, pcm_16k: bytes) -> WakeWordDetection | None:
        # Safe no-op until a compiled `.rknn` model is loaded in Stage-2.2
        return None
