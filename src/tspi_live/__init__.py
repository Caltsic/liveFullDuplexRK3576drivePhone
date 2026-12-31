"""Public Python SDK exports for `tspi_live`."""

from .audio_io import (
    AlsaAudioIO,
    AudioIO,
    NullAudioIO,
    PipeWireAudioIO,
    WavFileAudioIO,
    create_audio_io,
    generate_sine_pcm16,
    pcm16_rms,
    read_wav_as_pcm16_mono,
    resample_pcm16_mono,
    write_pcm16_to_wav,
)
from .config import (
    AppConfig,
    AudioConfig,
    LiveConfig,
    PACKAGE_VERSION,
    SlowBrainConfig,
    UIBusConfig,
    parse_env_file,
    redact_secret,
    sanitize_mapping_for_log,
)
from .events import AssistantState, PendingConfirmation, ToolCallItem, UIEvent, VoiceEvent
from .exceptions import (
    AudioIOError,
    AuthConfigError,
    ConfirmationError,
    LiveError,
    ProtocolError,
    SlowBrainError,
    TransportError,
)
from .orchestrator import DualBrainOrchestrator, LIVE_VOICE_SYSTEM_INSTRUCTION, build_fast_brain_tool_declarations
from .phone_bridge import PhoneBridge, SLOW_BRAIN_TOOL_DECLARATIONS
from .slow_brain import HeliumSlowBrain, KeepAliveGeminiHttpClient, SlowBrainResult
from .ui_bus import LocalUIEventBus
from .voice_transport import GeminiLiveClient, VoiceTransport, build_live_setup_payload, parse_live_server_message
from .wakeword import (
    EnergyVadDetector,
    ManualWakeWordDetector,
    RknnWakeWordDetector,
    WakeWordDetection,
    WakeWordDetector,
    probe_rk3576_npu,
)
from .ws_client import AsyncWebSocketClient

__version__ = PACKAGE_VERSION

__all__ = [
    "PACKAGE_VERSION",
    "__version__",
    "AppConfig",
    "LiveConfig",
    "SlowBrainConfig",
    "AudioConfig",
    "UIBusConfig",
    "parse_env_file",
    "redact_secret",
    "sanitize_mapping_for_log",
    "AssistantState",
    "PendingConfirmation",
    "ToolCallItem",
    "VoiceEvent",
    "UIEvent",
    "LiveError",
    "AuthConfigError",
    "TransportError",
    "ProtocolError",
    "SlowBrainError",
    "AudioIOError",
    "ConfirmationError",
    "AsyncWebSocketClient",
    "VoiceTransport",
    "GeminiLiveClient",
    "build_live_setup_payload",
    "parse_live_server_message",
    "AudioIO",
    "PipeWireAudioIO",
    "AlsaAudioIO",
    "WavFileAudioIO",
    "NullAudioIO",
    "create_audio_io",
    "pcm16_rms",
    "resample_pcm16_mono",
    "read_wav_as_pcm16_mono",
    "write_pcm16_to_wav",
    "generate_sine_pcm16",
    "WakeWordDetector",
    "WakeWordDetection",
    "ManualWakeWordDetector",
    "EnergyVadDetector",
    "RknnWakeWordDetector",
    "probe_rk3576_npu",
    "PhoneBridge",
    "SLOW_BRAIN_TOOL_DECLARATIONS",
    "HeliumSlowBrain",
    "KeepAliveGeminiHttpClient",
    "SlowBrainResult",
    "LocalUIEventBus",
    "DualBrainOrchestrator",
    "LIVE_VOICE_SYSTEM_INSTRUCTION",
    "build_fast_brain_tool_declarations",
]
