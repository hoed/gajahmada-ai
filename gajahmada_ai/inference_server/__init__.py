"""
GajahMada AI — Standalone Native BumbleCore Inference Service (`gajahmada_ai.inference_server`).
"""
from gajahmada_ai.inference_server.app import (
    InferenceServiceConfig,
    InferenceServiceState,
    create_inference_app,
)

__all__ = [
    "InferenceServiceConfig",
    "InferenceServiceState",
    "create_inference_app",
]
