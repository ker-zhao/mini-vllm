"""HTTP server for Mini-VLLM inference."""

from minivllm.server.app import create_app

__all__ = ["create_app"]
