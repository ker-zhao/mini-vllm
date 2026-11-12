"""HTTP server for mini-vllm inference."""

from minivllm.server.app import create_app

__all__ = ["create_app"]
