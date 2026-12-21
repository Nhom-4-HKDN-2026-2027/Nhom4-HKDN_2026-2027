"""Backward-compatible alias for the OpenAQ adapter."""

from ingest.adapters.openaq import read_observations

__all__ = ["read_observations"]
