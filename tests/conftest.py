"""Shared pytest configuration.

The API and worker images preserve the repository package layout under
``/app``, so tests use the same ``apps.api.app`` imports in every environment.
"""

from __future__ import annotations
