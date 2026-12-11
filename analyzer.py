"""Compatibility entry point for photo_cull.analyzer."""
import sys

from photo_cull import analyzer as implementation

sys.modules[__name__] = implementation
