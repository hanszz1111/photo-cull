"""Compatibility entry point for photo_cull.app."""
import sys

from photo_cull import app as implementation


if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
