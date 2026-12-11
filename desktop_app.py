"""Compatibility entry point for photo_cull.desktop_app."""
import sys

from photo_cull import desktop_app as implementation


if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
