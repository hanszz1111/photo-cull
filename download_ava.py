"""Compatibility entry point for tools.download_ava."""
import sys

from tools import download_ava as implementation


if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
