"""Compatibility entry point for tools.build_model."""
import sys

from tools import build_model as implementation


if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
