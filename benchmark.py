"""Compatibility entry point for tools.benchmark."""
import sys

from tools import benchmark as implementation


if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
