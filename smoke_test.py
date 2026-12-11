"""Compatibility entry point for tools.smoke_test."""
import sys

from tools import smoke_test as implementation


if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
