"""Compatibility entry point for tools.train_aesthetic."""
import sys

from tools import train_aesthetic as implementation


if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
