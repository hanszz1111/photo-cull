"""Compatibility entry point for tools.preference_benchmark."""
import sys

from tools import preference_benchmark as implementation


if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
