"""Compatibility entry point for tools.preference_transfer."""
import sys

from tools import preference_transfer as implementation


if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
