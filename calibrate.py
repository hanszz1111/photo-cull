"""Compatibility entry point for tools.calibrate."""
import sys

from tools import calibrate as implementation


if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
