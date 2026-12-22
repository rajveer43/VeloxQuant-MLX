# The single home for all tests. Most are MLX-dependent (Apple Silicon). The
# pure-Python, MLX-free ones live in the non_metal/ subdirectory, which has NO
# __init__.py on purpose so it can also run on plain Linux CI without importing
# this package -- see docs/CI_AND_TESTING.md#the-non_metal-subdirectory.
from __future__ import annotations
