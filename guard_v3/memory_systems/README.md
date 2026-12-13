# VibeMemBench memory plugins

Copy both Python files into the upstream `scripts/memory_systems/` directory. Keep its original `__init__.py`. CGAM v2 reuses the history parser from `cgam.py`. It reads compatible summary cards when available and performs no model inference on a cache miss.

See the [installation and reproduction guide](../README.md).
