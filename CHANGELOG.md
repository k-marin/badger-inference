# Changelog

## 0.1.0-alpha — 2027-01-01

- Local MLX inference on Apple Silicon with resident and SSD-backed expert execution, native Flash Next workers and editor integration.
- Independent Python 3.12 installation, Badger model library, optional oMLX discovery and explicit Hugging Face downloads.
- Standalone DeepSeek V4.1 DSpark with shared MLX expert slots, verified rollback and optional predictive reads, validated DSML framing and quantized Inkling projection loading.
- Reproducible coding benchmarks, contribution guidelines and release checks.
- Pinned pip in the local environment to fix installation on macOS runners with older Python 3.12 tooling.
- Serialized manager shutdown with worker startup and removed reverse DNS lookups from manager listener startup.

Built with Muse Spark Open. The separately licensed [Muse Spark adapter](docs/muse-spark.md) is included. Supply your own model weights. Hardware and checkpoint tests require local assets and may be skipped in CI. See [release checks](docs/release.md).
