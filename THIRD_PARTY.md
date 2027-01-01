# Third-party material

| Component | What Badger includes | Terms or origin |
|---|---|---|
| MLX | Metal dispatch, encoder and tracing patches | [MLX notice](licenses/mlx.txt) |
| MLX Swift | Binding changes for custom operations | [MLX Swift notice](licenses/mlx-swift.txt) |
| MLX Swift LM | Flash Next model, cache and routing changes | [MLX Swift LM notice](licenses/mlx-swift-lm.txt) |
| Muse Spark Open | Adapted [text tower](badger_inference/adapters/tower.py) | [License](licenses/Muse.md) and [usage policy](licenses/Muse-Usage.md). Redistribution review outstanding. |

The [Swift package resolution](native/Package.resolved) records the upstream revisions. Build scripts apply local patches to disposable checkouts. Keep those patches and notices together. Review all transitive dependencies again before distributing compiled binaries.

The [Python wheel lock](requirements-macos-arm64-py312.lock) describes packages installed separately, including MLX, MLX-LM, MLX-VLM, Transformers and Hugging Face Hub. Each retains its upstream terms. The optional oMLX application, external Splash engine, Xcode, VS Code, Playwright browsers and model weights are not included in the source package. Install and review those separately. A model alias identifies a checkpoint and does not grant redistribution rights.
