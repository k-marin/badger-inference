# Security

This alpha serves a single local user. Keep listeners on loopback. Treat credentials, prompt caches, agent transcripts, traces and model directories as private. Review tool permissions before allowing an editor to change files or run commands. A model response is untrusted input.

Download only checkpoints you trust. Prefer an immutable revision and verify its provenance independently. Badger's downloader selects model data files and skips repository Python. Large or malformed models can still exhaust disk, memory or compute. The installer retrieves Python wheels and native builds fetch Swift dependencies.

Report vulnerabilities privately to the repository owner through GitHub private vulnerability reporting when available. If unavailable, ask the maintainer for a private contact without posting exploit details. Include a minimal synthetic example, the commit and runtime versions. Remove tokens, prompts, local paths and personal data.
