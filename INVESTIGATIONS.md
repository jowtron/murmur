# Parked investigations

## Local speech models to try (parked 2026-12-16)

Raised in the wharf session while moving eastsidefm's transcription off Groq. Jo asked to park it here so a murmur session picks it up. Nothing below has been measured yet; treat the claims as leads to verify, not facts.

### 1. Parakeet: v2 → v3?

murmur runs `sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8` (`src-tauri/src/parakeet.rs`, models in `~/Library/Application Support/murmur/parakeet-models/`, downloaded Aug 2025). NVIDIA has since released **parakeet-tdt-0.6b-v3**, which adds 25 European languages (v2 is English-only). Questions to answer:

- Is there a sherpa-onnx int8 export of v3 (`sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8`)? If so it should drop in beside v2.
- On English, is v3 actually better than v2, or only broader? Compare WER and speed on the same files before switching the default; keep v2 if English gets worse.
- Alternative runtime: Homebrew whisper.cpp 1.9.5 now ships `parakeet-cli` (ggml, Metal on the M1 Max; default model name `ggml-parakeet-tdt-0.6b-v3.bin`). Its options are thin (`-ps` print segments, `-otxt`; no JSON or word timestamps), so it is a speed comparison, not a replacement for sherpa-onnx.

### 2. IBM Granite Speech 4.1 2B

Apache 2.0, open weights. Reported #1 on the Hugging Face Open ASR Leaderboard in April–May 2026 (mean WER ~5.33 vs ~8.2 for Whisper large-v3). Variants: the autoregressive 2B, a non-autoregressive **2B-NAR** (fast), and **2B-Plus** (speaker-attributed ASR + word-level timestamps). Community MLX builds for Apple Silicon (4/5/6-bit). Runs via Transformers, vLLM, llama.cpp GGUF or mlx-audio: no drop-in Rust/sherpa path, so it would likely be a Python sidecar or an MLX port.

### 3. Cohere Transcribe

`cohere-transcribe-03-2026` (2B, Apache 2.0, gated download on Hugging Face: accept a contact form) with community MLX conversions (8-bit, FP16). On 2026-12-07 Cohere released **Transcribe 2** and a **450M Nano** model (Nano is the interesting one for a laptop). Check whether Transcribe 2's weights are downloadable or API-only, and what timestamps it gives.

### How to run the comparison

- Same 3–4 files murmur already handles well (a clean single speaker, a noisy room recording, a podcast with music, a long file), with a hand-checked reference for a few minutes of each.
- Measure WER on those minutes, realtime speed on the M1 Max, memory, and whether segment/word timestamps come out (murmur's SRT/VTT/JSON outputs and chaptering need them).
- Whisper's advantage today is mature timestamped output; a new engine is only worth wiring in if it wins on accuracy or speed by a clear margin.

Sources: [Granite Speech 4.1 (MarkTechPost)](https://www.marktechpost.com/2026/04/30/ibm-releases-two-granite-speech-4-1-2b-models-autoregressive-asr-with-translation-and-non-autoregressive-editing-for-fast-inference/), [granite-speech GitHub](https://github.com/ibm-granite/granite-speech), [Granite 4.1 MLX 5-bit](https://huggingface.co/divydeep/granite-speech-4.1-2b-mlx-5bit), [Cohere Transcribe blog](https://cohere.com/blog/transcribe), [Cohere Transcribe MLX 8-bit](https://huggingface.co/mlx-community/cohere-transcribe-03-2026-mlx-8bit), [Transcribe 2 and Nano (TechCrunch)](https://techcrunch.com/2026/12/07/cohere-updates-its-open-source-transcription-model-launches-a-nano-version/).
