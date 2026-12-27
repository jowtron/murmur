# Murmur — Project Notes for Claude

Tauri 2 desktop app for bulk audio transcription with optional speaker diarization. Rust backend, TypeScript+Vite frontend (vanilla, no framework). macOS Apple Silicon only.

GitHub: `jowtron/murmur`. Releases: `v0.1.0` → `v0.4.x` with bundled `Whisper.Transcriber.app.zip`.

## Build

Always build the .app bundle from the project root with the deployment-target overrides:

```bash
CMAKE_OSX_DEPLOYMENT_TARGET=10.15 MACOSX_DEPLOYMENT_TARGET=10.15 npx tauri build --bundles app
```

`--bundles app` produces `src-tauri/target/release/bundle/macos/Murmur.app`. Without that flag, Tauri tries to make a `.dmg` and fails.

If the build fails with `failed to read plugin permissions` pointing at the old `audiobooks/whisper-transcriber/` path, stale build-script outputs from the directory rename are to blame: `rm -rf src-tauri/target/{debug,release}/build/tauri-*` and rebuild (keeps the expensive whisper.cpp/sherpa caches).

`CMAKE_OSX_DEPLOYMENT_TARGET=10.15` is required because whisper.cpp's `std::filesystem` needs 10.15+. Setting only `MACOSX_DEPLOYMENT_TARGET` is not enough — the cmake crate overrides it.

For a fast dev iteration: `cd src-tauri && cargo check` (~3s). Frontend typecheck: `npx tsc --noEmit`.

Project lives at `/Users/joseph/Claude_Code/murmur/`. Cargo package, lib, and binary are all `murmur`. Bundle identifier: `com.jowtron.murmur`. Data dir: `~/Library/Application Support/murmur/{models,sherpa-models,templates}` (one-shot startup migration in `lib.rs::migrate_legacy_data_dir` moves a legacy `whisper-transcriber/` dir over).

## Layout

- `index.html` — single-page UI markup. Top settings bar, queue, modals.
- `src/main.ts` — all frontend logic. Vanilla TS, no framework. Long file (~4.4K lines).
- `src/styles.css` — vanilla CSS.
- `src-tauri/src/lib.rs` — Tauri command registration.
- `src-tauri/src/commands.rs` — all Tauri commands. Long (~3.2K lines).
- `src-tauri/src/transcriber.rs` — Whisper bindings, model enum, audio decode/resample.
- `src-tauri/src/assemblyai.rs` / `deepgram.rs` / `sherpa.rs` — per-engine modules.
- `src-tauri/src/yamnet.rs` — TFLite-based speech/music classifier.
- `src-tauri/src/gap_detection.rs` — energy-based silence detection (legacy fallback).
- `src-tauri/src/mp4_chapters.rs` — reads chapters already embedded in MP4/M4A/M4B containers.
- `src-tauri/src/template.rs` — audio fingerprint template matching (NCC).
- `src-tauri/src/flac_utils.rs` — FLAC seek table repair, chapter embedding via bundled `metaflac`.
- `src-tauri/binaries/` — bundled `metaflac` + `libFLAC` + `libogg` (ad-hoc codesigned, `@executable_path` rpaths).
- `src-tauri/resources/` — bundled `libtensorflowlite_c.dylib` and `yamnet.tflite`.

## Engines (per-file `Engine` dropdown)

| Engine | Module | Cost | Network |
|--------|--------|------|---------|
| Whisper (local) | `transcriber.rs` | Free | Offline |
| Whisper + Sherpa | `sherpa.rs` (+ Whisper) | Free | Offline |
| AssemblyAI | `assemblyai.rs` | $0.17–$0.23/hr | Cloud |
| Deepgram | `deepgram.rs` | ~$0.26/hr | Cloud |

All diarization output uses the same `<basename>.diarized.{srt,txt,json}` naming and AssemblyAI-shape JSON, so the speaker-rename modal works uniformly across engines.

## Conventions

- HTTP calls use **`curl`** subprocess, not `reqwest`. Keeps the dep tree small and matches the pre-existing podcast download pattern.
- Any curl call carrying an API key goes through `curl_util::run_curl` — the Authorization header is piped via `curl -K -` stdin (never on argv, where `ps` exposes it), and an optional `CancellationToken` kills the curl child mid-transfer. Callers pass `--fail-with-body` themselves; the LLM chapter-correction call deliberately omits it to parse error-JSON bodies.
- Uploads use **`curl_util::run_curl_with_progress`** instead: same key handling, but curl's progress meter is left on and parsed from stderr (`parse_meter_line`, 12 columns, sizes in 1024-based k/M/G). `UploadMeter` in `commands.rs` turns that into `uploading 42 / 159 MB · 320 KB/s` and sizes the upload's share of the bar from the first speed reading against the expected server time, so a slow hotspot upload doesn't sit at 5%. Completion comes from the meter's `% Xferd` = 100, not from bytes, because the meter rounds sizes.
- Engine commands manage cancel tokens via `CancelTokenGuard::register` (drop-guard removes the map entry on every exit path) and temp uploads via `TempFileGuard`. Don't insert/remove `state.cancel_tokens` manually.
- Tauri events are the channel for backend → frontend progress: `transcription-progress`, `model-download-progress`, `podcast-download-progress`, `gap-progress`, `template-match-progress`, `sherpa-model-progress`. Reuse the existing channels rather than inventing new ones.
- Queue items have an `engine` field (`whisper` | `assemblyai` | `deepgram` | `sherpa`); `transcribeItem` dispatches on that.
- Podcast feed downloads are named `YYYY-MM-DD_[E###_]Title.ext` by `feedFilename()` in `main.ts` (pubDate leads so folders sort chronologically; `E###` only when the feed publishes `<itunes:episode>`). `feedLegacyFilename()` reproduces the older title-only, **untrimmed** naming and is checked as a fallback in the existence scan so pre-existing libraries aren't re-downloaded — don't "tidy" it, it has to match bytes already on disk.
- For prompts that need a return value (confirm dialogs), use `await ask(...)` from `@tauri-apps/plugin-dialog` — **not** `window.confirm()`. The native one doesn't reliably block under WKWebView.
- All cancellable jobs share a single `CancellationToken` map keyed by job id (`AppState.cancel_tokens`). New engines should plug into it.
- Concurrency is governed by a single `tokio::sync::Semaphore` shared across all engines.
- CSS class scheme for engine-aware UI dimming:
  - `.whisper-only` — controls Whisper *and* Whisper+Sherpa both use (Model, Threads). Dimmed only under `.engine-cloud`.
  - `.whisper-features` — controls only plain Whisper uses (Format, Per-word, all chapter detection). Dimmed under `.engine-cloud` AND `.engine-sherpa`.

## Gotchas

- **Accepted input extensions are duplicated in seven places.** `scan_directory` in `commands.rs`, and in `main.ts` the file-picker filter, `DROP_EXTENSIONS`, the podcast enclosure regex in `feedFilename()`, the template-browse picker, and the four "find the sibling audio file for this stem" lists (CUE convert, CUE→audio resolve, chapter snap, chapter embed). Adding a format means touching all of them. `.qta` (added 2026-12-22) is in all of them except the podcast regex and the template picker, since neither will ever see a Voice Memos file; `.caf` (Messages voice messages, added 2026-12-27) follows the same pattern. `feedLegacyFilename()`'s regex is deliberately *not* one of them — see the podcast-feed note below.

- **Whisper model download progress** depends on a hardcoded `expected_sizes` HashMap in `download_model`. If you add a new model, also add its byte count there or progress goes wonky (e.g. "940 / 477 MB").
- **HuggingFace LFS downloads can stall** mid-stream (signed-URL expiry, CDN timeouts). curl args include `--retry 5 --retry-all-errors --speed-limit 10000 --speed-time 30 -C -` for resilience. Partial files are kept (not deleted) on failure so the next attempt resumes.
- **Distil model URLs are not on the ggerganov/whisper.cpp repo** — they live on the `distil-whisper` org with quirky filenames (e.g. `ggml-medium-32-2.en.bin` for distil-medium). `WhisperModel::url()` is per-variant.
- **Sherpa-onnx requires 16 kHz mono f32 PCM exactly**. Reuse `transcriber::audio_to_pcm` (Rubato sinc resample) rather than rolling new decode.
- **`tauri build` will fail** with a confusing error if invoked from anywhere other than the project root. Always `cd /Users/joseph/Claude_Code/murmur` first.
- **AssemblyAI submit body** uses the **plural** `speech_models` array for priority routing, not the deprecated `speech_model` singular.
- **Cloud cost rates are hardcoded in two places** — the `CLOUD_RATES` table in `src/main.ts` (drives the per-job "Done" cost badge) and the dropdown labels + About-modal pricing table in `index.html`. A pricing change must update both. All-in rates fold in the always-on diarization add-on: AAI Pro $0.23/hr, AAI U2 $0.17/hr, Deepgram Nova-3 ~$0.26/hr. The badge estimates from the API-billed `duration_secs` (the trimmed length when AAI silence-trim is on); AAI "auto" is priced at the Pro rate so it never understates.
- **Cloud uploads go as 16 kHz mono 16-bit FLAC**, never WAV: lossless, about 60% of the WAV bytes. `silence_trim::write_flac_16bit_mono_16k` (pure-Rust `flacenc`, ~0.7 s for 2 h) is used for silence-trimmed uploads, video, and lossless originals (`wav`/`aif`/`aiff`/`flac`, via `upload_transcode_label`); `.qta` (Voice Memos "QuickTime Audio") is extracted too, because next to its stereo AAC track it carries a 4-channel Apple spatial-audio (APAC) track at twice the bitrate that nothing here can decode: a 64-min memo is 268 MB as-is, 48 MB as FLAC. Symphonia picks the AAC track because it takes the first non-null codec. Other lossy originals (mp3, m4a, opus) go up untouched since they're usually smaller (FLAC is ~70 MB/hr, so an MP3 above ~160 kbps is actually bigger; not handled). flacenc records the short last block as STREAMINFO's min block size, which makes Symphonia refuse the file and libFLAC warn; the writer restates min = max. `flac_roundtrip` (`#[ignore]`, `MURMUR_FLAC_CHECK=/path/audio`) checks the samples come back bit-exact.
- **Podcast feeds lie about content type.** Supercast served a 1080p H.264 MP4 as `type="audio/mpeg"` with a `.mp3` URL, so neither the enclosure MIME type nor the URL extension is trustworthy. `sniff_extension`/`fix_extension` in `commands.rs` read the first 12 bytes after download and correct the extension (`ftyp` → mp4/m4a/mov by brand, plus `fLaC`/`OggS`/`RIFF`); mp3/aac/opus have no checked magic so they're left alone. This means `download_podcast_episode` can return a **different path than it was given** — callers must use the return value, not the requested path.
- **Symphonia has no Opus decoder.** Messages `.caf` voice messages and `.opus`/Ogg Opus files therefore go through `SystemDecoded` in `transcriber.rs`: `audio_to_pcm_with_progress` checks whether Symphonia can open the file and, if not, has macOS's `/usr/bin/afconvert` write a temporary 16 kHz WAV and decodes that. `get_duration` falls back to `afinfo` the same way. `.caf` is always sent to the cloud engines as FLAC. `.wma` is in the accept lists but neither Symphonia nor `afconvert` can decode it, so every local engine fails on it (checked 2026-12-27).
- **YAMNet model load** is via `libloading` FFI to `libtensorflowlite_c.dylib`, not native bindings. There used to be an `ort`/ONNX implementation; that was removed.
- **m4b files carry their own chapters, and they beat anything we can detect.** `mp4_chapters.rs` reads them; symphonia's isomp4 demuxer ignores chapters entirely, so it is a hand-rolled box walk. Two schemes exist and both are handled: the **QuickTime chapter track** (the audio trak's `tref/chap` names a text track whose samples are the titles, timed by that track's `stts`) and the Nero **`chpl`** box in `moov/udta`. Audible/Libation `.m4b` files use the chapter track; ffmpeg writes both. The chapter track wins when both are present. Parse failures return an empty list, never an error — a file without chapters is normal.
- **Embedded chapters bypass LLM chapter detection.** `runChapterDetection` in `main.ts` calls `read_embedded_chapters` first; if the file has any, it writes `<stem>_chapters_embedded.{txt,json}` plus the usual .cue/FLAC-embed and returns without touching OpenRouter. The API-key check now sits *after* that probe, so chaptered m4b files need no key at all. Note `embed_chapters_in_flac` is still FLAC-only, so for an .m4b the sidecar and .cue are written but nothing is embedded back into the audio — writing MP4 `chpl`/`chap` is not implemented.
- **The plain-text transcript is chaptered when the source has chapters.** `transcriber::to_chaptered_text` interleaves `=== Title [HH:MM:SS] ===` headings into the `.txt` output for the Whisper and Parakeet jobs. Chapters starting past `duration_secs` are dropped — a trimmed file whose chapter list was copied wholesale would otherwise end in a run of empty headings. The `.srt`/`.vtt`/`.json` outputs and the cloud engines' `.diarized.txt` are untouched.
- **Decoding resamples as it goes.** `audio_to_pcm_with_progress` feeds each decoded packet straight into a chunked rubato resampler (`RESAMPLE_CHUNK` input frames) instead of buffering the whole file at its source rate. The old one-shot call held ~4.8 GB for a 7.6-hour book, reported no progress, and couldn't be interrupted. Reusing one resampler across chunks preserves its sinc delay line, so output is continuous; the final `process_partial` emits a whole padded chunk, so the result is truncated back to `decoded_frames * ratio` or the file reads ~0.25 s long. Verified sample-equivalent to the one-shot version (104 dB error SNR; bit-identical on the 16 kHz passthrough path).
- **Decode progress is a real stage.** It reports through `transcriber::StageProgress` (`FnMut(f32, &str)`), because a multi-hour audiobook spends minutes decoding before the ASR emits anything and the UI used to sit at 0% looking hung. `audio_to_pcm` is still there as a no-progress wrapper for the callers that don't need it.
- **The progress split is measured, not assumed.** `Pacer` in `commands.rs` weighs timed decode cost against how fast the model transcribed last time, reads/writes `<data_dir>/engine_speeds.json` (audio seconds per wall-clock second, blended 60/40 so one throttled run doesn't swing it), and falls back to `DEFAULT_DECODE_SHARE` only on a model's first run. The bar is clamped monotonic — a refining estimate that walked backwards reads as lost ground. Two separate thresholds: the realtime multiplier shown in the UI needs a 0.5–1 s sample so it doesn't flicker, the split needs only 0.05 s, because a short file's whole decode can be over before the display threshold is met. `TranscriptionProgress` carries `speed` for the UI's `12×` badge. All four local engines share `local_progress_sink`; Parakeet+Sherpa passes one sink to both `audio_to_pcm_with_progress` and `transcribe_pcm` so a single `Pacer` spans both stages.
- **Transcription runs in bounded 5-minute chunks, and that is load-bearing.** whisper.cpp's decoder can collapse into a repetition loop — one phrase emitted over and over — and then never recover for the rest of the run; it repeats to end-of-file rather than resuming. On a 98-minute recording this silently cost the last 12 minutes. Crucially the output *looks* fine: segment timestamps still span the whole file, so only the text is dead. `transcribe_inner` therefore splits the PCM at `CHUNK_SECS` (300 s), gives each chunk a **fresh `whisper_state`**, and cuts at the quietest 400 ms within ±20 s of each boundary so edges don't land mid-word. A chunk that still loops is retried with a *perturbation* — beam search, then a 0.125 s offset — because the collapse is chaotically input-sensitive (the same audio decoded by ffmpeg instead of ours, spectrally identical below 7 kHz, came back clean). Chunking is not a speed tax: the 98-minute file ran 696 s chunked vs 742 s unchunked, since short runs don't burn time on failed fallback temperatures.

- **Do not swap the Whisper decoder strategy to "fix" repetition.** Measured on the same 98-minute file: greedy lost 12 minutes, `BeamSearch { beam_size: 5 }` lost 45. Beam looked like the fix on a 17-minute excerpt of that audio and was four times worse at full length, so never conclude this from a short clip. `best_of: 1` → `5` alone changed nothing. `repetition_loop_ranges` is the detector and last-resort trim; it matches whole *blocks* of up to 8 segments because `set_max_len(20)` splits one repeated phrase across several. When a chunk can't be recovered, `TranscriptionResult.repetition_warning` is set and the queue shows a red `Incomplete` badge — that badge is the only signal a transcript is missing audio.

- **Two `#[ignore]`d harnesses in `transcriber.rs` reproduce this**, with paths from the environment so no personal file path is committed:
  ```bash
  cd src-tauri
  MURMUR_LOOP_CHECK=/path/audio.m4a cargo test --release long_file   -- --ignored --nocapture
  MURMUR_DUMP_SRC=in.m4a MURMUR_DUMP_OUT=out.wav MURMUR_DUMP_FROM=4900 \
                                    cargo test --release decode_dump -- --ignored --nocapture
  ```
  `long_file` asserts on `repetition_warning.is_none()`, **not** on coverage — an earlier timestamp-based assert reported "100% coverage" on a transcript missing 12 minutes.

- **Testing chapter code with ffmpeg needs `-map_chapters`, not `-map_metadata`.** With only `-map_metadata` the output silently inherits the *source's* full chapter list, times and all, which looks like a parser bug.

## Test files

`/Users/joseph/Claude_Code/audiobooks/disney story time/PT *.flac` — the original use case.

## Workflow

User-driven. Don't push, tag, or release without explicit confirmation. Build commands are safe to run; `git push origin <branch>` and `git tag` are not.

When adding new engines, follow the AssemblyAI/Deepgram pattern: own module, own command, output to `.diarized.{srt,txt,json}` in AssemblyAI-shape JSON, register in `lib.rs`, add to the engine dropdown and `transcribeItem` dispatch in `main.ts`. The speaker-rename modal will work without modification.
