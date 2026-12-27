use crate::assemblyai;
use crate::deepgram;
use crate::flac_utils;
use crate::parakeet;
use crate::sherpa;
use crate::mp4_chapters;
use crate::silence_trim;
use crate::transcriber::{
    self, TranscriptionProgress, TranscriptionResult, WhisperModel,
};
use crate::gap_detection;
use crate::template;
use crate::yamnet;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tauri::{Emitter, State, Window};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

pub struct CachedTrim {
    pub temp_audio: PathBuf,
    pub map: Vec<silence_trim::SegmentMap>,
    pub original_duration: f64,
    pub trimmed_duration: f64,
}

pub struct AppState {
    pub semaphore: Arc<Mutex<Arc<Semaphore>>>,
    pub cancel_tokens: Arc<Mutex<HashMap<String, CancellationToken>>>,
    pub trim_cache: Arc<Mutex<HashMap<String, CachedTrim>>>,
}

impl AppState {
    pub fn new(permits: usize) -> Self {
        Self {
            semaphore: Arc::new(Mutex::new(Arc::new(Semaphore::new(permits)))),
            cancel_tokens: Arc::new(Mutex::new(HashMap::new())),
            trim_cache: Arc::new(Mutex::new(HashMap::new())),
        }
    }
}

/// Removes a job's entry from `cancel_tokens` on drop, so every exit path —
/// including `?` early returns — cleans up without a manual `.remove()`.
struct CancelTokenGuard {
    id: String,
    tokens: Arc<Mutex<HashMap<String, CancellationToken>>>,
}

impl CancelTokenGuard {
    fn register(state: &AppState, id: &str) -> (CancellationToken, Self) {
        let token = CancellationToken::new();
        state
            .cancel_tokens
            .lock()
            .unwrap()
            .insert(id.to_string(), token.clone());
        (
            token,
            Self {
                id: id.to_string(),
                tokens: state.cancel_tokens.clone(),
            },
        )
    }
}

impl Drop for CancelTokenGuard {
    fn drop(&mut self) {
        self.tokens.lock().unwrap().remove(&self.id);
    }
}

/// Deletes the wrapped temp file on drop, covering error paths too.
struct TempFileGuard(Option<PathBuf>);

impl TempFileGuard {
    fn remove_now(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        self.remove_now();
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    pub display_name: String,
    pub downloaded: bool,
    pub filename: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRequest {
    pub id: String,
    pub path: String,
    pub model: String,
    pub output_format: String,
    pub output_dir: Option<String>,
    pub threads: Option<i32>,
    #[serde(default)]
    pub per_word: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub gpu_cores: Option<u32>,
    /// Logical CPU cores (Apple Silicon has no SMT, so this is the physical
    /// P+E core count). Used to size the Threads dropdown for CPU-bound engines.
    pub cpu_cores: u32,
    pub metal_supported: bool,
    pub using_metal: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChapterRequest {
    pub transcript: String,
    pub api_key: String,
    pub model: String,
    pub base_url: String,
    pub prompt: String,
    pub transcript_path: Option<String>,
    #[serde(default)]
    pub raw_mode: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chapter {
    pub title: String,
    pub start_time: String,
    pub start_secs: f64,
}

fn parse_model(name: &str) -> WhisperModel {
    match name {
        "tiny" => WhisperModel::Tiny,
        "base" => WhisperModel::Base,
        "small" => WhisperModel::Small,
        "small-q5_1" => WhisperModel::SmallQ5_1,
        "small-q8_0" => WhisperModel::SmallQ8_0,
        "medium" => WhisperModel::Medium,
        "large-v3" => WhisperModel::LargeV3,
        "distil-small-en" => WhisperModel::DistilSmallEn,
        "distil-medium-en" => WhisperModel::DistilMediumEn,
        "distil-large-v3" => WhisperModel::DistilLargeV3,
        _ => WhisperModel::LargeV3Turbo,
    }
}

#[tauri::command]
pub fn list_models() -> Vec<ModelInfo> {
    let models = vec![
        WhisperModel::Tiny,
        WhisperModel::Base,
        WhisperModel::Small,
        WhisperModel::SmallQ5_1,
        WhisperModel::SmallQ8_0,
        WhisperModel::Medium,
        WhisperModel::LargeV3,
        WhisperModel::LargeV3Turbo,
        WhisperModel::DistilSmallEn,
        WhisperModel::DistilMediumEn,
        WhisperModel::DistilLargeV3,
    ];

    models
        .into_iter()
        .map(|m| {
            let path = transcriber::model_path(&m);
            let size_bytes = std::fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0);
            ModelInfo {
                name: format!("{:?}", m)
                    .to_lowercase()
                    .replace("smallq5_1", "small-q5_1")
                    .replace("smallq8_0", "small-q8_0")
                    .replace("distilmediumen", "distil-medium-en")
                    .replace("distilsmallen", "distil-small-en")
                    .replace("distillargev3", "distil-large-v3")
                    .replace("largev3turbo", "large-v3-turbo")
                    .replace("largev3", "large-v3"),
                display_name: m.display_name().to_string(),
                downloaded: transcriber::is_model_downloaded(&m),
                filename: m.filename().to_string(),
                size_bytes,
            }
        })
        .collect()
}

#[tauri::command]
pub fn is_model_ready(name: String) -> bool {
    let model = parse_model(&name);
    transcriber::is_model_downloaded(&model)
}

#[tauri::command]
pub async fn download_model(name: String, window: Window) -> Result<String, String> {
    let model = parse_model(&name);
    let url = model.url();
    let path = transcriber::model_path(&model);

    if path.exists() {
        return Ok("Already downloaded".to_string());
    }

    let tmp_path = path.with_extension("downloading");

    window
        .emit(
            "model-download-progress",
            serde_json::json!({"model": name, "progress": 0.0, "status": "downloading"}),
        )
        .ok();

    let mut child = tokio::process::Command::new("curl")
        .args([
            "-L",
            "-o", tmp_path.to_str().unwrap(),
            "--progress-bar",
            "--write-out", "%{size_download}",
            // Resume partial downloads from a previous failed attempt.
            "-C", "-",
            // Retry on errors including mid-download failures, up to 5 times.
            "--retry", "5",
            "--retry-delay", "2",
            "--retry-all-errors",
            // Detect stalled connections (e.g. HF LFS signed-URL expiry).
            // If transfer speed stays below 10 KB/s for 30 s, abort and retry.
            "--speed-limit", "10000",
            "--speed-time", "30",
            "--connect-timeout", "30",
            &url,
        ])
        .stderr(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to start download: {}", e))?;

    let win = window.clone();
    let model_name = name.clone();
    let tmp_path_clone = tmp_path.clone();
    let expected_sizes: HashMap<&str, u64> = [
        ("tiny", 77_700_000),
        ("base", 147_900_000),
        ("small", 487_600_000),
        ("small-q5_1", 190_085_487),
        ("small-q8_0", 264_464_607),
        ("medium", 1_533_700_000),
        ("large-v3", 3_094_400_000),
        ("large-v3-turbo", 1_627_800_000),
        ("distil-small-en", 336_191_657),
        ("distil-medium-en", 794_018_180),
        ("distil-large-v3", 1_519_521_155),
    ]
    .into();
    let expected = *expected_sizes.get(name.as_str()).unwrap_or(&500_000_000);

    let monitor = tokio::spawn(async move {
        loop {
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            if let Ok(meta) = tokio::fs::metadata(&tmp_path_clone).await {
                let progress = (meta.len() as f64 / expected as f64).min(0.99);
                let downloaded_mb = meta.len() as f64 / 1_048_576.0;
                let total_mb = expected as f64 / 1_048_576.0;
                win.emit(
                    "model-download-progress",
                    serde_json::json!({
                        "model": model_name,
                        "progress": progress,
                        "status": "downloading",
                        "downloaded_mb": downloaded_mb,
                        "total_mb": total_mb,
                    }),
                )
                .ok();
            }
        }
    });

    let status = child
        .wait()
        .await
        .map_err(|e| format!("Download failed: {}", e))?;

    monitor.abort();

    if !status.success() {
        // Keep the partial tmp file in place so the next attempt can resume
        // from where this one left off via `curl -C -`.
        return Err(format!(
            "Download failed (curl exit {:?}). Click Retry to resume from the partial file.",
            status.code()
        ));
    }

    tokio::fs::rename(&tmp_path, &path)
        .await
        .map_err(|e| format!("Failed to finalize download: {}", e))?;

    window
        .emit(
            "model-download-progress",
            serde_json::json!({"model": name, "progress": 1.0, "status": "complete"}),
        )
        .ok();

    Ok("Downloaded".to_string())
}

#[tauri::command]
/// Tag an audio file's year field with a date string (YYYY-MM-DD)
fn tag_audio_date(path: &std::path::Path, date: &str) {
    use lofty::prelude::*;
    let Ok(mut tagged_file) = lofty::read_from_path(path) else { return };
    let tag = match tagged_file.primary_tag_mut() {
        Some(t) => t,
        None => {
            let tag_type = tagged_file.primary_tag_type();
            tagged_file.insert_tag(lofty::tag::Tag::new(tag_type));
            tagged_file.primary_tag_mut().unwrap()
        }
    };
    // Set the year key (TYER for ID3v2.3, TDRC for ID3v2.4, etc.)
    tag.insert_text(lofty::tag::ItemKey::Year, date.to_string());
    // Also set recording date for ID3v2.4 compatibility
    tag.insert_text(lofty::tag::ItemKey::RecordingDate, date.to_string());
    tagged_file.save_to_path(path, lofty::config::WriteOptions::default()).ok();
}

/// Check if an audio file already has a year/date tag
fn has_date_tag(path: &std::path::Path) -> bool {
    use lofty::prelude::*;
    let Ok(tagged_file) = lofty::read_from_path(path) else { return false };
    tagged_file.primary_tag()
        .and_then(|t| t.get_string(lofty::tag::ItemKey::Year).map(|s| !s.is_empty()))
        .unwrap_or(false)
}

/// Sniff a downloaded file's container and return a corrected extension when
/// the feed lied about it. Supercast and friends will happily serve a 1080p
/// MP4 as `audio/mpeg` with a `.mp3` URL; keeping the wrong extension confuses
/// both Finder and our own decode path.
fn sniff_extension(path: &std::path::Path) -> Option<&'static str> {
    use std::io::Read;
    let mut head = [0u8; 12];
    std::fs::File::open(path).ok()?.read_exact(&mut head).ok()?;

    // ISO-BMFF: 4-byte box size, then "ftyp", then the major brand.
    if &head[4..8] == b"ftyp" {
        return Some(match &head[8..12] {
            b"M4A " => ".m4a",
            b"M4B " => ".m4b",
            b"qt  " => ".mov",
            _ => ".mp4",
        });
    }
    if &head[0..4] == b"fLaC" {
        return Some(".flac");
    }
    if &head[0..4] == b"OggS" {
        return Some(".ogg");
    }
    if &head[0..4] == b"RIFF" {
        return Some(".wav");
    }
    None
}

/// If the bytes on disk disagree with the extension we were told to use, move
/// the file to the correct extension and return the new path.
fn fix_extension(path: PathBuf) -> PathBuf {
    let Some(sniffed) = sniff_extension(&path) else { return path };
    let current = path
        .extension()
        .map(|e| format!(".{}", e.to_string_lossy().to_lowercase()));
    // mp3/aac/opus have no reliable magic we check for, so `sniff_extension`
    // returning None leaves those alone. Only act on a definite mismatch.
    if current.as_deref() == Some(sniffed) {
        return path;
    }
    // .m4a and .mp4 are the same container; don't churn an already-sensible name.
    if matches!(current.as_deref(), Some(".m4a") | Some(".m4b") | Some(".mp4") | Some(".mov"))
        && matches!(sniffed, ".mp4" | ".m4a" | ".m4b" | ".mov")
    {
        return path;
    }
    let corrected = path.with_extension(sniffed.trim_start_matches('.'));
    if corrected.exists() {
        return path;
    }
    match std::fs::rename(&path, &corrected) {
        Ok(()) => corrected,
        Err(_) => path,
    }
}

#[tauri::command]
pub async fn download_podcast_episode(
    url: String,
    output_path: String,
    episode_id: String,
    comment: Option<String>,
    window: Window,
) -> Result<String, String> {
    let path = PathBuf::from(&output_path);

    // File already exists — just tag if needed and return
    if path.exists() {
        let mut tagged = false;
        if let Some(ref c) = comment {
            if !c.is_empty() && !has_date_tag(&path) {
                tag_audio_date(&path, c);
                tagged = true;
            }
        }
        window.emit("podcast-download-progress", serde_json::json!({
            "episode_id": episode_id, "progress": 1.0, "status": "complete"
        })).ok();
        return Ok(if tagged { format!("exists_tagged:{}", output_path) } else { format!("exists:{}", output_path) });
    }

    let tmp_path = path.with_extension("downloading");

    window.emit("podcast-download-progress", serde_json::json!({
        "episode_id": episode_id, "progress": 0.0, "status": "downloading"
    })).ok();

    // Get content-length with a HEAD request
    let head_output = tokio::process::Command::new("curl")
        .args(["-sI", "-L", &url])
        .output()
        .await
        .ok();
    let expected_size: u64 = head_output
        .and_then(|o| {
            let headers = String::from_utf8_lossy(&o.stdout).to_lowercase();
            headers.lines()
                .find(|l| l.starts_with("content-length:"))
                .and_then(|l| l.split(':').nth(1)?.trim().parse().ok())
        })
        .unwrap_or(50_000_000);

    let mut child = tokio::process::Command::new("curl")
        .args(["-L", "-o", tmp_path.to_str().unwrap(), "-s", &url])
        .spawn()
        .map_err(|e| format!("Failed to start download: {}", e))?;

    let win = window.clone();
    let eid = episode_id.clone();
    let tmp_clone = tmp_path.clone();
    let monitor = tokio::spawn(async move {
        loop {
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            if let Ok(meta) = tokio::fs::metadata(&tmp_clone).await {
                let progress = (meta.len() as f64 / expected_size as f64).min(0.99);
                let downloaded_mb = meta.len() as f64 / 1_048_576.0;
                let total_mb = expected_size as f64 / 1_048_576.0;
                win.emit("podcast-download-progress", serde_json::json!({
                    "episode_id": eid,
                    "progress": progress,
                    "status": "downloading",
                    "downloaded_mb": downloaded_mb,
                    "total_mb": total_mb,
                })).ok();
            }
        }
    });

    let status = child.wait().await.map_err(|e| format!("Download failed: {}", e))?;
    monitor.abort();

    if !status.success() {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        return Err("Download failed".to_string());
    }

    tokio::fs::rename(&tmp_path, &path)
        .await
        .map_err(|e| format!("Failed to finalize download: {}", e))?;

    // The feed's MIME type and URL extension can both be wrong — trust the bytes.
    let path = fix_extension(path);

    // Tag with comment after download
    if let Some(ref c) = comment {
        if !c.is_empty() {
            tag_audio_date(&path, c);
        }
    }

    window.emit("podcast-download-progress", serde_json::json!({
        "episode_id": episode_id, "progress": 1.0, "status": "complete"
    })).ok();

    Ok(path.to_string_lossy().to_string())
}

#[tauri::command]
pub fn get_models_dir() -> String {
    transcriber::models_dir().to_string_lossy().to_string()
}

#[tauri::command]
pub fn get_gpu_info() -> GpuInfo {
    let output = std::process::Command::new("system_profiler")
        .args(["SPDisplaysDataType", "-json"])
        .output();

    let mut name = "Unknown".to_string();
    let mut gpu_cores = None;

    if let Ok(output) = output {
        if let Ok(json) = serde_json::from_slice::<serde_json::Value>(&output.stdout) {
            if let Some(displays) = json["SPDisplaysDataType"].as_array() {
                if let Some(gpu) = displays.first() {
                    if let Some(n) = gpu["sppci_model"].as_str() {
                        name = n.to_string();
                    }
                    if let Some(cores) = gpu["sppci_cores"].as_str() {
                        gpu_cores = cores.parse().ok();
                    }
                }
            }
        }
    }

    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(8);

    GpuInfo {
        name,
        gpu_cores,
        cpu_cores,
        metal_supported: true,
        using_metal: true,
    }
}

#[tauri::command]
pub fn set_concurrency(permits: usize, state: State<'_, AppState>) {
    let new_sem = Arc::new(Semaphore::new(permits));
    let mut sem = state.semaphore.lock().unwrap();
    *sem = new_sem;
}

#[tauri::command]
pub fn cancel_job(job_id: String, state: State<'_, AppState>) {
    let tokens = state.cancel_tokens.lock().unwrap();
    if let Some(token) = tokens.get(&job_id) {
        token.cancel();
    }
}

#[tauri::command]
pub async fn transcribe_file(
    job: JobRequest,
    window: Window,
    state: State<'_, AppState>,
) -> Result<TranscriptionResult, String> {
    let model = parse_model(&job.model);

    if !transcriber::is_model_downloaded(&model) {
        return Err(format!(
            "Model '{}' is not downloaded. Please download it from the Models manager first.",
            job.model
        ));
    }

    let (cancel_token, _token_guard) = CancelTokenGuard::register(&state, &job.id);

    let sem = state.semaphore.lock().unwrap().clone();
    let _permit = sem
        .acquire_owned()
        .await
        .map_err(|e| format!("Queue error: {}", e))?;

    // Check if cancelled while waiting
    if cancel_token.is_cancelled() {
        return Err("Cancelled".to_string());
    }

    let audio_path = PathBuf::from(&job.path);
    let job_id = job.id.clone();
    let file_name = audio_path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    let threads = job.threads.unwrap_or(8);

    window
        .emit(
            "transcription-progress",
            TranscriptionProgress {
                job_id: job_id.clone(),
                file: file_name.clone(),
                progress: 0.0,
                status: "loading_model".to_string(),
                speed: None,
            },
        )
        .ok();

    let win = window.clone();
    let jid = job_id.clone();
    let fname = file_name.clone();
    let ct = cancel_token.clone();
    // Container metadata only -- cheap, and it lets the progress bar talk in
    // realtime multiples instead of bare percentages.
    let audio_secs = transcriber::get_duration(&audio_path).unwrap_or(0.0);
    let model_key = job.model.clone();
    let observed: Arc<Mutex<Option<f64>>> = Arc::new(Mutex::new(None));
    let observed_out = observed.clone();

    let result = tokio::task::spawn_blocking(move || {
        let transcriber = transcriber::Transcriber::new(&model, threads)?;

        let progress_cb = local_progress_sink(
            win.clone(), jid.clone(), fname.clone(), ct.clone(),
            model_key.clone(), audio_secs, (0.0, 1.0), observed.clone(),
        );

        if job.per_word {
            transcriber.transcribe_per_word(&audio_path, Some(progress_cb))
        } else {
            transcriber.transcribe(&audio_path, Some(progress_cb))
        }
    })
    .await
    .map_err(|e| format!("Task error: {}", e))??;

    // Check if cancelled during transcription
    if cancel_token.is_cancelled() {
        return Err("Cancelled".to_string());
    }

    // Remember how fast this model ran so the next job can weight its progress
    // bar by measurement rather than the first-run constant.
    if let Some(speed) = *observed_out.lock().unwrap() {
        record_speed(&job.model, speed);
    }

    // Save output
    let output_dir = job
        .output_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(&job.path).parent().unwrap().to_path_buf());

    let stem = PathBuf::from(&job.path)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();

    let formats: Vec<&str> = if job.output_format == "all" {
        vec!["txt", "srt", "vtt", "json"]
    } else {
        job.output_format.split(',').map(|s| s.trim()).collect()
    };

    // An .m4b audiobook states its own chapters; interleaving them into the
    // plain-text transcript costs nothing and makes a multi-hour book readable.
    let embedded_chapters: Vec<(String, f64)> = mp4_chapters::read_chapters(std::path::Path::new(&job.path))
        .into_iter()
        .map(|c| (c.title, c.start_secs))
        .collect();

    for fmt in &formats {
        let ext = *fmt;
        let out_path = output_dir.join(format!("{}_transcription_{}.{}", stem, job.model, ext));
        let content = match ext {
            "srt" => transcriber::to_srt(&result),
            "vtt" => transcriber::to_vtt(&result),
            "json" => serde_json::to_string_pretty(&result).unwrap_or_default(),
            _ => transcriber::to_chaptered_text(&result, &embedded_chapters),
        };
        std::fs::write(&out_path, content)
            .map_err(|e| format!("Failed to write {}: {}", out_path.display(), e))?;
    }

    window
        .emit(
            "transcription-progress",
            TranscriptionProgress {
                job_id: job_id.clone(),
                file: file_name,
                progress: 1.0,
                status: "complete".to_string(),
                speed: None,
            },
        )
        .ok();

    Ok(result)
}

/// Condense SRT content to just "[HH:MM:SS] text" lines to reduce token count
fn condense_srt(input: &str) -> String {
    let mut result = String::new();
    let lines: Vec<&str> = input.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i].trim();
        // Look for timestamp lines like "00:00:00,000 --> 00:00:05,000"
        if line.contains("-->") {
            let time = line.split("-->").next().unwrap_or("").trim();
            // Extract just HH:MM:SS from "HH:MM:SS,mmm"
            let time_short = time.split(',').next().unwrap_or(time).trim();
            // Collect text lines until empty line
            i += 1;
            let mut text = String::new();
            while i < lines.len() && !lines[i].trim().is_empty() {
                if !text.is_empty() { text.push(' '); }
                text.push_str(lines[i].trim());
                i += 1;
            }
            if !text.is_empty() {
                result.push_str(&format!("[{}] {}\n", time_short, text));
            }
        }
        i += 1;
    }
    if result.is_empty() {
        // Not SRT format, return as-is
        input.to_string()
    } else {
        result
    }
}

#[tauri::command]
pub async fn detect_chapters(req: ChapterRequest) -> Result<Vec<Chapter>, String> {
    // Check LLM cache
    let cache_path = req.transcript_path.as_ref().map(|p| {
        let path = PathBuf::from(p);
        let raw_stem = path.file_stem().unwrap_or_default().to_string_lossy().to_string();
        // Strip _transcription or _transcription_<model> suffix
        let stem = if let Some(idx) = raw_stem.find("_transcription") {
            raw_stem[..idx].to_string()
        } else {
            raw_stem
        };
        let dir = path.parent().unwrap_or(std::path::Path::new("."));
        let llm_short = req.model.split('/').last().unwrap_or(&req.model);
        let suffix = if req.raw_mode { "_llm_raw" } else { "_llm_chapters" };
        dir.join(format!("{}_{}{}.json", stem, llm_short, suffix))
    });

    if let Some(ref cp) = cache_path {
        if cp.exists() {
            if let Ok(data) = std::fs::read_to_string(cp) {
                if let Ok(chapters) = serde_json::from_str::<Vec<Chapter>>(&data) {
                    return Ok(chapters);
                }
            }
        }
    }

    // Condense SRT to reduce token usage
    let transcript = condense_srt(&req.transcript);

    let body = serde_json::json!({
        "model": req.model,
        "messages": [
            {
                "role": "system",
                "content": req.prompt
            },
            {
                "role": "user",
                "content": transcript
            }
        ],
        "temperature": 0.1,
        "max_tokens": 4096,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "chapters",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "chapters": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "title": { "type": "string" },
                                    "start_time": { "type": "string" },
                                    "start_secs": { "type": "number" }
                                },
                                "required": ["title", "start_time", "start_secs"],
                                "additionalProperties": false
                            }
                        }
                    },
                    "required": ["chapters"],
                    "additionalProperties": false
                }
            }
        }
    });

    // No --fail-with-body: HTTP error bodies are JSON we parse below for a
    // friendlier message via response["error"]["message"].
    let stdout = crate::curl_util::run_curl(
        &[
            "-X", "POST",
            &req.base_url,
            "-H", "Content-Type: application/json",
            "-H", "HTTP-Referer: https://github.com/jowtron/murmur",
            "-H", "X-Title: Murmur",
            "-d", &body.to_string(),
        ],
        &crate::curl_util::auth_header_config(&format!("Bearer {}", req.api_key)),
        None,
    )
    .await
    .map_err(|e| format!("Request failed: {}", e))?;

    let response: serde_json::Value = serde_json::from_slice(&stdout)
        .map_err(|e| format!("Failed to parse response: {}", e))?;

    let content = response["choices"][0]["message"]["content"]
        .as_str()
        .ok_or_else(|| {
            let err = response["error"]["message"]
                .as_str()
                .unwrap_or("Unknown API error");
            format!("API error: {}", err)
        })?;

    // Strip markdown code fences if present (e.g. ```json ... ```)
    let clean_content = content.trim();
    let clean_content = if clean_content.starts_with("```") {
        let inner = clean_content
            .strip_prefix("```json")
            .or_else(|| clean_content.strip_prefix("```"))
            .unwrap_or(clean_content);
        inner.strip_suffix("```").unwrap_or(inner).trim()
    } else {
        clean_content
    };

    let parsed: serde_json::Value =
        serde_json::from_str(clean_content).map_err(|e| format!("Failed to parse chapters: {}", e))?;

    let mut chapters: Vec<Chapter> = serde_json::from_value(parsed["chapters"].clone())
        .map_err(|e| format!("Failed to parse chapter list: {}", e))?;

    // LLMs often get start_secs wrong (e.g. "00:11:36" → 1136 instead of 696).
    // Always recompute start_secs from start_time which is usually correct.
    for ch in &mut chapters {
        let computed = parse_srt_time(&ch.start_time);
        if (computed - ch.start_secs).abs() > 1.0 {
            ch.start_secs = computed;
        }
    }

    let corrected_chapters = correct_chapter_timestamps(&chapters, &req.transcript);

    let final_chapters = if req.raw_mode {
        chapters.clone()
    } else {
        corrected_chapters.clone()
    };

    // Always save both raw and corrected caches
    if let Some(ref cp) = cache_path {
        // Save the main cache (whichever mode is active)
        if let Ok(json) = serde_json::to_string_pretty(&final_chapters) {
            std::fs::write(cp, json).ok();
        }

        // Always save raw LLM output with _llm_raw suffix
        let raw_path = if req.raw_mode {
            cp.clone()
        } else {
            cp.with_file_name(
                cp.file_name().unwrap().to_string_lossy()
                    .replace("_llm_chapters.", "_llm_raw."),
            )
        };
        if let Ok(json) = serde_json::to_string_pretty(&chapters) {
            std::fs::write(&raw_path, json).ok();
        }

        // Always save corrected with _llm_chapters suffix
        if req.raw_mode {
            let corrected_path = cp.with_file_name(
                cp.file_name().unwrap().to_string_lossy()
                    .replace("_llm_raw.", "_llm_chapters."),
            );
            if let Ok(json) = serde_json::to_string_pretty(&corrected_chapters) {
                std::fs::write(&corrected_path, json).ok();
            }
        }
    }

    Ok(final_chapters)
}

/// Internal: detect chapters and return (raw_llm, srt_corrected) pair
async fn detect_chapters_both(req: ChapterRequest) -> Result<(Vec<Chapter>, Vec<Chapter>), String> {
    // We always want both, so run with raw_mode=false to get correction
    let mut req_for_raw = req.clone();
    req_for_raw.raw_mode = true;
    let mut req_for_corrected = req;
    req_for_corrected.raw_mode = false;

    // Call detect_chapters for corrected (which also saves raw as side effect)
    let corrected = detect_chapters(req_for_corrected).await?;

    // Load raw from cache file
    let raw = if let Some(ref tp) = req_for_raw.transcript_path {
        let path = PathBuf::from(tp);
        let raw_stem = path.file_stem().unwrap_or_default().to_string_lossy().to_string();
        let stem = if let Some(idx) = raw_stem.find("_transcription") {
            raw_stem[..idx].to_string()
        } else {
            raw_stem
        };
        let dir = path.parent().unwrap_or(std::path::Path::new("."));
        let llm_short = req_for_raw.model.split('/').last().unwrap_or(&req_for_raw.model);
        let raw_path = dir.join(format!("{}_{}_llm_raw.json", stem, llm_short));
        if raw_path.exists() {
            std::fs::read_to_string(&raw_path)
                .ok()
                .and_then(|d| serde_json::from_str::<Vec<Chapter>>(&d).ok())
                .unwrap_or_else(|| corrected.clone())
        } else {
            corrected.clone()
        }
    } else {
        corrected.clone()
    };

    Ok((raw, corrected))
}

/// Search the original SRT transcript for each chapter title and use
/// the transcript's own timestamp instead of the LLM's (often inaccurate) one.
fn correct_chapter_timestamps(chapters: &[Chapter], transcript: &str) -> Vec<Chapter> {
    // Parse SRT into (start_secs, text) entries
    let entries = parse_srt_entries(transcript);
    if entries.is_empty() {
        return chapters.to_vec();
    }

    const ANCHOR_WINDOW: f64 = 60.0; // search ±60s around the LLM's time
    let result: Vec<Chapter> = chapters.iter().enumerate().map(|(idx, ch)| {
        if idx == 0 {
            return Chapter {
                title: ch.title.clone(),
                start_time: "00:00:00".to_string(),
                start_secs: 0.0,
            };
        }

        let title_lower = ch.title.to_lowercase();
        let title_words: Vec<&str> = title_lower.split_whitespace()
            .filter(|w| w.len() > 2)
            .collect();

        // Search only within ±ANCHOR_WINDOW of the LLM's claimed time
        let anchor = ch.start_secs;
        let lo = (anchor - ANCHOR_WINDOW).max(0.0);
        let hi = anchor + ANCHOR_WINDOW;
        let candidates: Vec<&(f64, String)> = entries.iter()
            .filter(|(s, _)| *s >= lo && *s <= hi)
            .collect();

        // Try progressively shorter n-word phrases, longest first; pick the match
        // closest to the anchor time
        let mut found: Option<f64> = None;
        if title_words.len() >= 1 {
            'outer: for n in (1..=title_words.len()).rev() {
                let mut best: Option<f64> = None;
                let mut best_dist = f64::MAX;
                for start in 0..=(title_words.len() - n) {
                    let phrase = title_words[start..start + n].join(" ");
                    if phrase.len() < 5 { continue; }
                    for (s, text) in candidates.iter() {
                        if text.to_lowercase().contains(&phrase) {
                            let dist = (*s - anchor).abs();
                            if dist < best_dist {
                                best_dist = dist;
                                best = Some(*s);
                            }
                        }
                    }
                }
                if best.is_some() { found = best; break 'outer; }
            }
        }

        // If no match in window, keep LLM's time
        let secs = found.unwrap_or(ch.start_secs);
        let h = (secs / 3600.0) as u32;
        let m = ((secs % 3600.0) / 60.0) as u32;
        let s = (secs % 60.0) as u32;
        Chapter {
            title: ch.title.clone(),
            start_time: format!("{:02}:{:02}:{:02}", h, m, s),
            start_secs: secs,
        }
    }).collect();
    result
}

/// Parse SRT format into (start_seconds, text) pairs
fn parse_srt_entries(input: &str) -> Vec<(f64, String)> {
    let mut entries = Vec::new();
    let lines: Vec<&str> = input.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i].trim();
        if line.contains("-->") {
            let time_str = line.split("-->").next().unwrap_or("").trim();
            let secs = parse_srt_time(time_str);
            i += 1;
            let mut text = String::new();
            while i < lines.len() && !lines[i].trim().is_empty() {
                if !text.is_empty() { text.push(' '); }
                text.push_str(lines[i].trim());
                i += 1;
            }
            if !text.is_empty() {
                entries.push((secs, text));
            }
        }
        i += 1;
    }
    entries
}

/// Parse "HH:MM:SS,mmm" or "HH:MM:SS.mmm" to seconds
fn parse_srt_time(s: &str) -> f64 {
    let s = s.replace(',', ".");
    let parts: Vec<&str> = s.split(':').collect();
    if parts.len() == 3 {
        let h: f64 = parts[0].parse().unwrap_or(0.0);
        let m: f64 = parts[1].parse().unwrap_or(0.0);
        let sec: f64 = parts[2].parse().unwrap_or(0.0);
        h * 3600.0 + m * 60.0 + sec
    } else {
        0.0
    }
}

/// Video containers symphonia can demux (audio track only). Cloud engines
/// must never be sent these raw — extract the audio first to avoid uploading
/// the video stream.
const VIDEO_EXTENSIONS: [&str; 3] = ["mp4", "m4v", "mov"];

fn is_video_file(path: &Path) -> bool {
    path.extension()
        .map(|e| VIDEO_EXTENSIONS.contains(&e.to_string_lossy().to_lowercase().as_str()))
        .unwrap_or(false)
}

/// Whether a cloud upload should go up as a re-encoded 16 kHz mono FLAC rather
/// than the original file, and the stage label to show while that happens.
/// Video containers always (never upload the picture). Uncompressed and
/// lossless audio too: the services work at 16 kHz mono, so a 44.1 kHz stereo
/// WAV or FLAC would send several times the bytes for nothing. Lossy formats
/// (mp3, m4a, opus...) are already smaller than a 16 kHz FLAC and go as-is.
///
/// `.qta` (Voice Memos "QuickTime Audio") is the exception among lossy files:
/// it carries a stereo AAC track *plus* a 4-channel Apple spatial-audio (APAC)
/// track at roughly twice the bitrate, so the original is ~3.5× the size of a
/// 16 kHz FLAC. Symphonia decodes the AAC track (first non-null codec) and
/// skips APAC, so extracting is both smaller and the only thing that works.
///
/// `.caf` (Messages voice messages, usually Opus) goes as FLAC too: an Apple
/// container holding any codec, so we don't rely on the services reading it.
fn upload_transcode_label(path: &Path) -> Option<&'static str> {
    if is_video_file(path) {
        return Some("extracting audio");
    }
    let ext = path.extension()?.to_string_lossy().to_lowercase();
    match ext.as_str() {
        "qta" | "caf" => Some("extracting audio"),
        "wav" | "wave" | "aif" | "aiff" | "flac" => Some("compressing audio"),
        _ => None,
    }
}

#[tauri::command]
pub async fn scan_directory(path: String) -> Result<Vec<String>, String> {
    let dir = PathBuf::from(&path);
    if !dir.is_dir() {
        return Err("Not a directory".to_string());
    }

    let extensions = [
        "flac", "mp3", "wav", "ogg", "m4a", "m4b", "aac", "wma", "opus", "mp4", "m4v", "mov", "qta", "caf",
    ];
    let mut files = Vec::new();

    fn walk(dir: &PathBuf, extensions: &[&str], files: &mut Vec<String>) {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    walk(&path, extensions, files);
                } else if let Some(ext) = path.extension() {
                    if extensions.contains(&ext.to_string_lossy().to_lowercase().as_str()) {
                        files.push(path.to_string_lossy().to_string());
                    }
                }
            }
        }
    }

    walk(&dir, &extensions, &mut files);
    files.sort();
    Ok(files)
}

#[tauri::command]
pub fn get_audio_duration(path: String) -> Result<f64, String> {
    transcriber::get_duration(&PathBuf::from(path))
}

#[tauri::command]
pub fn read_text_file(path: String) -> Result<String, String> {
    std::fs::read_to_string(&path).map_err(|e| format!("Failed to read file: {}", e))
}

#[tauri::command]
pub fn file_exists(path: String) -> bool {
    std::path::Path::new(&path).exists()
}

#[tauri::command]
pub fn write_text_file(path: String, content: String) -> Result<(), String> {
    std::fs::write(&path, content).map_err(|e| format!("Failed to write file: {}", e))
}

#[tauri::command]
pub fn delete_file(path: String) -> Result<(), String> {
    if std::path::Path::new(&path).exists() {
        std::fs::remove_file(&path).map_err(|e| format!("Failed to delete file: {}", e))
    } else {
        Ok(())
    }
}

#[tauri::command]
pub async fn detect_energy_gaps(
    path: String,
    min_gap_secs: f64,
    silence_threshold: f32,
    window: Window,
) -> Result<Vec<gap_detection::SpeechGap>, String> {
    let audio_path = PathBuf::from(&path);

    // Check cache first
    if let Some(cached) = gap_detection::load_cached_gaps(&audio_path) {
        window.emit("gap-progress", serde_json::json!({"status": "Using cached gap results", "progress": 1.0})).ok();
        return Ok(cached);
    }

    let win = window.clone();
    let gaps = tokio::task::spawn_blocking(move || {
        let progress_cb: Arc<Mutex<dyn FnMut(f32, &str) + Send>> = Arc::new(Mutex::new({
            let win = win.clone();
            move |progress: f32, status: &str| {
                win.emit("gap-progress", serde_json::json!({"status": status, "progress": progress})).ok();
            }
        }));

        let samples = transcriber::audio_to_pcm(std::path::Path::new(&path))?;
        Ok::<Vec<gap_detection::SpeechGap>, String>(gap_detection::detect_energy_gaps(
            &samples, 16000, 0.5, silence_threshold, min_gap_secs, Some(progress_cb),
        ))
    })
    .await
    .map_err(|e| format!("Task error: {}", e))??;

    // Save cache
    gap_detection::save_cached_gaps(&audio_path, &gaps).ok();

    Ok(gaps)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChapterWithSnap {
    pub title: String,
    pub start_time: String,
    pub start_secs: f64,
    pub raw_llm_secs: f64,
    pub srt_corrected_secs: Option<f64>,
    pub yamnet_secs: Option<f64>,
    pub snapped: bool,
}

/// Find the bundled YAMNet TFLite model in the app's Resources directory
fn find_yamnet_model() -> Result<std::path::PathBuf, String> {
    // Check bundled in app Resources (macOS: AppName.app/Contents/Resources/)
    if let Ok(exe) = std::env::current_exe() {
        if let Some(macos_dir) = exe.parent() {
            let resources = macos_dir.parent().unwrap_or(macos_dir).join("Resources");
            let bundled = resources.join("resources").join("yamnet.tflite");
            if bundled.exists() {
                return Ok(bundled);
            }
            // Also check directly in Resources (dev mode)
            let direct = resources.join("yamnet.tflite");
            if direct.exists() {
                return Ok(direct);
            }
        }
    }
    // Fallback: check relative to the source directory (dev mode)
    let dev_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("resources")
        .join("yamnet.tflite");
    if dev_path.exists() {
        return Ok(dev_path);
    }
    Err("YAMNet model not found. Expected at resources/yamnet.tflite".to_string())
}

#[tauri::command]
pub async fn detect_chapters_with_gaps(
    req: ChapterRequest,
    audio_path: String,
    min_gap_secs: f64,
    _silence_threshold: f32,
    max_lookback_secs: f64,
    window: Window,
) -> Result<Vec<ChapterWithSnap>, String> {
    // Step 1: LLM chapters — get both raw and SRT-corrected
    window.emit("gap-progress", serde_json::json!({"status": "Sending transcript to LLM...", "progress": 0.0})).ok();
    let use_srt_correction = !req.raw_mode;
    let (raw_chapters, corrected_chapters) = detect_chapters_both(req).await?;

    // Use whichever the user selected as the base for snapping
    let chapters = if use_srt_correction { &corrected_chapters } else { &raw_chapters };

    if chapters.is_empty() {
        return Ok(Vec::new());
    }

    // Step 2: Decode audio, run YAMNet, find speech onsets near each chapter
    let win = window.clone();
    let ap = audio_path.clone();
    let chapter_times: Vec<f64> = chapters.iter().map(|c| c.start_secs).collect();
    let snap_window = max_lookback_secs; // ±window around each chapter time

    let snapped = tokio::task::spawn_blocking(move || {
        win.emit("gap-progress", serde_json::json!({"status": "Decoding audio...", "progress": 0.05})).ok();
        let samples = transcriber::audio_to_pcm(std::path::Path::new(&ap))?;

        // Find YAMNet model path (bundled in Resources)
        let model_path = find_yamnet_model()?;

        let progress_cb: std::sync::Arc<std::sync::Mutex<dyn FnMut(f32, &str) + Send>> = {
            let win2 = win.clone();
            std::sync::Arc::new(std::sync::Mutex::new(move |pct: f32, status: &str| {
                // Scale yamnet progress to 0.1-0.8 range
                let scaled = 0.1 + pct * 0.7;
                win2.emit("gap-progress", serde_json::json!({"status": status, "progress": scaled})).ok();
            }))
        };

        // Check for cached YAMNet results
        let audio_path_obj = std::path::Path::new(&ap);
        let stem = audio_path_obj.file_stem().unwrap_or_default().to_string_lossy();
        let audio_dir = audio_path_obj.parent().unwrap_or(std::path::Path::new("."));
        let yamnet_cache_path = audio_dir.join(format!("{}_yamnet.json", stem));

        let frame_scores = if yamnet_cache_path.exists() {
            win.emit("gap-progress", serde_json::json!({"status": "Loading cached YAMNet results...", "progress": 0.1})).ok();
            let cached = std::fs::read_to_string(&yamnet_cache_path)
                .map_err(|e| format!("Failed to read YAMNet cache: {}", e))?;
            serde_json::from_str::<Vec<yamnet::FrameScores>>(&cached)
                .map_err(|e| format!("Failed to parse YAMNet cache: {}", e))?
        } else {
            win.emit("gap-progress", serde_json::json!({"status": "Running YAMNet classification...", "progress": 0.1})).ok();
            let scores = yamnet::classify_audio(&samples, &model_path, Some(progress_cb))?;
            // Cache results
            if let Ok(json) = serde_json::to_string_pretty(&scores) {
                std::fs::write(&yamnet_cache_path, json).ok();
            }
            scores
        };

        let onsets = yamnet::find_speech_onsets(&frame_scores, min_gap_secs);

        // Also save onsets for inspection
        let onsets_cache_path = audio_dir.join(format!("{}_yamnet_onsets.json", stem));
        if let Ok(json) = serde_json::to_string_pretty(&onsets) {
            std::fs::write(&onsets_cache_path, json).ok();
        }

        win.emit("gap-progress", serde_json::json!({
            "status": format!("Found {} speech onsets, snapping chapters...", onsets.len()),
            "progress": 0.85
        })).ok();

        // For each chapter, find nearest speech onset within ±window
        let results: Vec<Option<f64>> = chapter_times.iter()
            .map(|&t| yamnet::nearest_speech_onset(&onsets, t, snap_window))
            .collect();

        win.emit("gap-progress", serde_json::json!({"status": "Done", "progress": 1.0})).ok();
        Ok::<Vec<Option<f64>>, String>(results)
    })
    .await
    .map_err(|e| format!("Task error: {}", e))??;

    let result = chapters
        .iter()
        .enumerate()
        .zip(snapped.iter())
        .map(|((i, ch), snapped_time)| {
            let raw_secs = raw_chapters.get(i).map(|r| r.start_secs).unwrap_or(ch.start_secs);
            let corrected_secs = corrected_chapters.get(i).map(|c| c.start_secs);
            let yamnet_secs = *snapped_time;

            let (final_secs, was_snapped) = match snapped_time {
                Some(t) => (*t, true),
                None => (ch.start_secs, false),
            };
            let h = (final_secs / 3600.0) as u32;
            let m = ((final_secs % 3600.0) / 60.0) as u32;
            let s = (final_secs % 60.0) as u32;
            ChapterWithSnap {
                title: ch.title.clone(),
                start_time: format!("{:02}:{:02}:{:02}", h, m, s),
                start_secs: final_secs,
                raw_llm_secs: raw_secs,
                srt_corrected_secs: corrected_secs,
                yamnet_secs,
                snapped: was_snapped,
            }
        })
        .collect();

    Ok(result)
}

#[tauri::command]
pub fn check_transcription_exists(path: String, model: String, output_dir: Option<String>) -> bool {
    let audio_path = PathBuf::from(&path);
    let dir = output_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| audio_path.parent().unwrap_or(std::path::Path::new(".")).to_path_buf());
    let stem = audio_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    // Check if any transcription format exists for this model
    let base = format!("{}_transcription_{}", stem, model);
    for ext in &["srt", "txt", "vtt", "json"] {
        if dir.join(format!("{}.{}", base, ext)).exists() {
            return true;
        }
    }
    false
}

#[tauri::command]
pub fn check_seekability(path: String) -> flac_utils::SeekInfo {
    flac_utils::check_seekability(std::path::Path::new(&path))
}

#[tauri::command]
pub async fn fix_seektable(path: String) -> Result<String, String> {
    tokio::task::spawn_blocking(move || {
        flac_utils::add_seektable(std::path::Path::new(&path))?;
        Ok("Seek table added".to_string())
    })
    .await
    .map_err(|e| format!("Task error: {}", e))?
}

#[tauri::command]
pub async fn fix_seektables_batch(paths: Vec<String>) -> Result<Vec<String>, String> {
    tokio::task::spawn_blocking(move || {
        let mut fixed = Vec::new();
        for path in &paths {
            let p = std::path::Path::new(path);
            if let Ok(false) = flac_utils::has_seektable(p) {
                if flac_utils::add_seektable(p).is_ok() {
                    fixed.push(path.clone());
                }
            }
        }
        Ok(fixed)
    })
    .await
    .map_err(|e| format!("Task error: {}", e))?
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedChaptersRequest {
    pub audio_path: String,
    pub chapters: Vec<Chapter>,
}

#[tauri::command]
pub async fn embed_chapters_in_flac(req: EmbedChaptersRequest) -> Result<String, String> {
    let path = PathBuf::from(&req.audio_path);
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();

    let chapters: Vec<(String, f64)> = req.chapters.iter()
        .map(|c| (c.title.clone(), c.start_secs))
        .collect();

    if ext == "flac" {
        tokio::task::spawn_blocking(move || {
            flac_utils::embed_chapters(&path, &chapters)
        })
        .await
        .map_err(|e| format!("Task error: {}", e))??;

        Ok("Chapters embedded in FLAC".to_string())
    } else {
        Err(format!("Chapter embedding not supported for .{} files", ext))
    }
}

/// Read chapter markers already embedded in an MP4-family container (.m4b
/// audiobooks in particular). Returns an empty list when the file has none, so
/// the caller can fall back to LLM detection.
// === Local-engine progress pacing ===

/// Decode's slice of the progress bar on the first run with a given model,
/// before there is a measured transcription speed to weigh it against.
const DEFAULT_DECODE_SHARE: f32 = 0.15;

/// Where measured transcription speeds are remembered between runs.
fn speeds_path() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("murmur")
        .join("engine_speeds.json")
}

/// Transcription speed per model, in audio seconds per wall-clock second.
fn load_speeds() -> std::collections::BTreeMap<String, f64> {
    std::fs::read_to_string(speeds_path())
        .ok()
        .and_then(|json| serde_json::from_str(&json).ok())
        .unwrap_or_default()
}

/// Remember how fast a model actually ran, so the next job's progress bar can
/// weight decode against transcription by measurement rather than a constant.
fn record_speed(model: &str, speed: f64) {
    if !speed.is_finite() || speed <= 0.0 {
        return;
    }
    let mut speeds = load_speeds();
    // Blend toward the new observation: one odd run -- thermal throttling, or
    // the machine busy with something else -- shouldn't swing the estimate.
    let blended = match speeds.get(model) {
        Some(previous) => previous * 0.6 + speed * 0.4,
        None => speed,
    };
    speeds.insert(model.to_string(), blended);

    let path = speeds_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    if let Ok(json) = serde_json::to_string_pretty(&speeds) {
        std::fs::write(path, json).ok();
    }
}

/// Splits a local job's progress bar between decoding and transcribing, and
/// reports how fast each stage is running relative to realtime.
///
/// The two stages run at very different speeds, so the split is by *measured*
/// cost: the decode rate is timed as it happens and weighed against how fast
/// this model transcribed last time. On the first run with a model there is
/// nothing to weigh against, so it falls back to `DEFAULT_DECODE_SHARE`.
struct Pacer {
    audio_secs: f64,
    /// Transcription speed this model showed previously, in audio seconds per
    /// wall-clock second. `None` on a model's first run.
    expected_speed: Option<f64>,
    /// The slice of the overall bar these two stages occupy. Engines that run
    /// further stages afterwards (diarization) pass a narrower one.
    band: (f32, f32),
    share: f32,
    reported: f32,
}

impl Pacer {
    fn new(audio_secs: f64, expected_speed: Option<f64>, band: (f32, f32)) -> Self {
        Self {
            audio_secs,
            expected_speed,
            band,
            share: DEFAULT_DECODE_SHARE,
            reported: band.0,
        }
    }

    /// Fold in one progress report. `elapsed` is seconds spent in this stage so
    /// far. Returns the overall bar position and the stage's realtime
    /// multiplier, the latter only once there is enough of a sample to mean
    /// something.
    fn update(&mut self, progress: f32, decoding: bool, elapsed: f64) -> (f32, Option<f32>) {
        let rate = if elapsed > 0.0 && self.audio_secs > 0.0 && progress > 0.0 {
            Some(self.audio_secs * progress as f64 / elapsed)
        } else {
            None
        };

        // Two different thresholds on purpose. The multiplier is shown to a
        // person, so it needs a long enough sample not to flicker; the split
        // only has to tell the two stages apart, and a short file's decode can
        // be over in a fraction of a second -- exactly the case where holding
        // out for a "good" sample would leave the bar on the fallback constant.
        let min_display_secs = if decoding { 0.5 } else { 1.0 };
        let speed = if elapsed >= min_display_secs {
            rate.map(|r| r as f32)
        } else {
            None
        };

        let stage_fraction = if decoding {
            if let (Some(measured), Some(expected)) = (rate, self.expected_speed) {
                if progress > 0.05 && elapsed >= 0.05 && measured > 0.0 && expected > 0.0 {
                    let decode_total = self.audio_secs / measured;
                    let transcribe_total = self.audio_secs / expected;
                    self.share =
                        (decode_total / (decode_total + transcribe_total)).clamp(0.02, 0.5) as f32;
                }
            }
            progress * self.share
        } else {
            self.share + progress * (1.0 - self.share)
        };

        let (start, end) = self.band;
        // Clamped monotonic: a refining estimate that walked the bar backwards
        // would read as the job losing ground.
        let scaled = (start + stage_fraction * (end - start).max(0.0)).max(self.reported);
        self.reported = scaled;
        (scaled, speed)
    }
}

/// Progress sink for a local (Whisper/Parakeet) job: owns the stage timers and
/// emits what `Pacer` works out.
#[allow(clippy::too_many_arguments)]
fn local_progress_sink(
    window: Window,
    job_id: String,
    file_name: String,
    cancel: CancellationToken,
    model_key: String,
    audio_secs: f64,
    band: (f32, f32),
    observed: Arc<Mutex<Option<f64>>>,
) -> transcriber::StageProgress {
    let mut pacer = Pacer::new(audio_secs, load_speeds().get(&model_key).copied(), band);
    let mut decode_started: Option<std::time::Instant> = None;
    let mut transcribe_started: Option<std::time::Instant> = None;

    Arc::new(Mutex::new(move |progress: f32, stage: &str| {
        if cancel.is_cancelled() {
            return;
        }
        let now = std::time::Instant::now();
        let decoding = stage == "decoding";
        let started = if decoding {
            *decode_started.get_or_insert(now)
        } else {
            *transcribe_started.get_or_insert(now)
        };

        let (scaled, speed) =
            pacer.update(progress, decoding, now.duration_since(started).as_secs_f64());
        if !decoding {
            if let Some(measured) = speed {
                *observed.lock().unwrap() = Some(measured as f64);
            }
        }

        window
            .emit(
                "transcription-progress",
                TranscriptionProgress {
                    job_id: job_id.clone(),
                    file: file_name.clone(),
                    progress: scaled,
                    status: if decoding {
                        format!("decoding {}%", (progress * 100.0) as u32)
                    } else {
                        "transcribing".to_string()
                    },
                    speed,
                },
            )
            .ok();
    }))
}

#[tauri::command]
pub async fn read_embedded_chapters(path: String) -> Result<Vec<Chapter>, String> {
    let chapters = tokio::task::spawn_blocking(move || {
        mp4_chapters::read_chapters(std::path::Path::new(&path))
    })
    .await
    .map_err(|e| format!("Chapter-read task error: {}", e))?;

    Ok(chapters
        .into_iter()
        .map(|c| {
            let total = c.start_secs.max(0.0) as u64;
            let (h, m, s) = (total / 3600, (total % 3600) / 60, total % 60);
            Chapter {
                title: c.title,
                start_time: format!("{:02}:{:02}:{:02}", h, m, s),
                start_secs: c.start_secs,
            }
        })
        .collect())
}

#[tauri::command]
pub async fn write_cue_file(audio_path: String, chapters: Vec<Chapter>) -> Result<String, String> {
    let path = PathBuf::from(&audio_path);
    let chapter_data: Vec<(String, f64)> = chapters.iter()
        .map(|c| (c.title.clone(), c.start_secs))
        .collect();

    let cue = flac_utils::generate_cue(&path, &chapter_data)?;

    let cue_path = path.with_extension("cue");
    std::fs::write(&cue_path, &cue)
        .map_err(|e| format!("Failed to write cue file: {}", e))?;

    Ok(cue_path.to_string_lossy().to_string())
}

// === Template matching commands ===

static PCM_CACHE: std::sync::Mutex<Option<(String, std::sync::Arc<Vec<f32>>)>> = std::sync::Mutex::new(None);

fn get_cached_pcm(path: &str) -> Result<std::sync::Arc<Vec<f32>>, String> {
    {
        let guard = PCM_CACHE.lock().unwrap();
        if let Some((p, samples)) = guard.as_ref() {
            if p == path {
                return Ok(samples.clone());
            }
        }
    }
    let samples = std::sync::Arc::new(transcriber::audio_to_pcm(std::path::Path::new(path))?);
    *PCM_CACHE.lock().unwrap() = Some((path.to_string(), samples.clone()));
    Ok(samples)
}

#[tauri::command]
pub async fn get_waveform_peaks(
    path: String,
    start_secs: f64,
    end_secs: f64,
    num_points: usize,
) -> Result<template::WaveformData, String> {
    tokio::task::spawn_blocking(move || {
        let samples = get_cached_pcm(&path)?;
        let sample_rate = 16000u32;
        let actual_end = if end_secs <= 0.0 {
            samples.len() as f64 / sample_rate as f64
        } else {
            end_secs
        };
        Ok(template::compute_waveform_peaks(
            &samples, sample_rate, start_secs, actual_end, num_points,
        ))
    })
    .await
    .map_err(|e| format!("Task error: {}", e))?
}

#[tauri::command]
pub async fn get_audio_region_pcm(
    path: String,
    start_secs: f64,
    end_secs: f64,
) -> Result<Vec<f32>, String> {
    tokio::task::spawn_blocking(move || {
        let samples = get_cached_pcm(&path)?;
        let sample_rate = 16000u32;
        let start_idx = (start_secs * sample_rate as f64) as usize;
        let end_idx = ((end_secs * sample_rate as f64) as usize).min(samples.len());
        if start_idx >= end_idx {
            return Ok(Vec::new());
        }
        Ok(samples[start_idx..end_idx].to_vec())
    })
    .await
    .map_err(|e| format!("Task error: {}", e))?
}

#[tauri::command]
pub async fn save_audio_template(
    name: String,
    path: String,
    start_secs: f64,
    end_secs: f64,
) -> Result<String, String> {
    tokio::task::spawn_blocking(move || {
        let samples = get_cached_pcm(&path)?;
        let sample_rate = 16000u32;
        let start_idx = (start_secs * sample_rate as f64) as usize;
        let end_idx = ((end_secs * sample_rate as f64) as usize).min(samples.len());
        if start_idx >= end_idx {
            return Err("Invalid time range".to_string());
        }
        let region = samples[start_idx..end_idx].to_vec();
        let t = template::Template {
            name: name.clone(),
            sample_rate,
            samples: region,
            source_file: path,
            source_start: start_secs,
            source_end: end_secs,
        };
        template::save_template(&t)?;
        Ok(format!("Template '{}' saved ({:.1}s)", name, end_secs - start_secs))
    })
    .await
    .map_err(|e| format!("Task error: {}", e))?
}

#[tauri::command]
pub fn list_audio_templates() -> Vec<template::TemplateInfo> {
    template::list_templates()
}

#[tauri::command]
pub fn get_template_pcm(name: String) -> Result<Vec<f32>, String> {
    let t = template::load_template(&name)?;
    Ok(t.samples)
}

#[tauri::command]
pub fn delete_audio_template(name: String) -> Result<(), String> {
    template::delete_template(&name)
}

#[tauri::command]
pub async fn find_template_matches(
    audio_path: String,
    template_name: String,
    threshold: f32,
    window: Window,
) -> Result<Vec<template::TemplateMatch>, String> {
    let tmpl = template::load_template(&template_name)?;

    tokio::task::spawn_blocking(move || {
        let samples = transcriber::audio_to_pcm(std::path::Path::new(&audio_path))?;
        let sample_rate = 16000u32;

        let win = window.clone();
        let progress_cb = Box::new(move |progress: f32, status: &str| {
            win.emit("template-match-progress", serde_json::json!({
                "progress": progress,
                "status": status,
            })).ok();
        });

        let matches = template::find_matches(
            &samples, sample_rate, &tmpl, threshold,
            Some(progress_cb),
        );
        Ok(matches)
    })
    .await
    .map_err(|e| format!("Task error: {}", e))?
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssemblyAIJob {
    pub id: String,
    pub path: String,
    pub api_key: String,
    pub output_dir: Option<String>,
    pub language_code: Option<String>,
    #[serde(default)]
    pub speech_models: Vec<String>,
    #[serde(default)]
    pub speakers_expected: Option<u32>,
    #[serde(default)]
    pub trim_silence: bool,
    #[serde(default = "default_silence_threshold_db")]
    pub silence_threshold_db: f32,
    #[serde(default = "default_min_silence_secs")]
    pub min_silence_secs: f32,
    #[serde(default = "default_silence_padding_secs")]
    pub silence_padding_secs: f32,
    /// Audio duration in seconds, if the frontend knows it. Used only to
    /// estimate processing progress; None falls back to a slow fake ramp.
    #[serde(default)]
    pub duration_secs: Option<f64>,
}

fn default_silence_threshold_db() -> f32 { -35.0 }
fn default_min_silence_secs() -> f32 { 0.75 }
fn default_silence_padding_secs() -> f32 { 0.1 }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrimPreview {
    pub original_duration: f64,
    pub trimmed_duration: f64,
}

#[tauri::command]
pub async fn preview_silence_trim(
    path: String,
    threshold_db: f32,
    min_silence_secs: f32,
    padding_secs: f32,
    state: State<'_, AppState>,
) -> Result<TrimPreview, String> {
    let cache = state.trim_cache.clone();
    let path_for_task = path.clone();
    let trim = tokio::task::spawn_blocking(move || {
        silence_trim::trim_audio_to_temp_flac(
            std::path::Path::new(&path_for_task),
            threshold_db,
            min_silence_secs,
            padding_secs,
        )
    })
    .await
    .map_err(|e| format!("Trim preview task error: {}", e))??;

    let original = trim.original_duration;
    let trimmed = trim.trimmed_duration;

    {
        let mut guard = cache.lock().unwrap();
        if let Some(old) = guard.remove(&path) {
            let _ = std::fs::remove_file(&old.temp_audio);
        }
        guard.insert(
            path,
            CachedTrim {
                temp_audio: trim.temp_audio,
                map: trim.map,
                original_duration: trim.original_duration,
                trimmed_duration: trim.trimmed_duration,
            },
        );
    }

    Ok(TrimPreview {
        original_duration: original,
        trimmed_duration: trimmed,
    })
}

#[tauri::command]
pub fn discard_trim_preview(path: String, state: State<'_, AppState>) -> Result<(), String> {
    let mut guard = state.trim_cache.lock().unwrap();
    if let Some(entry) = guard.remove(&path) {
        let _ = std::fs::remove_file(&entry.temp_audio);
    }
    Ok(())
}

#[tauri::command]
pub fn discard_all_trim_previews(state: State<'_, AppState>) -> Result<(), String> {
    let mut guard = state.trim_cache.lock().unwrap();
    for (_, entry) in guard.drain() {
        let _ = std::fs::remove_file(&entry.temp_audio);
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssemblyAIResult {
    pub transcript_id: String,
    pub srt_path: String,
    pub json_path: String,
    pub txt_path: String,
    pub speaker_count: usize,
    pub duration_secs: Option<f64>,
}

fn emit_aai(window: &Window, job_id: &str, file: &str, progress: f32, status: &str) {
    window
        .emit(
            "transcription-progress",
            TranscriptionProgress {
                job_id: job_id.to_string(),
                file: file.to_string(),
                progress,
                status: status.to_string(),
                speed: None,
            },
        )
        .ok();
}

/// Turns curl's upload readings into queue progress plus a status line like
/// "uploading 42 / 159 MB · 320 KB/s".
///
/// The upload's share of the bar is fixed from the first reading that has a
/// speed: expected upload time weighed against `server_secs`, the expected
/// time the service spends after the upload. So a ten-minute upload over a
/// phone hotspot gets most of the bar, and five seconds on fibre barely
/// registers. Before this the bar sat at 5% for the whole upload.
struct UploadMeter<'a> {
    window: &'a Window,
    job_id: &'a str,
    file: &'a str,
    total_bytes: u64,
    server_secs: f64,
    start: f32,
    /// Where the upload ends on the bar; `None` until a speed is known.
    end: Option<f32>,
}

impl<'a> UploadMeter<'a> {
    /// Bar position the server stage starts from, even if the upload finished
    /// before curl ever printed a speed.
    const MAX_END: f32 = 0.85;

    fn new(window: &'a Window, job_id: &'a str, file: &'a str, path: &Path, server_secs: f64) -> Self {
        let total_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let meter = Self { window, job_id, file, total_bytes, server_secs, start: 0.05, end: None };
        emit_aai(window, job_id, file, meter.start, &meter.status(0, None));
        meter
    }

    fn on(&mut self, p: crate::curl_util::UploadProgress) {
        if self.end.is_none() && p.bytes_per_sec > 0 && self.total_bytes > 0 {
            let upload_secs = self.total_bytes as f64 / p.bytes_per_sec as f64;
            let share = upload_secs / (upload_secs + self.server_secs.max(1.0));
            self.end = Some((self.start + (0.95 - self.start) * share as f32).clamp(self.start + 0.01, Self::MAX_END));
        }
        let sent = if p.done { self.total_bytes } else { p.sent };
        let frac = if p.done {
            1.0
        } else if self.total_bytes > 0 {
            (sent as f64 / self.total_bytes as f64).min(1.0) as f32
        } else {
            0.0
        };
        let end = self.end.unwrap_or(self.start);
        let progress = self.start + (end - self.start) * frac;
        let speed = (!p.done).then_some(p.bytes_per_sec);
        emit_aai(self.window, self.job_id, self.file, progress, &self.status(sent, speed));
    }

    /// Where the upload finished on the bar, for the next stage to start from.
    fn end(&self) -> f32 {
        self.end.unwrap_or(self.start + 0.05)
    }

    fn status(&self, sent: u64, speed: Option<u64>) -> String {
        let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
        let fmt_mb = |v: f64| if v < 10.0 { format!("{:.1}", v) } else { format!("{:.0}", v) };
        let mut s = format!("uploading {} / {} MB", fmt_mb(mb(sent).min(mb(self.total_bytes))), fmt_mb(mb(self.total_bytes)));
        if let Some(bps) = speed {
            if bps >= 1024 * 1024 {
                s.push_str(&format!(" · {:.1} MB/s", mb(bps)));
            } else {
                s.push_str(&format!(" · {} KB/s", bps / 1024));
            }
        }
        s
    }
}

#[tauri::command]
pub fn check_diarization_exists(
    path: String,
    engine: String,
    output_dir: Option<String>,
) -> bool {
    let audio_path = PathBuf::from(&path);
    let dir = output_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| audio_path.parent().unwrap_or(std::path::Path::new(".")).to_path_buf());
    let stem = audio_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let base = format!("{}.diarized.{}", stem, engine);
    for ext in &["srt", "txt", "json"] {
        if dir.join(format!("{}.{}", base, ext)).exists() {
            return true;
        }
    }
    false
}

#[tauri::command]
pub async fn transcribe_assemblyai(
    job: AssemblyAIJob,
    window: Window,
    state: State<'_, AppState>,
) -> Result<AssemblyAIResult, String> {
    if job.api_key.trim().is_empty() {
        return Err("AssemblyAI API key is not set. Add it in Settings.".to_string());
    }

    let (cancel_token, _token_guard) = CancelTokenGuard::register(&state, &job.id);

    let sem = state.semaphore.lock().unwrap().clone();
    let _permit = sem
        .acquire_owned()
        .await
        .map_err(|e| format!("Queue error: {}", e))?;

    if cancel_token.is_cancelled() {
        return Err("Cancelled".to_string());
    }

    let audio_path = PathBuf::from(&job.path);
    let file_name = audio_path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    let job_id = job.id.clone();

    let mut trim_map: Vec<silence_trim::SegmentMap> = Vec::new();
    // Duration of the audio actually uploaded, for the progress estimate.
    let mut uploaded_secs: Option<f64> = job.duration_secs.filter(|d| *d > 0.0);
    let mut temp_upload = TempFileGuard(None);
    let path_for_upload = if job.trim_silence {
        let cached = state.trim_cache.lock().unwrap().remove(&job.path);
        let trim_result = if let Some(c) = cached {
            silence_trim::TrimResult {
                temp_audio: c.temp_audio,
                map: c.map,
                original_duration: c.original_duration,
                trimmed_duration: c.trimmed_duration,
            }
        } else {
            emit_aai(&window, &job_id, &file_name, 0.01, "trimming silence");
            let src = audio_path.clone();
            let thr = job.silence_threshold_db;
            let min_sil = job.min_silence_secs;
            let pad = job.silence_padding_secs;
            tokio::task::spawn_blocking(move || {
                silence_trim::trim_audio_to_temp_flac(&src, thr, min_sil, pad)
            })
            .await
            .map_err(|e| format!("Silence-trim task error: {}", e))??
        };

        let saved_pct = if trim_result.original_duration > 0.0 {
            (1.0 - trim_result.trimmed_duration / trim_result.original_duration) * 100.0
        } else {
            0.0
        };
        emit_aai(
            &window,
            &job_id,
            &file_name,
            0.04,
            &format!(
                "trimmed silence: {:.0}s -> {:.0}s ({:.0}% saved)",
                trim_result.original_duration, trim_result.trimmed_duration, saved_pct
            ),
        );

        trim_map = trim_result.map;
        uploaded_secs = Some(trim_result.trimmed_duration).filter(|d| *d > 0.0);
        temp_upload = TempFileGuard(Some(trim_result.temp_audio.clone()));
        trim_result.temp_audio
    } else if let Some(label) = upload_transcode_label(&audio_path) {
        emit_aai(&window, &job_id, &file_name, 0.02, label);
        let src = audio_path.clone();
        let flac = tokio::task::spawn_blocking(move || {
            silence_trim::extract_audio_to_temp_flac(&src)
        })
        .await
        .map_err(|e| format!("Audio-extract task error: {}", e))??;
        temp_upload = TempFileGuard(Some(flac.clone()));
        flac
    } else {
        audio_path.clone()
    };

    if cancel_token.is_cancelled() {
        return Err("Cancelled".to_string());
    }

    // AssemblyAI's own processing time is estimated below at ~25% of the
    // uploaded duration; the upload's share of the bar is weighed against it.
    let expected_processing = uploaded_secs.map(|d| (d * 0.25).max(30.0)).unwrap_or(60.0);
    let mut meter = UploadMeter::new(&window, &job_id, &file_name, &path_for_upload, expected_processing);
    let upload_url =
        assemblyai::upload_file(&path_for_upload, &job.api_key, &cancel_token, |p| meter.on(p)).await?;
    temp_upload.remove_now();
    // Submit and processing share whatever the upload left.
    let base = meter.end() + 0.01;

    emit_aai(&window, &job_id, &file_name, base, "submitting");

    let transcript_id = assemblyai::submit(
        &upload_url,
        &job.api_key,
        job.language_code.as_deref(),
        &job.speech_models,
        job.speakers_expected,
        &cancel_token,
    )
    .await?;

    let base = base + 0.01;
    emit_aai(&window, &job_id, &file_name, base, "processing");

    // AssemblyAI only reports queued/processing while working, so estimate
    // progress from wall time vs an expected ~25% of the uploaded duration.
    // Unknown duration falls back to a slow ramp. Either way, cap at 95%.
    let poll_started = std::time::Instant::now();
    let mut elapsed_polls: u32 = 0;
    let mut consecutive_poll_errors: u32 = 0;
    let mut final_transcript = loop {
        if cancel_token.is_cancelled() {
            return Err("Cancelled".to_string());
        }

        let t = match assemblyai::poll(&transcript_id, &job.api_key).await {
            Ok(t) => {
                consecutive_poll_errors = 0;
                t
            }
            Err(e) => {
                // A transient network hiccup after upload+processing are paid
                // for shouldn't kill the job. Back off and retry; give up only
                // after several consecutive failures.
                consecutive_poll_errors += 1;
                if consecutive_poll_errors >= 5 {
                    return Err(format!(
                        "AssemblyAI polling failed {} times in a row: {} (transcript id {} may still complete server-side)",
                        consecutive_poll_errors, e, transcript_id
                    ));
                }
                let backoff = std::time::Duration::from_secs(3 << consecutive_poll_errors.min(3));
                emit_aai(
                    &window,
                    &job_id,
                    &file_name,
                    base,
                    &format!("processing (poll retry {}/5)", consecutive_poll_errors),
                );
                tokio::select! {
                    _ = cancel_token.cancelled() => return Err("Cancelled".to_string()),
                    _ = tokio::time::sleep(backoff) => {}
                }
                continue;
            }
        };

        match t.status.as_str() {
            "completed" => break t,
            "error" => {
                return Err(format!(
                    "AssemblyAI error: {}",
                    t.error.unwrap_or_else(|| "unknown".to_string())
                ));
            }
            _ => {
                elapsed_polls += 1;
                let est = match uploaded_secs {
                    Some(d) => {
                        let expected = (d * 0.25).max(30.0);
                        base + (0.95 - base) * (poll_started.elapsed().as_secs_f64() / expected).min(1.0) as f32
                    }
                    None => base + elapsed_polls as f32 * 0.01,
                }
                .min(0.95);
                emit_aai(&window, &job_id, &file_name, est, &format!("processing ({})", t.status));
                tokio::select! {
                    _ = cancel_token.cancelled() => return Err("Cancelled".to_string()),
                    _ = tokio::time::sleep(assemblyai::poll_interval()) => {}
                }
            }
        }
    };

    if !trim_map.is_empty() {
        if let Some(utts) = final_transcript.utterances.as_mut() {
            for u in utts.iter_mut() {
                u.start = silence_trim::map_trimmed_ms_to_original_ms(u.start, &trim_map);
                u.end = silence_trim::map_trimmed_ms_to_original_ms(u.end, &trim_map);
                for w in u.words.iter_mut() {
                    w.start = silence_trim::map_trimmed_ms_to_original_ms(w.start, &trim_map);
                    w.end = silence_trim::map_trimmed_ms_to_original_ms(w.end, &trim_map);
                }
            }
        }
        if let Some(words) = final_transcript.words.as_mut() {
            for w in words.iter_mut() {
                w.start = silence_trim::map_trimmed_ms_to_original_ms(w.start, &trim_map);
                w.end = silence_trim::map_trimmed_ms_to_original_ms(w.end, &trim_map);
            }
        }
        if let Some(last) = trim_map.last() {
            final_transcript.audio_duration = Some(last.original_start + last.duration);
        }
    }

    let utterances = final_transcript.utterances.clone().unwrap_or_default();
    if utterances.is_empty() {
        return Err("AssemblyAI returned no utterances. Diarization may have failed.".to_string());
    }

    let output_dir = job
        .output_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| audio_path.parent().unwrap_or(std::path::Path::new(".")).to_path_buf());
    let stem = audio_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();

    let srt_path = output_dir.join(format!("{}.diarized.assemblyai.srt", stem));
    let txt_path = output_dir.join(format!("{}.diarized.assemblyai.txt", stem));
    let json_path = output_dir.join(format!("{}.diarized.assemblyai.json", stem));

    std::fs::write(&srt_path, assemblyai::utterances_to_srt(&utterances))
        .map_err(|e| format!("Failed to write SRT: {}", e))?;
    std::fs::write(&txt_path, assemblyai::utterances_to_text(&utterances))
        .map_err(|e| format!("Failed to write TXT: {}", e))?;
    std::fs::write(
        &json_path,
        serde_json::to_string_pretty(&final_transcript).unwrap_or_default(),
    )
    .map_err(|e| format!("Failed to write JSON: {}", e))?;

    let speakers: std::collections::HashSet<&str> =
        utterances.iter().map(|u| u.speaker.as_str()).collect();

    emit_aai(&window, &job_id, &file_name, 1.0, "complete");

    Ok(AssemblyAIResult {
        transcript_id,
        srt_path: srt_path.to_string_lossy().to_string(),
        json_path: json_path.to_string_lossy().to_string(),
        txt_path: txt_path.to_string_lossy().to_string(),
        speaker_count: speakers.len(),
        duration_secs: final_transcript.audio_duration,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepgramJob {
    pub id: String,
    pub path: String,
    pub api_key: String,
    pub model: String,
    pub output_dir: Option<String>,
    pub language_code: Option<String>,
}

#[tauri::command]
pub async fn transcribe_deepgram(
    job: DeepgramJob,
    window: Window,
    state: State<'_, AppState>,
) -> Result<AssemblyAIResult, String> {
    if job.api_key.trim().is_empty() {
        return Err("Deepgram API key is not set. Add it in Settings.".to_string());
    }

    let (cancel_token, _token_guard) = CancelTokenGuard::register(&state, &job.id);

    let sem = state.semaphore.lock().unwrap().clone();
    let _permit = sem
        .acquire_owned()
        .await
        .map_err(|e| format!("Queue error: {}", e))?;

    if cancel_token.is_cancelled() {
        return Err("Cancelled".to_string());
    }

    let audio_path = PathBuf::from(&job.path);
    let file_name = audio_path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    let job_id = job.id.clone();

    let mut temp_upload = TempFileGuard(None);
    let path_for_upload = if let Some(label) = upload_transcode_label(&audio_path) {
        emit_aai(&window, &job_id, &file_name, 0.02, label);
        let src = audio_path.clone();
        let flac = tokio::task::spawn_blocking(move || {
            silence_trim::extract_audio_to_temp_flac(&src)
        })
        .await
        .map_err(|e| format!("Audio-extract task error: {}", e))??;
        temp_upload = TempFileGuard(Some(flac.clone()));
        flac
    } else {
        audio_path.clone()
    };

    // Deepgram transcribes inside the same request, so once the last byte is
    // sent the bar moves to "processing" and waits on the response. Its
    // turnaround is quick next to most uploads (the job carries no duration
    // to scale it by), so a flat allowance sets the upload's share.
    let expected_processing = 30.0;
    let mut meter = UploadMeter::new(&window, &job_id, &file_name, &path_for_upload, expected_processing);
    let mut processing_shown = false;
    let response = deepgram::transcribe(
        &path_for_upload,
        &job.api_key,
        &job.model,
        job.language_code.as_deref(),
        &cancel_token,
        |p| {
            if p.done {
                if !processing_shown {
                    processing_shown = true;
                    emit_aai(&window, &job_id, &file_name, meter.end(), "processing");
                }
            } else {
                meter.on(p);
            }
        },
    )
    .await?;
    temp_upload.remove_now();

    let utterances = response
        .results
        .as_ref()
        .and_then(|r| r.utterances.clone())
        .unwrap_or_default();

    if utterances.is_empty() {
        return Err("Deepgram returned no utterances. Check that diarization succeeded.".to_string());
    }

    let output_dir = job
        .output_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| audio_path.parent().unwrap_or(std::path::Path::new(".")).to_path_buf());
    let stem = audio_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();

    let srt_path = output_dir.join(format!("{}.diarized.deepgram.srt", stem));
    let txt_path = output_dir.join(format!("{}.diarized.deepgram.txt", stem));
    let json_path = output_dir.join(format!("{}.diarized.deepgram.json", stem));

    std::fs::write(&srt_path, deepgram::utterances_to_srt(&utterances))
        .map_err(|e| format!("Failed to write SRT: {}", e))?;
    std::fs::write(&txt_path, deepgram::utterances_to_text(&utterances))
        .map_err(|e| format!("Failed to write TXT: {}", e))?;

    // Write JSON in the same shape as AssemblyAI output so the speaker rename modal
    // can consume it without engine-specific branches.
    let aai_utts = deepgram::to_aai_style_utterances(&utterances);
    let combined = serde_json::json!({
        "engine": "deepgram",
        "model": job.model,
        "audio_duration": response.metadata.as_ref().and_then(|m| m.duration),
        "utterances": aai_utts,
        "raw": response,
    });
    std::fs::write(
        &json_path,
        serde_json::to_string_pretty(&combined).unwrap_or_default(),
    )
    .map_err(|e| format!("Failed to write JSON: {}", e))?;

    let speakers: std::collections::HashSet<u32> =
        utterances.iter().map(|u| u.speaker).collect();

    emit_aai(&window, &job_id, &file_name, 1.0, "complete");

    Ok(AssemblyAIResult {
        transcript_id: String::new(),
        srt_path: srt_path.to_string_lossy().to_string(),
        json_path: json_path.to_string_lossy().to_string(),
        txt_path: txt_path.to_string_lossy().to_string(),
        speaker_count: speakers.len(),
        duration_secs: response.metadata.and_then(|m| m.duration),
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SherpaJob {
    pub id: String,
    pub path: String,
    pub model: String, // Whisper model name
    pub output_dir: Option<String>,
    pub threads: Option<i32>,
    /// 0 = auto-cluster using threshold; >0 = force this exact speaker count.
    #[serde(default)]
    pub num_speakers: i32,
    /// Clustering threshold. ~0.5 is a good default for WeSpeaker CAM++ embeddings.
    #[serde(default = "default_sherpa_threshold")]
    pub threshold: f32,
}

fn default_sherpa_threshold() -> f32 {
    0.5
}

#[tauri::command]
pub fn sherpa_models_ready() -> bool {
    sherpa::models_ready()
}

#[tauri::command]
pub fn sherpa_models_dir() -> String {
    sherpa::models_dir().to_string_lossy().to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SherpaModelInfo {
    pub name: String,
    pub display_name: String,
    pub downloaded: bool,
    pub size_bytes: u64,
    pub expected_bytes: u64,
}

#[tauri::command]
pub fn list_sherpa_models() -> Vec<SherpaModelInfo> {
    let seg_path = sherpa::segmentation_path();
    let emb_path = sherpa::embedding_path();
    vec![
        SherpaModelInfo {
            name: "sherpa-segmentation".to_string(),
            display_name: "Sherpa Pyannote Segmentation (~6 MB)".to_string(),
            downloaded: seg_path.exists(),
            size_bytes: std::fs::metadata(&seg_path).map(|m| m.len()).unwrap_or(0),
            expected_bytes: 6_000_000,
        },
        SherpaModelInfo {
            name: "sherpa-embedding".to_string(),
            display_name: "Sherpa WeSpeaker CAM++ (~29 MB)".to_string(),
            downloaded: emb_path.exists(),
            size_bytes: std::fs::metadata(&emb_path).map(|m| m.len()).unwrap_or(0),
            expected_bytes: 29_292_687,
        },
    ]
}

async fn download_with_progress(
    name: String,
    url: String,
    target_path: PathBuf,
    expected_size: u64,
    window: Window,
) -> Result<(), String> {
    if target_path.exists() {
        window
            .emit(
                "model-download-progress",
                serde_json::json!({"model": name, "progress": 1.0, "status": "complete"}),
            )
            .ok();
        return Ok(());
    }
    let tmp_path = target_path.with_extension("downloading");
    window
        .emit(
            "model-download-progress",
            serde_json::json!({"model": &name, "progress": 0.0, "status": "downloading"}),
        )
        .ok();

    let mut child = tokio::process::Command::new("curl")
        .args([
            "-L",
            "-o", tmp_path.to_str().unwrap(),
            "-C", "-",
            "--retry", "5",
            "--retry-delay", "2",
            "--retry-all-errors",
            "--speed-limit", "10000",
            "--speed-time", "30",
            "--connect-timeout", "30",
            &url,
        ])
        .stderr(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to start download: {}", e))?;

    let win = window.clone();
    let model_name = name.clone();
    let tmp_path_clone = tmp_path.clone();
    let monitor = tokio::spawn(async move {
        loop {
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            if let Ok(meta) = tokio::fs::metadata(&tmp_path_clone).await {
                let progress = (meta.len() as f64 / expected_size as f64).min(0.99);
                let downloaded_mb = meta.len() as f64 / 1_048_576.0;
                let total_mb = expected_size as f64 / 1_048_576.0;
                win.emit(
                    "model-download-progress",
                    serde_json::json!({
                        "model": &model_name,
                        "progress": progress,
                        "status": "downloading",
                        "downloaded_mb": downloaded_mb,
                        "total_mb": total_mb,
                    }),
                )
                .ok();
            }
        }
    });

    let status = child
        .wait()
        .await
        .map_err(|e| format!("Download failed: {}", e))?;
    monitor.abort();

    if !status.success() {
        return Err(format!(
            "Download failed (curl exit {:?}). Click Retry to resume from the partial file.",
            status.code()
        ));
    }

    tokio::fs::rename(&tmp_path, &target_path)
        .await
        .map_err(|e| format!("Failed to finalize download: {}", e))?;

    window
        .emit(
            "model-download-progress",
            serde_json::json!({"model": name, "progress": 1.0, "status": "complete"}),
        )
        .ok();
    Ok(())
}

#[tauri::command]
pub async fn download_sherpa_model(name: String, window: Window) -> Result<(), String> {
    match name.as_str() {
        "sherpa-segmentation" => {
            let dir = sherpa::models_dir();
            let final_target = sherpa::segmentation_path();
            if final_target.exists() {
                window
                    .emit(
                        "model-download-progress",
                        serde_json::json!({"model": &name, "progress": 1.0, "status": "complete"}),
                    )
                    .ok();
                return Ok(());
            }
            let archive_url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2";
            let archive_path = dir.join("sherpa-onnx-pyannote-segmentation-3-0.tar.bz2");
            download_with_progress(
                name.clone(),
                archive_url.to_string(),
                archive_path.clone(),
                6_600_000,
                window.clone(),
            )
            .await?;
            // Extract the tar.bz2
            let status = tokio::process::Command::new("tar")
                .args([
                    "-xjf",
                    archive_path.to_str().unwrap(),
                    "-C",
                    dir.to_str().unwrap(),
                ])
                .status()
                .await
                .map_err(|e| format!("tar failed: {}", e))?;
            if !status.success() {
                return Err("Failed to extract segmentation archive".to_string());
            }
            let _ = std::fs::remove_file(&archive_path);
            window
                .emit(
                    "model-download-progress",
                    serde_json::json!({"model": &name, "progress": 1.0, "status": "complete"}),
                )
                .ok();
            Ok(())
        }
        "sherpa-embedding" => {
            // WeSpeaker CAM++ (English VoxCeleb, large-margin) — SOTA open
            // speaker embedding. The `++` in the filename is a literal part of
            // the URL path (verified to resolve), not URL-encoded.
            let url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_CAM++_LM.onnx";
            download_with_progress(
                name,
                url.to_string(),
                sherpa::embedding_path(),
                29_292_687,
                window,
            )
            .await?;
            // Remove the superseded SpeakerNet file if a prior version left it.
            let _ = std::fs::remove_file(sherpa::legacy_embedding_path());
            Ok(())
        }
        other => Err(format!("Unknown sherpa model: {}", other)),
    }
}

#[tauri::command]
pub async fn download_sherpa_models(window: Window) -> Result<(), String> {
    download_sherpa_model("sherpa-segmentation".to_string(), window.clone()).await?;
    download_sherpa_model("sherpa-embedding".to_string(), window).await?;
    Ok(())
}

#[tauri::command]
pub async fn transcribe_sherpa(
    job: SherpaJob,
    window: Window,
    state: State<'_, AppState>,
) -> Result<AssemblyAIResult, String> {
    if !sherpa::models_ready() {
        return Err("Sherpa-onnx diarization models are not downloaded.".to_string());
    }

    let model = parse_model(&job.model);
    if !transcriber::is_model_downloaded(&model) {
        return Err(format!(
            "Whisper model '{}' is not downloaded.",
            job.model
        ));
    }

    let (cancel_token, _token_guard) = CancelTokenGuard::register(&state, &job.id);

    let sem = state.semaphore.lock().unwrap().clone();
    let _permit = sem
        .acquire_owned()
        .await
        .map_err(|e| format!("Queue error: {}", e))?;

    if cancel_token.is_cancelled() {
        return Err("Cancelled".to_string());
    }

    let audio_path = PathBuf::from(&job.path);
    let file_name = audio_path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    let job_id = job.id.clone();
    let threads = job.threads.unwrap_or(8);

    emit_aai(&window, &job_id, &file_name, 0.02, "loading_model");

    // Look for an existing Whisper SRT for this file + model. If found, skip the
    // (often slow) Whisper inference and just diarize on top of those segments.
    let stem = audio_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let output_dir = job
        .output_dir
        .clone()
        .map(PathBuf::from)
        .unwrap_or_else(|| audio_path.parent().unwrap_or(std::path::Path::new(".")).to_path_buf());
    let existing_srt = output_dir.join(format!("{}_transcription_{}.srt", stem, job.model));

    let whisper_segments: Vec<(f64, f64, String)>;
    let whisper_duration: f64;

    if existing_srt.exists() {
        emit_aai(&window, &job_id, &file_name, 0.65, "reusing existing whisper srt");
        let content = std::fs::read_to_string(&existing_srt)
            .map_err(|e| format!("Failed to read existing SRT: {}", e))?;
        whisper_segments = sherpa::parse_srt(&content);
        if whisper_segments.is_empty() {
            return Err(format!(
                "Existing SRT at {} contained no parseable segments.",
                existing_srt.display()
            ));
        }
        whisper_duration = whisper_segments
            .iter()
            .map(|(_, end, _)| *end)
            .fold(0.0_f64, f64::max);
    } else {
        // No existing SRT — run Whisper.
        let win = window.clone();
        let jid = job_id.clone();
        let fname = file_name.clone();
        let ct = cancel_token.clone();
        let model_for_whisper = model.clone();
        let path_for_whisper = audio_path.clone();
        let audio_secs = transcriber::get_duration(&audio_path).unwrap_or(0.0);
        let model_key = job.model.clone();
        let observed: Arc<Mutex<Option<f64>>> = Arc::new(Mutex::new(None));
        let observed_out = observed.clone();

        let whisper_result = tokio::task::spawn_blocking(move || {
            let transcriber = transcriber::Transcriber::new(&model_for_whisper, threads)?;
            let progress_cb = local_progress_sink(
                win.clone(), jid.clone(), fname.clone(), ct.clone(),
                model_key.clone(), audio_secs, (0.02, 0.70), observed.clone(),
            );
            transcriber.transcribe(&path_for_whisper, Some(progress_cb))
        })
        .await
        .map_err(|e| format!("Whisper task error: {}", e))??;

        if let Some(speed) = *observed_out.lock().unwrap() {
            record_speed(&job.model, speed);
        }

        whisper_segments = whisper_result
            .segments
            .iter()
            .map(|s| (s.start, s.end, s.text.clone()))
            .collect();
        whisper_duration = whisper_result.duration_secs;
    }

    if cancel_token.is_cancelled() {
        return Err("Cancelled".to_string());
    }

    emit_aai(&window, &job_id, &file_name, 0.72, "diarizing");

    // Decode 16kHz mono PCM and run Sherpa diarization
    let path_for_sherpa = audio_path.clone();
    let num_speakers = job.num_speakers;
    let threshold = job.threshold;
    let sherpa_segs = tokio::task::spawn_blocking(move || -> Result<Vec<sherpa::Segment>, String> {
        let pcm = transcriber::audio_to_pcm(&path_for_sherpa)?;
        sherpa::diarize(&pcm, num_speakers, threshold)
    })
    .await
    .map_err(|e| format!("Sherpa task error: {}", e))??;

    if cancel_token.is_cancelled() {
        return Err("Cancelled".to_string());
    }

    emit_aai(&window, &job_id, &file_name, 0.92, "merging");

    // Merge: assign each Whisper segment to its dominant Sherpa speaker, then
    // collapse consecutive same-speaker fragments into one turn per paragraph.
    let merged = sherpa::assign_speakers_to_segments(&whisper_segments, &sherpa_segs);
    let merged = sherpa::coalesce_by_speaker(&merged);

    let srt_path = output_dir.join(format!("{}.diarized.sherpa.srt", stem));
    let txt_path = output_dir.join(format!("{}.diarized.sherpa.txt", stem));
    let json_path = output_dir.join(format!("{}.diarized.sherpa.json", stem));

    std::fs::write(&srt_path, sherpa::segments_to_srt(&merged))
        .map_err(|e| format!("Failed to write SRT: {}", e))?;
    std::fs::write(&txt_path, sherpa::segments_to_text(&merged))
        .map_err(|e| format!("Failed to write TXT: {}", e))?;
    let json_value = sherpa::segments_to_aai_json(&merged, whisper_duration, &job.model, num_speakers, threshold);
    std::fs::write(
        &json_path,
        serde_json::to_string_pretty(&json_value).unwrap_or_default(),
    )
    .map_err(|e| format!("Failed to write JSON: {}", e))?;

    let speakers: std::collections::HashSet<String> =
        merged.iter().map(|(_, _, _, sp)| sp.clone()).collect();

    emit_aai(&window, &job_id, &file_name, 1.0, "complete");

    Ok(AssemblyAIResult {
        transcript_id: String::new(),
        srt_path: srt_path.to_string_lossy().to_string(),
        json_path: json_path.to_string_lossy().to_string(),
        txt_path: txt_path.to_string_lossy().to_string(),
        speaker_count: speakers.len(),
        duration_secs: Some(whisper_duration),
    })
}

// ----- Parakeet (local) transcription engine -----

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParakeetJob {
    pub id: String,
    pub path: String,
    pub output_format: String,
    pub output_dir: Option<String>,
    pub threads: Option<i32>,
}

#[tauri::command]
pub fn parakeet_model_ready() -> bool {
    parakeet::model_ready()
}

#[tauri::command]
pub fn list_parakeet_models() -> Vec<SherpaModelInfo> {
    // Reuse SherpaModelInfo shape — the Models manager renders both the same way.
    let dir = parakeet::model_dir();
    let files = [
        parakeet::encoder_path(),
        parakeet::decoder_path(),
        parakeet::joiner_path(),
        parakeet::tokens_path(),
    ];
    let downloaded = files.iter().all(|p| p.exists()) && parakeet::silero_vad_path().exists();
    let size_bytes: u64 = files
        .iter()
        .chain(std::iter::once(&parakeet::silero_vad_path()))
        .map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .sum();
    let _ = dir;
    vec![SherpaModelInfo {
        name: "parakeet".to_string(),
        display_name: "Parakeet TDT 0.6b v2 (~482 MB, English)".to_string(),
        downloaded,
        size_bytes,
        expected_bytes: 482_000_000,
    }]
}

#[tauri::command]
pub async fn download_parakeet_model(window: Window) -> Result<(), String> {
    let name = "parakeet".to_string();

    // 1. Silero VAD (shared, lives in the Whisper models dir). Small; fetch only
    //    if missing so existing installs don't re-download it.
    let vad_path = parakeet::silero_vad_path();
    if !vad_path.exists() {
        let vad_url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad_v5.onnx";
        download_with_progress(
            "parakeet-vad".to_string(),
            vad_url.to_string(),
            vad_path,
            2_327_524,
            window.clone(),
        )
        .await?;
    }

    // 2. Parakeet ASR tarball — download + extract (mirrors download_sherpa_model).
    if parakeet::encoder_path().exists()
        && parakeet::decoder_path().exists()
        && parakeet::joiner_path().exists()
        && parakeet::tokens_path().exists()
    {
        window
            .emit(
                "model-download-progress",
                serde_json::json!({"model": &name, "progress": 1.0, "status": "complete"}),
            )
            .ok();
        return Ok(());
    }

    let dir = parakeet::models_dir();
    let archive_url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2";
    let archive_path = dir.join("sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2");
    download_with_progress(
        name.clone(),
        archive_url.to_string(),
        archive_path.clone(),
        482_000_000,
        window.clone(),
    )
    .await?;

    let status = tokio::process::Command::new("tar")
        .args([
            "-xjf",
            archive_path.to_str().unwrap(),
            "-C",
            dir.to_str().unwrap(),
        ])
        .status()
        .await
        .map_err(|e| format!("tar failed: {}", e))?;
    if !status.success() {
        return Err("Failed to extract Parakeet archive".to_string());
    }
    let _ = std::fs::remove_file(&archive_path);

    window
        .emit(
            "model-download-progress",
            serde_json::json!({"model": &name, "progress": 1.0, "status": "complete"}),
        )
        .ok();
    Ok(())
}

#[tauri::command]
pub async fn transcribe_parakeet(
    job: ParakeetJob,
    window: Window,
    state: State<'_, AppState>,
) -> Result<TranscriptionResult, String> {
    if !parakeet::model_ready() {
        return Err("Parakeet model is not downloaded. Use the Models manager first.".to_string());
    }

    let (cancel_token, _token_guard) = CancelTokenGuard::register(&state, &job.id);

    let sem = state.semaphore.lock().unwrap().clone();
    let _permit = sem
        .acquire_owned()
        .await
        .map_err(|e| format!("Queue error: {}", e))?;

    if cancel_token.is_cancelled() {
        return Err("Cancelled".to_string());
    }

    let audio_path = PathBuf::from(&job.path);
    let job_id = job.id.clone();
    let file_name = audio_path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    let threads = job.threads.unwrap_or(8);

    window
        .emit(
            "transcription-progress",
            TranscriptionProgress {
                job_id: job_id.clone(),
                file: file_name.clone(),
                progress: 0.0,
                status: "loading_model".to_string(),
                speed: None,
            },
        )
        .ok();

    let win = window.clone();
    let jid = job_id.clone();
    let fname = file_name.clone();
    let ct = cancel_token.clone();
    let path_for_parakeet = audio_path.clone();
    let audio_secs = transcriber::get_duration(&audio_path).unwrap_or(0.0);
    let observed: Arc<Mutex<Option<f64>>> = Arc::new(Mutex::new(None));
    let observed_out = observed.clone();

    let result = tokio::task::spawn_blocking(move || {
        let progress_cb = local_progress_sink(
            win.clone(), jid.clone(), fname.clone(), ct.clone(),
            "parakeet".to_string(), audio_secs, (0.0, 1.0), observed.clone(),
        );
        parakeet::transcribe(&path_for_parakeet, threads, &ct, Some(progress_cb))
    })
    .await
    .map_err(|e| format!("Task error: {}", e))??;

    if let Some(speed) = *observed_out.lock().unwrap() {
        record_speed("parakeet", speed);
    }

    if cancel_token.is_cancelled() {
        return Err("Cancelled".to_string());
    }

    // Save output, reusing the Whisper writers and naming convention.
    let output_dir = job
        .output_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(&job.path).parent().unwrap().to_path_buf());
    let stem = PathBuf::from(&job.path)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();

    let formats: Vec<&str> = if job.output_format == "all" {
        vec!["txt", "srt", "vtt", "json"]
    } else {
        job.output_format.split(',').map(|s| s.trim()).collect()
    };

    // An .m4b audiobook states its own chapters; interleaving them into the
    // plain-text transcript costs nothing and makes a multi-hour book readable.
    let embedded_chapters: Vec<(String, f64)> = mp4_chapters::read_chapters(std::path::Path::new(&audio_path))
        .into_iter()
        .map(|c| (c.title, c.start_secs))
        .collect();

    for fmt in &formats {
        let ext = *fmt;
        let out_path = output_dir.join(format!("{}_transcription_parakeet.{}", stem, ext));
        let content = match ext {
            "srt" => transcriber::to_srt(&result),
            "vtt" => transcriber::to_vtt(&result),
            "json" => serde_json::to_string_pretty(&result).unwrap_or_default(),
            _ => transcriber::to_chaptered_text(&result, &embedded_chapters),
        };
        std::fs::write(&out_path, content)
            .map_err(|e| format!("Failed to write {}: {}", out_path.display(), e))?;
    }

    window
        .emit(
            "transcription-progress",
            TranscriptionProgress {
                job_id: job_id.clone(),
                file: file_name,
                progress: 1.0,
                status: "complete".to_string(),
                speed: None,
            },
        )
        .ok();

    Ok(result)
}

// ----- Parakeet + Sherpa (local diarization) -----
//
// Same shape as transcribe_sherpa, but the transcript comes from Parakeet
// instead of Whisper. Parakeet beats Whisper on conversational audio — exactly
// the kind of audio you diarize — so this gives better diarized transcripts.
// Sherpa still provides the speaker labels; the merge/coalesce logic is shared.

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParakeetSherpaJob {
    pub id: String,
    pub path: String,
    pub output_dir: Option<String>,
    pub threads: Option<i32>,
    #[serde(default)]
    pub num_speakers: i32,
    #[serde(default = "default_sherpa_threshold")]
    pub threshold: f32,
}

#[tauri::command]
pub async fn transcribe_parakeet_sherpa(
    job: ParakeetSherpaJob,
    window: Window,
    state: State<'_, AppState>,
) -> Result<AssemblyAIResult, String> {
    if !parakeet::model_ready() {
        return Err("Parakeet model is not downloaded. Use the Models manager first.".to_string());
    }
    if !sherpa::models_ready() {
        return Err("Sherpa-onnx diarization models are not downloaded.".to_string());
    }

    let (cancel_token, _token_guard) = CancelTokenGuard::register(&state, &job.id);

    let sem = state.semaphore.lock().unwrap().clone();
    let _permit = sem
        .acquire_owned()
        .await
        .map_err(|e| format!("Queue error: {}", e))?;

    if cancel_token.is_cancelled() {
        return Err("Cancelled".to_string());
    }

    let audio_path = PathBuf::from(&job.path);
    let file_name = audio_path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    let job_id = job.id.clone();
    let threads = job.threads.unwrap_or(8);
    let num_speakers = job.num_speakers;
    let threshold = job.threshold;

    emit_aai(&window, &job_id, &file_name, 0.02, "loading_model");

    let stem = audio_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let output_dir = job
        .output_dir
        .clone()
        .map(PathBuf::from)
        .unwrap_or_else(|| audio_path.parent().unwrap_or(std::path::Path::new(".")).to_path_buf());

    // If a previous Parakeet transcription SRT is on disk, reuse it and skip the
    // (slow) ASR pass — only the diarization needs to run. Mirrors how the
    // Whisper+Sherpa engine reuses an existing Whisper SRT.
    let existing_srt = output_dir.join(format!("{}_transcription_parakeet.srt", stem));

    let fname = file_name.clone();
    let ct = cancel_token.clone();
    let path_for_job = audio_path.clone();
    let reuse_srt = existing_srt.exists();
    let audio_secs = transcriber::get_duration(&audio_path).unwrap_or(0.0);
    let observed: Arc<Mutex<Option<f64>>> = Arc::new(Mutex::new(None));
    let observed_out = observed.clone();
    // One sink for both stages: sharing it keeps a single `Pacer`, so the
    // decode it times is the same one weighed against the ASR that follows.
    let progress_sink = local_progress_sink(
        window.clone(), job_id.clone(), file_name.clone(), cancel_token.clone(),
        "parakeet".to_string(), audio_secs, (0.02, 0.70), observed,
    );

    // Decode once, then run Parakeet (unless reusing an SRT) and Sherpa on the
    // same PCM — avoids decoding the file twice.
    let (transcript_segments, audio_duration, sherpa_segs) =
        tokio::task::spawn_blocking(move || -> Result<_, String> {
            let pcm =
                transcriber::audio_to_pcm_with_progress(&path_for_job, Some(progress_sink.clone()))?;
            let duration = pcm.len() as f64 / 16000.0;

            let segments: Vec<(f64, f64, String)>;
            if reuse_srt {
                let content = std::fs::read_to_string(&existing_srt)
                    .map_err(|e| format!("Failed to read existing SRT: {}", e))?;
                segments = sherpa::parse_srt(&content);
                if segments.is_empty() {
                    return Err(format!(
                        "Existing SRT at {} contained no parseable segments.",
                        existing_srt.display()
                    ));
                }
            } else {
                let result = parakeet::transcribe_pcm(
                    &pcm, fname.clone(), threads, &ct, Some(progress_sink.clone()),
                )?;
                segments = result
                    .segments
                    .iter()
                    .map(|s| (s.start, s.end, s.text.clone()))
                    .collect();
            }

            if ct.is_cancelled() {
                return Err("Cancelled".to_string());
            }

            let segs = sherpa::diarize(&pcm, num_speakers, threshold)?;
            Ok((segments, duration, segs))
        })
        .await
        .map_err(|e| format!("Task error: {}", e))??;

    if cancel_token.is_cancelled() {
        return Err("Cancelled".to_string());
    }

    // Only a real ASR pass measures anything; a reused SRT skipped it.
    if !reuse_srt {
        if let Some(speed) = *observed_out.lock().unwrap() {
            record_speed("parakeet", speed);
        }
    }

    emit_aai(&window, &job_id, &file_name, 0.92, "merging");

    let merged = sherpa::assign_speakers_to_segments(&transcript_segments, &sherpa_segs);
    let merged = sherpa::coalesce_by_speaker(&merged);

    let srt_path = output_dir.join(format!("{}.diarized.parakeet-sherpa.srt", stem));
    let txt_path = output_dir.join(format!("{}.diarized.parakeet-sherpa.txt", stem));
    let json_path = output_dir.join(format!("{}.diarized.parakeet-sherpa.json", stem));

    std::fs::write(&srt_path, sherpa::segments_to_srt(&merged))
        .map_err(|e| format!("Failed to write SRT: {}", e))?;
    std::fs::write(&txt_path, sherpa::segments_to_text(&merged))
        .map_err(|e| format!("Failed to write TXT: {}", e))?;
    let json_value =
        sherpa::segments_to_aai_json(&merged, audio_duration, "parakeet", num_speakers, threshold);
    std::fs::write(
        &json_path,
        serde_json::to_string_pretty(&json_value).unwrap_or_default(),
    )
    .map_err(|e| format!("Failed to write JSON: {}", e))?;

    let speakers: std::collections::HashSet<String> =
        merged.iter().map(|(_, _, _, sp)| sp.clone()).collect();

    emit_aai(&window, &job_id, &file_name, 1.0, "complete");

    Ok(AssemblyAIResult {
        transcript_id: String::new(),
        srt_path: srt_path.to_string_lossy().to_string(),
        json_path: json_path.to_string_lossy().to_string(),
        txt_path: txt_path.to_string_lossy().to_string(),
        speaker_count: speakers.len(),
        duration_secs: Some(audio_duration),
    })
}

#[cfg(test)]
mod pacer_tests {
    use super::{Pacer, DEFAULT_DECODE_SHARE};

    /// One hour of audio, decoded at 100x realtime (36 s) and transcribed at
    /// 10x (360 s): decode is a tenth of the work, so it should get about a
    /// tenth of the bar.
    #[test]
    fn weights_the_split_by_measured_cost() {
        let mut pacer = Pacer::new(3600.0, Some(10.0), (0.0, 1.0));
        // Half the decode done after 18 s => 100x realtime.
        let (bar, speed) = pacer.update(0.5, true, 18.0);
        assert_eq!(speed.map(|s| s.round()), Some(100.0));
        let share = pacer.share;
        assert!((share - 0.0909).abs() < 0.005, "share was {share}");
        assert!((bar - 0.5 * share).abs() < 1e-6);
    }

    #[test]
    fn falls_back_to_the_constant_without_a_prior_measurement() {
        let mut pacer = Pacer::new(3600.0, None, (0.0, 1.0));
        pacer.update(0.5, true, 18.0);
        assert_eq!(pacer.share, DEFAULT_DECODE_SHARE);
    }

    #[test]
    fn transcription_spans_the_rest_of_the_bar() {
        let mut pacer = Pacer::new(3600.0, Some(10.0), (0.0, 1.0));
        pacer.update(1.0, true, 36.0);
        let share = pacer.share;
        let (bar, _) = pacer.update(0.5, false, 180.0);
        assert!((bar - (share + 0.5 * (1.0 - share))).abs() < 1e-6);
        let (done, _) = pacer.update(1.0, false, 360.0);
        assert!((done - 1.0).abs() < 1e-6);
    }

    #[test]
    fn never_walks_backwards_when_the_estimate_refines() {
        let mut pacer = Pacer::new(3600.0, Some(10.0), (0.0, 1.0));
        // An early, wildly pessimistic decode rate inflates decode's share...
        let (first, _) = pacer.update(0.10, true, 60.0);
        // ...then the decode turns out to be much faster, shrinking it.
        let (second, _) = pacer.update(0.20, true, 62.0);
        assert!(pacer.share < 0.5);
        assert!(second >= first, "bar went backwards: {first} -> {second}");
    }

    #[test]
    fn stays_inside_its_band() {
        let mut pacer = Pacer::new(3600.0, Some(10.0), (0.02, 0.70));
        let (start, _) = pacer.update(0.0, true, 0.0);
        assert!(start >= 0.02);
        let (end, _) = pacer.update(1.0, false, 360.0);
        assert!((end - 0.70).abs() < 1e-6, "ended at {end}");
    }

    #[test]
    fn withholds_the_multiplier_until_the_sample_is_long_enough() {
        let mut pacer = Pacer::new(3600.0, Some(10.0), (0.0, 1.0));
        assert_eq!(pacer.update(0.01, true, 0.2).1, None);
        assert_eq!(pacer.update(0.5, false, 0.4).1, None);
        assert!(pacer.update(0.5, false, 180.0).1.is_some());
    }

    #[test]
    fn reports_nothing_when_the_duration_is_unknown() {
        let mut pacer = Pacer::new(0.0, Some(10.0), (0.0, 1.0));
        let (bar, speed) = pacer.update(0.5, true, 10.0);
        assert_eq!(speed, None);
        // Still paces the bar off the fallback share.
        assert!((bar - 0.5 * DEFAULT_DECODE_SHARE).abs() < 1e-6);
    }
}
