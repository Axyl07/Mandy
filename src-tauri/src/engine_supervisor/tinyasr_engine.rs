//! Pure-Rust Telegram TinyASR inference adapter running inside the isolated
//! transcription worker process.
//!
//! Translates Mandy's `transcribe_cpp` protocol (`LoadedInfo`, `RunOptions`,
//! `Transcript`, `StreamUpdate`, `StreamText`) directly onto `tinyasr`'s
//! streaming [`tinyasr::Session`] and constant-RAM batch
//! [`tinyasr::Transcription`] APIs with native vocabulary context biasing.

use super::protocol::LoadedInfo;
use crate::tinyasr_models::TINYASR_VAD_LOCAL_NAME;
use std::path::Path;
use std::sync::{mpsc, Arc};
use transcribe_cpp::{
    Capabilities, RunOptions, StreamText, StreamUpdate, TimestampKind, Transcript,
};

pub struct TinyAsrEngine {
    models: Arc<tinyasr::Models>,
}

impl TinyAsrEngine {
    /// Load an uncompressed `.tzf` TinyASR pack and its sibling `silero_vad.onnx`.
    pub fn load(path: &Path) -> Result<(Self, LoadedInfo), String> {
        let vad_path = path
            .parent()
            .map(|p| p.join(TINYASR_VAD_LOCAL_NAME))
            .ok_or_else(|| format!("Invalid TinyASR model path: {:?}", path))?;

        if !vad_path.is_file() {
            return Err(format!(
                "TinyASR Silero VAD file missing at {:?}; re-download the TinyASR pack",
                vad_path
            ));
        }

        let mut models = tinyasr::Models::load_file(path, &vad_path)
            .map_err(|e| format!("Failed to load TinyASR model {:?}: {e}", path))?;

        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4))
            .unwrap_or(2);
        models.set_threads(threads);

        let languages: Vec<String> = models
            .langs()
            .into_iter()
            .map(canonical_handy_lang)
            .collect();

        let variant = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("tinyasr")
            .to_string();

        let info = LoadedInfo {
            arch: "tinyasr".to_string(),
            variant,
            backend: "tinyasr-cpu".to_string(),
            device: format!("CPU (TinyASR SIMD, {threads}T)"),
            device_uuid: None,
            on_gpu: false,
            capabilities: Capabilities {
                native_sample_rate: tinyasr::SAMPLE_RATE as i32,
                languages,
                translate_target_languages: Vec::new(),
                max_timestamp_kind: TimestampKind::Word,
                supports_language_detect: false,
                supports_translate: false,
                supports_streaming: true,
                supports_spec_decode: false,
                max_audio_ms: 0,
            },
            supports_initial_prompt: false,
            supports_long_form: true,
            supports_vocabulary: true,
        };

        Ok((
            Self {
                models: Arc::new(models),
            },
            info,
        ))
    }

    /// Run full-context chunked batch transcription over `pcm` (16 kHz mono f32).
    pub fn run(&self, pcm: &[f32], options: &RunOptions) -> Result<Transcript, String> {
        let lang = resolve_tinyasr_lang(&self.models, options.language.as_deref())?;
        let mut tr = tinyasr::Transcription::new(&self.models, &lang, tinyasr::DEFAULT_BEAM)?;

        if !options.vocabulary.is_empty() {
            let phrases: Vec<&str> = options
                .vocabulary
                .iter()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect();
            if !phrases.is_empty() {
                tr.set_context_phrases(&phrases, tinyasr::DEFAULT_CONTEXT_SCORE);
            }
        }

        tr.push(pcm);
        tr.finish();

        let mut words = Vec::new();
        for piece in tr {
            words.extend(piece);
        }

        let text = format_words(&words);
        Ok(Transcript {
            raw_text: text.clone(),
            text,
            language: Some(canonical_handy_lang(&lang)),
            timestamp_kind: TimestampKind::None,
            ..Default::default()
        })
    }

    /// Begin a live streaming session with incremental partial + committed updates.
    pub fn stream(&self, options: &RunOptions) -> Result<TinyAsrStream<'_>, String> {
        let lang = resolve_tinyasr_lang(&self.models, options.language.as_deref())?;
        let mut session = tinyasr::Session::new(&self.models, &lang, tinyasr::Options::default())?;

        if !options.vocabulary.is_empty() {
            let phrases: Vec<&str> = options
                .vocabulary
                .iter()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect();
            if !phrases.is_empty() {
                session.set_context_phrases(&phrases, tinyasr::DEFAULT_CONTEXT_SCORE);
            }
        }

        Ok(TinyAsrStream {
            session,
            lang: canonical_handy_lang(&lang),
            committed_words: Vec::new(),
            tentative_words: Vec::new(),
            last_committed: String::new(),
            last_tentative: String::new(),
            revision: 0,
            input_samples: 0,
        })
    }

    /// Begin an owned in-process live streaming session backed by a lightweight
    /// dedicated thread holding an `Arc<tinyasr::Models>` (zero `unsafe`, zero
    /// child-process spawn, zero stdin/stdout IPC serialization).
    pub fn start_owned_stream(&self, options: &RunOptions) -> Result<OwnedTinyAsrStream, String> {
        let lang = resolve_tinyasr_lang(&self.models, options.language.as_deref())?;
        let vocab: Vec<String> = options
            .vocabulary
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        let models = Arc::clone(&self.models);
        let (cmd_tx, cmd_rx) = mpsc::channel::<TinyStreamCmd>();
        let (init_tx, init_rx) = mpsc::channel::<Result<(), String>>();

        let handle = std::thread::Builder::new()
            .name("tinyasr-stream".into())
            .spawn(move || {
                let mut session =
                    match tinyasr::Session::new(&models, &lang, tinyasr::Options::default()) {
                        Ok(s) => s,
                        Err(e) => {
                            let _ = init_tx.send(Err(e.to_string()));
                            return;
                        }
                    };
                if !vocab.is_empty() {
                    let refs: Vec<&str> = vocab.iter().map(String::as_str).collect();
                    session.set_context_phrases(&refs, tinyasr::DEFAULT_CONTEXT_SCORE);
                }
                let _ = init_tx.send(Ok(()));

                let mut stream = TinyAsrStream {
                    session,
                    lang: canonical_handy_lang(&lang),
                    committed_words: Vec::new(),
                    tentative_words: Vec::new(),
                    last_committed: String::new(),
                    last_tentative: String::new(),
                    revision: 0,
                    input_samples: 0,
                };

                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        TinyStreamCmd::Feed(pcm, reply) => {
                            let res = stream.feed(&pcm);
                            let _ = reply.send(res);
                        }
                        TinyStreamCmd::Finalize(want_language, reply) => {
                            let res = stream.finalize(want_language);
                            let _ = reply.send(res);
                            break;
                        }
                        TinyStreamCmd::Cancel => break,
                    }
                }
            })
            .map_err(|e| format!("Failed to spawn TinyASR stream thread: {e}"))?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(OwnedTinyAsrStream {
                tx: cmd_tx,
                handle: Some(handle),
            }),
            Ok(Err(e)) => {
                let _ = handle.join();
                Err(e)
            }
            Err(_) => {
                let _ = handle.join();
                Err("TinyASR stream thread exited during initialization".to_string())
            }
        }
    }
}

enum TinyStreamCmd {
    Feed(Vec<f32>, mpsc::Sender<(StreamUpdate, Option<StreamText>)>),
    Finalize(
        bool,
        mpsc::Sender<(StreamUpdate, StreamText, Option<String>)>,
    ),
    Cancel,
}

pub struct OwnedTinyAsrStream {
    tx: mpsc::Sender<TinyStreamCmd>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl OwnedTinyAsrStream {
    pub fn feed(&self, pcm: Vec<f32>) -> Result<(StreamUpdate, Option<StreamText>), String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(TinyStreamCmd::Feed(pcm, reply_tx))
            .map_err(|_| "TinyASR stream channel closed".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "TinyASR stream ended during feed".to_string())
    }

    pub fn finalize(
        mut self,
        want_language: bool,
    ) -> Result<(StreamUpdate, StreamText, Option<String>), String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(TinyStreamCmd::Finalize(want_language, reply_tx))
            .map_err(|_| "TinyASR stream channel closed".to_string())?;
        let res = reply_rx
            .recv()
            .map_err(|_| "TinyASR stream ended during finalize".to_string());
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        res
    }
}

impl Drop for OwnedTinyAsrStream {
    fn drop(&mut self) {
        let _ = self.tx.send(TinyStreamCmd::Cancel);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub struct TinyAsrStream<'m> {
    session: tinyasr::Session<'m>,
    lang: String,
    committed_words: Vec<tinyasr::Word>,
    tentative_words: Vec<tinyasr::Word>,
    last_committed: String,
    last_tentative: String,
    revision: i32,
    input_samples: usize,
}

impl<'m> TinyAsrStream<'m> {
    pub fn feed(&mut self, pcm: &[f32]) -> (StreamUpdate, Option<StreamText>) {
        self.input_samples += pcm.len();
        let events = self.session.push(pcm);
        self.apply_events(events);

        let committed = format_words(&self.committed_words);
        let tentative = format_words(&self.tentative_words);
        let committed_changed = committed != self.last_committed;
        let tentative_changed = tentative != self.last_tentative;
        let changed = committed_changed || tentative_changed;

        if changed {
            self.revision += 1;
            self.last_committed = committed.clone();
            self.last_tentative = tentative.clone();
        }

        let input_ms = (self.input_samples as i64 * 1000) / (tinyasr::SAMPLE_RATE as i64);
        let update = StreamUpdate {
            result_changed: changed,
            is_final: false,
            revision: self.revision,
            input_received_ms: input_ms,
            audio_committed_ms: input_ms,
            buffered_ms: 0,
            committed_changed,
            tentative_changed,
        };

        let text = changed.then(|| StreamText {
            full: join_committed_tentative(&committed, &tentative),
            committed,
            tentative,
        });

        (update, text)
    }

    pub fn finalize(mut self, want_language: bool) -> (StreamUpdate, StreamText, Option<String>) {
        let events = self.session.finish();
        self.apply_events(events);
        self.tentative_words.clear();

        let committed = format_words(&self.committed_words);
        let committed_changed = committed != self.last_committed;
        let tentative_changed = !self.last_tentative.is_empty();
        if committed_changed || tentative_changed {
            self.revision += 1;
        }

        let input_ms = (self.input_samples as i64 * 1000) / (tinyasr::SAMPLE_RATE as i64);
        let update = StreamUpdate {
            result_changed: committed_changed || tentative_changed,
            is_final: true,
            revision: self.revision,
            input_received_ms: input_ms,
            audio_committed_ms: input_ms,
            buffered_ms: 0,
            committed_changed,
            tentative_changed,
        };

        let text = StreamText {
            full: committed.clone(),
            committed,
            tentative: String::new(),
        };
        let language = want_language.then_some(self.lang);
        (update, text, language)
    }

    fn apply_events(&mut self, events: Vec<tinyasr::Event>) {
        for event in events {
            match event {
                tinyasr::Event::Commit(words) => {
                    self.committed_words.extend(words);
                }
                tinyasr::Event::Replace(words) => {
                    self.committed_words = words;
                    self.tentative_words.clear();
                }
                tinyasr::Event::Partial { open, tail } => {
                    self.tentative_words = open;
                    self.tentative_words.extend(tail);
                }
                tinyasr::Event::Eou { .. } => {}
            }
        }
    }
}

/// Map a Handy/Mandy ISO language code (e.g. `"en"`, `"nb"`, `"nn"`, `"zh"`)
/// onto one of the exact language codes embedded in the loaded `.tzf` model.
fn resolve_tinyasr_lang(
    models: &tinyasr::Models,
    requested: Option<&str>,
) -> Result<String, String> {
    let available = models.langs();
    let fallback = available
        .first()
        .copied()
        .ok_or_else(|| "TinyASR model advertises no languages".to_string())?;

    let Some(req) = requested.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(fallback.to_string());
    };

    if let Some(code) = match_lang_code(&available, req) {
        return Ok(code.to_string());
    }

    // Bridge Mandy canonical ISO codes to TinyASR's script/variant codes.
    let alias = match req.to_ascii_lowercase().as_str() {
        "nb" | "no" => Some("no-Bokmål"),
        "nn" => Some("no-Nynorsk"),
        "zh" => Some("zh-Hans"),
        _ => None,
    };
    if let Some(alias) = alias {
        if let Some(code) = match_lang_code(&available, alias) {
            return Ok(code.to_string());
        }
    }

    Ok(fallback.to_string())
}

fn match_lang_code<'a>(available: &[&'a str], requested: &str) -> Option<&'a str> {
    let eq_code = |a: &str, b: &str| {
        a.len() == b.len()
            && a.bytes().zip(b.bytes()).all(|(x, y)| {
                x.eq_ignore_ascii_case(&y) || (matches!(x, b'-' | b'_') && matches!(y, b'-' | b'_'))
            })
    };
    available
        .iter()
        .copied()
        .find(|c| eq_code(c, requested))
        .or_else(|| {
            let req_base = requested.split(['-', '_']).next().unwrap_or(requested);
            available.iter().copied().find(|c| {
                c.split(['-', '_'])
                    .next()
                    .is_some_and(|b| eq_code(b, req_base))
            })
        })
}

/// Normalize TinyASR's script-qualified codes (`zh-Hans`, `no-Bokmål`, `hi-Deva`)
/// into Mandy's canonical ISO codes (`zh`, `nb`, `hi`).
fn canonical_handy_lang(code: &str) -> String {
    let lower = code.to_ascii_lowercase();
    if lower.starts_with("no-nynorsk") {
        return "nn".to_string();
    }
    if lower.starts_with("no-") || lower == "no" {
        return "nb".to_string();
    }
    let base = code.split(['-', '_']).next().unwrap_or(code);
    crate::managers::model::canonical_language_code(base).to_string()
}

/// Join [`tinyasr::Word`] tokens respecting each word's `join` flag (no leading
/// space for CJK characters, Khmer syllables, or attached punctuation).
pub fn format_words(words: &[tinyasr::Word]) -> String {
    let mut out = String::new();
    for word in words {
        let piece = word.text.as_str();
        if piece.is_empty() {
            continue;
        }
        if !out.is_empty() && !word.join && !out.ends_with('\n') && !piece.starts_with('\n') {
            out.push(' ');
        }
        out.push_str(piece);
    }
    out.trim().to_string()
}

fn join_committed_tentative(committed: &str, tentative: &str) -> String {
    match (committed.is_empty(), tentative.is_empty()) {
        (true, _) => tentative.to_string(),
        (_, true) => committed.to_string(),
        (false, false) => format!("{committed} {tentative}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(text: &str, join: bool) -> tinyasr::Word {
        tinyasr::Word {
            text: text.to_string(),
            start: 0.0,
            end: 0.2,
            join,
        }
    }

    #[test]
    fn format_words_handles_latin_and_joined_scripts() {
        let latin = vec![w("Hello,", false), w("world!", false)];
        assert_eq!(format_words(&latin), "Hello, world!");

        let cjk = vec![w("你", true), w("好", true), w("世界", true)];
        assert_eq!(format_words(&cjk), "你好世界");

        let mixed = vec![w("Using", false), w("TinyASR", false), w(".", true)];
        assert_eq!(format_words(&mixed), "Using TinyASR.");
    }

    #[test]
    fn match_lang_code_matches_exact_and_variant_prefixes() {
        let codes = ["en", "ru", "uk"];
        assert_eq!(match_lang_code(&codes, "en"), Some("en"));
        assert_eq!(match_lang_code(&codes, "en-US"), Some("en"));
        assert_eq!(match_lang_code(&codes, "de"), None);

        let nordic = ["nl", "sv", "no-Bokmål", "no-Nynorsk"];
        assert_eq!(match_lang_code(&nordic, "no-Bokmål"), Some("no-Bokmål"));
        assert_eq!(canonical_handy_lang("no-Bokmål"), "nb");
        assert_eq!(canonical_handy_lang("no-Nynorsk"), "nn");
        assert_eq!(canonical_handy_lang("zh-Hans"), "zh");
        assert_eq!(canonical_handy_lang("hi-Deva"), "hi");
    }
}
