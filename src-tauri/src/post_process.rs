//! ASR-agnostic Stage-2 dictation cleanup pipeline.
//!
//! Regardless of which ASR engine/model produced the raw transcript
//! (`Qwen3-ASR-0.6B`, `Parakeet`, `Whisper`, etc.), Stage 2 runs the exact same
//! prompt assembly, personal dictionary & spoken-to-written mapping injection,
//! local `llama-server` execution (with KV-cache prefix reuse and thinking
//! disabled), and optional cloud failover.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use crate::apple_intelligence;
use crate::context::{self, ContextCapture};
use crate::llm_client::{self, ChatCompletionOptions};
use crate::managers::local_llm::LocalLlmManager;
use crate::settings::{
    AppSettings, DictionaryMapping, LocalLlmMode, PostProcessProvider,
    APPLE_INTELLIGENCE_PROVIDER_ID, LOCAL_LLM_PROVIDER_ID,
};
use log::{debug, error, info, warn};
use once_cell::sync::Lazy;
use regex::Regex;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Manager};

const TRANSCRIPTION_FIELD: &str = "transcription";

/// ASR-agnostic input to Stage-2 post-processing.
/// Carries optional Tier-2 desktop context (active app, style profile, visible screen
/// snippet, and selected text for Command/Edit Mode) without coupling to any ASR backend.
pub struct PostProcessRequest<'a> {
    pub raw_transcript: &'a str,
    pub custom_words: &'a [String],
    pub dictionary_mappings: &'a [DictionaryMapping],
    pub context: Option<&'a ContextCapture>,
}

/// Outcome of Stage-2 post-processing.
#[derive(Debug, PartialEq, Eq)]
pub enum PostProcessOutcome {
    /// Transcript was blank; no LLM call needed.
    Skipped,
    /// Stage 2 succeeded with cleaned text.
    Done(String),
    /// Stage 2 could not run or returned empty; caller falls back to deterministic cleanup.
    Failed,
}

/// Strip invisible Unicode characters that some LLMs insert.
pub fn strip_invisible_chars(s: &str) -> String {
    s.replace(['\u{200B}', '\u{200C}', '\u{200D}', '\u{FEFF}'], "")
}

/// Strip a leading `<think>...</think>` block if a reasoning model emits one.
pub fn strip_think_block(s: &str) -> &str {
    if let Some(rest) = s.trim_start().strip_prefix("<think>") {
        if let Some(end) = rest.find("</think>") {
            return rest[end + "</think>".len()..].trim_start();
        }
    }
    s
}

/// Strip accidental `<transcript>...</transcript>` wrapper if a small model echoes
/// our input delimiter tags.
pub fn strip_transcript_delimiters(s: &str) -> &str {
    let trimmed = s.trim();
    if let Some(inner) = trimmed
        .strip_prefix("<transcript>")
        .and_then(|rest| rest.strip_suffix("</transcript>"))
    {
        return inner.trim();
    }
    trimmed
}

/// Sanitize raw LLM text output before pasting.
pub fn sanitize_llm_output(raw: &str) -> String {
    let without_think = strip_think_block(raw);
    let without_tags = strip_transcript_delimiters(without_think);
    strip_invisible_chars(without_tags)
        .trim()
        .lines()
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn is_blank_transcription(transcription: &str) -> bool {
    transcription.trim().is_empty()
}

/// Compute a safe upper bound on output tokens relative to input length (and
/// optional selected text in Command/Edit Mode) so a small 3B-4B model can never
/// ramble or loop on short dictations while still having room to rewrite long selections.
pub fn dynamic_max_tokens(raw_transcript: &str, selected_text: Option<&str>) -> u32 {
    let transcript_words = raw_transcript.split_whitespace().count() as u32;
    let selected_words = selected_text
        .map(|s| s.split_whitespace().count() as u32)
        .unwrap_or(0);
    let budget = if selected_words > 0 {
        selected_words
            .saturating_mul(3)
            .saturating_add(transcript_words.saturating_mul(2))
            .saturating_add(128)
    } else {
        transcript_words.saturating_mul(3).saturating_add(96)
    };
    budget.clamp(128, 2048)
}

/// Build the static, KV-cacheable system prompt combining the user's prompt
/// instructions and the Personal Dictionary (canonical terms + spoken->written
/// mappings). Placing all static content in `system` and the changing
/// `<transcript>...</transcript>` in `user` enables ~90%+ KV-cache prefix reuse
/// on `llama-server`.
pub fn build_system_prompt(
    prompt_template: &str,
    custom_words: &[String],
    dictionary_mappings: &[DictionaryMapping],
) -> String {
    // Strip legacy `<transcript>\n${output}\n</transcript>` or bare `${output}`
    // placeholders from older Handy prompt templates so the instructions stay
    // clean in the static system message.
    let base = prompt_template
        .replace("<transcript>\n${output}\n</transcript>", "")
        .replace("<transcript>${output}</transcript>", "")
        .replace("${output}", "")
        .trim()
        .to_string();

    let mut canonical_terms: Vec<String> = Vec::new();
    let mut seen_terms: HashSet<String> = HashSet::new();
    let mut explicit_mappings: Vec<(&str, &str)> = Vec::new();

    for word in custom_words {
        let w = word.trim();
        if !w.is_empty() && seen_terms.insert(w.to_lowercase()) {
            canonical_terms.push(w.to_string());
        }
    }

    for mapping in dictionary_mappings {
        let spoken = mapping.spoken.trim();
        let written = mapping.written.trim();
        if written.is_empty() {
            continue;
        }
        if spoken.is_empty() {
            if seen_terms.insert(written.to_lowercase()) {
                canonical_terms.push(written.to_string());
            }
        } else {
            explicit_mappings.push((spoken, written));
        }
    }

    if canonical_terms.is_empty() && explicit_mappings.is_empty() {
        return base;
    }

    let mut prompt = base;
    prompt.push_str("\n\nPersonal Dictionary (always prefer these exact spellings when relevant):");
    if !canonical_terms.is_empty() {
        prompt.push_str("\n- Preferred terms: ");
        prompt.push_str(&canonical_terms.join(", "));
    }
    if !explicit_mappings.is_empty() {
        prompt.push_str("\n- Spoken-to-written mappings:");
        for (spoken, written) in explicit_mappings {
            prompt.push_str(&format!("\n  - \"{}\" -> \"{}\"", spoken, written));
        }
    }
    prompt
}

/// Wrap the raw ASR transcript in explicit delimiters so small LLMs treat it
/// strictly as data to clean rather than a conversational prompt.
pub fn build_user_transcript_message(raw_transcript: &str) -> String {
    format!("<transcript>\n{}\n</transcript>", raw_transcript.trim())
}

/// Deterministic spoken-to-written mapping fallback used when Stage-2 LLM is
/// disabled or fails. Applies longer phrases first with ASCII word boundaries
/// where applicable (case-insensitive).
pub fn apply_dictionary_mappings_fallback(text: &str, mappings: &[DictionaryMapping]) -> String {
    let mut active: Vec<(&str, &str)> = mappings
        .iter()
        .filter_map(|m| {
            let spoken = m.spoken.trim();
            let written = m.written.trim();
            if spoken.is_empty() || written.is_empty() {
                None
            } else {
                Some((spoken, written))
            }
        })
        .collect();

    if active.is_empty() {
        return text.to_string();
    }

    // Apply longer spoken phrases first so "next js app" matches before "next js".
    active.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

    let mut result = text.to_string();
    for (spoken, written) in active {
        let escaped = regex::escape(spoken);
        let starts_word = spoken.chars().next().is_some_and(char::is_alphanumeric);
        let ends_word = spoken.chars().last().is_some_and(char::is_alphanumeric);
        let pattern = format!(
            "(?i){}{}{}",
            if starts_word { r"\b" } else { "" },
            escaped,
            if ends_word { r"\b" } else { "" },
        );
        if let Ok(re) = Regex::new(&pattern) {
            result = re.replace_all(&result, written).into_owned();
        }
    }
    result
}

/// Parse a small spoken English cardinal word (0..1000) into its numeric string.
fn spoken_number_to_digits(word: &str) -> Option<&'static str> {
    match word.to_ascii_lowercase().as_str() {
        "zero" => Some("0"),
        "one" => Some("1"),
        "two" => Some("2"),
        "three" => Some("3"),
        "four" => Some("4"),
        "five" => Some("5"),
        "six" => Some("6"),
        "seven" => Some("7"),
        "eight" => Some("8"),
        "nine" => Some("9"),
        "ten" => Some("10"),
        "eleven" => Some("11"),
        "twelve" => Some("12"),
        "thirteen" => Some("13"),
        "fourteen" => Some("14"),
        "fifteen" => Some("15"),
        "sixteen" => Some("16"),
        "seventeen" => Some("17"),
        "eighteen" => Some("18"),
        "nineteen" => Some("19"),
        "twenty" => Some("20"),
        "thirty" => Some("30"),
        "forty" => Some("40"),
        "fifty" => Some("50"),
        "sixty" => Some("60"),
        "seventy" => Some("70"),
        "eighty" => Some("80"),
        "ninety" => Some("90"),
        "hundred" => Some("100"),
        "thousand" => Some("1000"),
        _ => None,
    }
}

/// Deterministic post-LLM safety net that converts clear-cut spoken multipliers
/// (`"one hundred times faster"` -> `"100x faster"`, `"ten times more"` -> `"10x more"`)
/// and unambiguous spoken numeric sequences/labels/units (`"one, two, or three"` ->
/// `"1, 2, or 3"`, `"tier two"` -> `"tier 2"`, `"fifty percent"` -> `"50%"`) into
/// crisp numeral form while preserving natural English idioms (`"one of"`, `"once"`,
/// `"someone"`, `"the first time"`).
pub fn normalize_spoken_numbers_and_multipliers(text: &str) -> String {
    static RE_HUNDRED_THOUSAND_MULT: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"(?i)\b(?:(?:a|one)\s+)?(hundred|thousand)\s+times\s+(faster|slower|bigger|smaller|more|less|better|worse|higher|lower|larger|cheaper|quicker|stronger|louder|wider|longer|shorter|speedup|improvement|increase|boost|gain)\b",
        )
        .unwrap()
    });
    static RE_SMALL_MULT: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"(?i)\b(two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|\d+)\s+times\s+(faster|slower|bigger|smaller|more|less|better|worse|higher|lower|larger|cheaper|quicker|stronger|louder|wider|longer|shorter|speedup|improvement|increase|boost|gain)\b",
        )
        .unwrap()
    });
    static RE_THREE_SEQ: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"(?i)\b(zero|one|two|three|four|five|six|seven|eight|nine|ten)\s*,\s*(zero|one|two|three|four|five|six|seven|eight|nine|ten)\s*,?\s*(or|and)\s+(zero|one|two|three|four|five|six|seven|eight|nine|ten)\b",
        )
        .unwrap()
    });
    static RE_TWO_SEQ: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"(?i)\b(zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+(or|to)\s+(zero|one|two|three|four|five|six|seven|eight|nine|ten)\b",
        )
        .unwrap()
    });
    static RE_LABELED_NUM: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"(?i)\b(number|option|step|item|point|tier|version|level|model|part|stage|phase|chapter|section)\s+(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|hundred)\b",
        )
        .unwrap()
    });
    static RE_PERCENT: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"(?i)\b(?:(?:one|a)\s+)?(zero|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)\s+percent\b",
        )
        .unwrap()
    });
    static RE_UNIT_QTY: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"(?i)\b(zero|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|sixty|ninety|hundred)\s+(seconds?|minutes?|hours?|days?|weeks?|months?|years?|gb|mb|kb|tb|ms|px|hz|khz|fps|tokens?|watts?|dollars?|euros?)\b",
        )
        .unwrap()
    });

    let mut out = RE_HUNDRED_THOUSAND_MULT
        .replace_all(text, |caps: &regex::Captures| {
            let num = spoken_number_to_digits(&caps[1]).unwrap_or(&caps[1]);
            format!("{num}x {}", &caps[2])
        })
        .into_owned();

    out = RE_SMALL_MULT
        .replace_all(&out, |caps: &regex::Captures| {
            let num = spoken_number_to_digits(&caps[1]).unwrap_or(&caps[1]);
            format!("{num}x {}", &caps[2])
        })
        .into_owned();

    out = RE_THREE_SEQ
        .replace_all(&out, |caps: &regex::Captures| {
            let n1 = spoken_number_to_digits(&caps[1]).unwrap_or(&caps[1]);
            let n2 = spoken_number_to_digits(&caps[2]).unwrap_or(&caps[2]);
            let conj = &caps[3];
            let n3 = spoken_number_to_digits(&caps[4]).unwrap_or(&caps[4]);
            format!("{n1}, {n2}, {conj} {n3}")
        })
        .into_owned();

    out = RE_TWO_SEQ
        .replace_all(&out, |caps: &regex::Captures| {
            let n1 = spoken_number_to_digits(&caps[1]).unwrap_or(&caps[1]);
            let conj = &caps[2];
            let n2 = spoken_number_to_digits(&caps[3]).unwrap_or(&caps[3]);
            format!("{n1} {conj} {n2}")
        })
        .into_owned();

    out = RE_LABELED_NUM
        .replace_all(&out, |caps: &regex::Captures| {
            let label = &caps[1];
            let n = spoken_number_to_digits(&caps[2]).unwrap_or(&caps[2]);
            format!("{label} {n}")
        })
        .into_owned();

    out = RE_PERCENT
        .replace_all(&out, |caps: &regex::Captures| {
            let n = spoken_number_to_digits(&caps[1]).unwrap_or(&caps[1]);
            format!("{n}%")
        })
        .into_owned();

    out = RE_UNIT_QTY
        .replace_all(&out, |caps: &regex::Captures| {
            let n = spoken_number_to_digits(&caps[1]).unwrap_or(&caps[1]);
            format!("{n} {}", &caps[2])
        })
        .into_owned();

    out
}

/// Execute Stage-2 post-processing with support for the managed/external local
/// `llama-server` sidecar, cloud providers, and automatic local->cloud failover.
pub async fn run_stage2(
    settings: &AppSettings,
    local_llm: Option<&Arc<LocalLlmManager>>,
    request: &PostProcessRequest<'_>,
) -> PostProcessOutcome {
    run_stage2_with_continuation(settings, local_llm, request, None).await
}

async fn run_stage2_with_continuation(
    settings: &AppSettings,
    local_llm: Option<&Arc<LocalLlmManager>>,
    request: &PostProcessRequest<'_>,
    previous_cleaned_tail: Option<&str>,
) -> PostProcessOutcome {
    if is_blank_transcription(request.raw_transcript) {
        debug!("Stage-2 post-processing skipped because transcript is empty");
        return PostProcessOutcome::Skipped;
    }

    let Some(prompt_template) = resolve_selected_prompt(settings) else {
        debug!("Stage-2 post-processing skipped: no prompt configured");
        return PostProcessOutcome::Failed;
    };

    let system_prompt = build_system_prompt(
        &prompt_template,
        request.custom_words,
        request.dictionary_mappings,
    );
    let user_content = context::format_user_message_with_context_and_continuation(
        request.raw_transcript,
        request.context,
        previous_cleaned_tail,
    );
    let selected_text = request
        .context
        .filter(|c| !c.redacted_for_privacy)
        .and_then(|c| c.selected_text.as_deref());
    let max_tokens = dynamic_max_tokens(request.raw_transcript, selected_text);

    let Some(primary_provider) = settings.active_post_process_provider().cloned() else {
        debug!("Stage-2 post-processing failed: no active provider selected");
        return PostProcessOutcome::Failed;
    };

    let outcome = if primary_provider.id == LOCAL_LLM_PROVIDER_ID {
        let local_outcome = run_local_llm(
            settings,
            local_llm,
            &primary_provider,
            &system_prompt,
            &user_content,
            max_tokens,
        )
        .await;

        if matches!(local_outcome, PostProcessOutcome::Done(_)) {
            local_outcome
        } else if let Some(fallback_provider) = settings
            .local_llm
            .fallback_provider_id
            .as_deref()
            .filter(|id| !id.trim().is_empty() && *id != LOCAL_LLM_PROVIDER_ID)
            .and_then(|fallback_id| settings.post_process_provider(fallback_id).cloned())
        {
            // Local failed or timed out: try optional cloud fallback provider if configured.
            info!(
                "Local LLM post-processing unavailable; failing over to cloud provider '{}'",
                fallback_provider.id
            );
            run_remote_provider(
                settings,
                &fallback_provider,
                &system_prompt,
                &user_content,
                max_tokens,
                None,
            )
            .await
        } else {
            local_outcome
        }
    } else {
        let cloud_outcome = run_remote_provider(
            settings,
            &primary_provider,
            &system_prompt,
            &user_content,
            max_tokens,
            None,
        )
        .await;

        if matches!(cloud_outcome, PostProcessOutcome::Done(_)) {
            cloud_outcome
        } else if settings.context.cloud_to_local_fallback {
            if let Some(local_provider) = settings
                .post_process_provider(LOCAL_LLM_PROVIDER_ID)
                .cloned()
            {
                let local_available = match settings.local_llm.mode {
                    LocalLlmMode::External => {
                        !settings.local_llm.external_base_url.trim().is_empty()
                    }
                    LocalLlmMode::Managed => local_llm
                        .map(|mgr| {
                            mgr.resolve_server_binary(&settings.local_llm).is_some()
                                && mgr.resolve_model_path(&settings.local_llm).is_some()
                        })
                        .unwrap_or(false),
                };
                if local_available {
                    info!(
                        "Cloud provider '{}' unavailable; failing over offline to Local LLM",
                        primary_provider.id
                    );
                    run_local_llm(
                        settings,
                        local_llm,
                        &local_provider,
                        &system_prompt,
                        &user_content,
                        max_tokens,
                    )
                    .await
                } else {
                    cloud_outcome
                }
            } else {
                cloud_outcome
            }
        } else {
            cloud_outcome
        }
    };

    // Deterministic safety net: ensure explicit spoken -> written dictionary mappings
    // and unambiguous numeric/multiplier forms always land cleanly even if a small local model slips.
    match outcome {
        PostProcessOutcome::Done(text) => {
            let mapped = apply_dictionary_mappings_fallback(&text, request.dictionary_mappings);
            let normalized = normalize_spoken_numbers_and_multipliers(&mapped);
            PostProcessOutcome::Done(normalized)
        }
        other => other,
    }
}

/// Real-time incremental Stage-2 cleaner that runs on committed sentences/chunks WHILE
/// the user is still speaking so long dictations finalize in ~150-300 ms instead of 3-5 s.
pub struct SpeculativeCleaner {
    inner: Mutex<SpeculativeState>,
}

#[derive(Default)]
struct SpeculativeState {
    session_id: u64,
    active: bool,
    in_flight: bool,
    cleaned_raw_len: usize,
    cleaned_raw_prefix: String,
    cleaned_output: String,
    latest_raw_committed: String,
    context_store: Option<Arc<context::SessionContextStore>>,
}

impl Default for SpeculativeCleaner {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeculativeCleaner {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(SpeculativeState::default()),
        }
    }

    /// Start tracking a fresh dictation session for incremental real-time cleanup.
    pub fn begin_session(&self, session_id: u64, context_store: Arc<context::SessionContextStore>) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.session_id = session_id;
        st.active = true;
        st.in_flight = false;
        st.cleaned_raw_len = 0;
        st.cleaned_raw_prefix.clear();
        st.cleaned_output.clear();
        st.latest_raw_committed.clear();
        st.context_store = Some(context_store);
    }

    /// Cancel any active speculative session immediately.
    pub fn cancel_session(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.active = false;
        st.cleaned_raw_len = 0;
        st.cleaned_raw_prefix.clear();
        st.cleaned_output.clear();
        st.latest_raw_committed.clear();
    }

    /// Feed cumulative committed transcript text from live streaming ASR or live chunked ASR.
    /// Whenever a complete sentence (>= 10 words) or long clause (>= 28 words) is ready and no
    /// Stage-2 request is currently in flight, cleans that chunk in the background immediately.
    pub fn on_committed_text(self: &Arc<Self>, app: &AppHandle, full_committed_raw: &str) {
        let spawn_job = {
            let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if !st.active || full_committed_raw.len() <= st.cleaned_raw_len {
                return;
            }
            if !full_committed_raw.is_char_boundary(st.cleaned_raw_len)
                || !full_committed_raw.starts_with(&st.cleaned_raw_prefix)
            {
                // ASR revised earlier committed text; reset incremental prefix safely.
                st.cleaned_raw_len = 0;
                st.cleaned_raw_prefix.clear();
                st.cleaned_output.clear();
            }
            st.latest_raw_committed = full_committed_raw.to_string();
            if st.in_flight {
                return;
            }
            let uncleaned = &full_committed_raw[st.cleaned_raw_len..];
            let Some(cut_len) = next_speculative_chunk(uncleaned) else {
                return;
            };
            let chunk_raw = uncleaned[..cut_len].to_string();
            let new_raw_end = st.cleaned_raw_len + cut_len;
            let new_raw_prefix = full_committed_raw[..new_raw_end].to_string();
            let prev_tail = last_n_words(&st.cleaned_output, 16);
            let session_id = st.session_id;
            let context_store = st.context_store.clone();
            st.in_flight = true;
            (
                session_id,
                chunk_raw,
                new_raw_end,
                new_raw_prefix,
                prev_tail,
                context_store,
            )
        };

        let (session_id, chunk_raw, new_raw_end, new_raw_prefix, prev_tail, context_store) =
            spawn_job;
        let cleaner = Arc::clone(self);
        let app_clone = app.clone();

        tauri::async_runtime::spawn(async move {
            let started = Instant::now();
            let settings = crate::settings::get_settings(&app_clone);
            let should_run = settings.post_process_enabled && settings.post_process_primary_hotkey;
            let ctx = context_store
                .as_ref()
                .and_then(|store| store.peek_session(session_id));

            // Never speculatively clean in Command/Edit Mode (selected text requires the full instruction).
            let skip_for_command_mode = ctx.as_ref().is_some_and(|c| c.has_selected_text());

            let outcome = if should_run && !skip_for_command_mode {
                let local_llm = app_clone
                    .try_state::<Arc<LocalLlmManager>>()
                    .map(|s| Arc::clone(s.inner()));
                let req = PostProcessRequest {
                    raw_transcript: &chunk_raw,
                    custom_words: &settings.custom_words,
                    dictionary_mappings: &settings.dictionary_mappings,
                    context: ctx.as_ref(),
                };
                run_stage2_with_continuation(
                    &settings,
                    local_llm.as_ref(),
                    &req,
                    prev_tail.as_deref(),
                )
                .await
            } else {
                PostProcessOutcome::Skipped
            };

            let next_committed_to_chain: Option<String> = {
                let mut st = cleaner.inner.lock().unwrap_or_else(|e| e.into_inner());
                st.in_flight = false;
                if st.session_id == session_id && st.active {
                    if let PostProcessOutcome::Done(cleaned_chunk) = outcome {
                        info!(
                            "Speculative Stage-2 cleaned chunk ({}w) in {:?} while speaking",
                            chunk_raw.split_whitespace().count(),
                            started.elapsed()
                        );
                        st.cleaned_output =
                            join_cleaned_segments(&st.cleaned_output, &cleaned_chunk);
                        st.cleaned_raw_len = new_raw_end;
                        st.cleaned_raw_prefix = new_raw_prefix;
                        if st.latest_raw_committed.len() > st.cleaned_raw_len {
                            Some(st.latest_raw_committed.clone())
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            };

            if let Some(latest) = next_committed_to_chain {
                cleaner.on_committed_text(&app_clone, &latest);
            }
        });
    }

    /// Return the Live overlay display string: substitutes the already-cleaned prefix in
    /// place of the cleaned portion of `raw_committed` so the user sees formatted text in real time.
    pub fn display_committed(&self, raw_committed: &str) -> String {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if st.active
            && !st.cleaned_output.is_empty()
            && st.cleaned_raw_len > 0
            && raw_committed.len() >= st.cleaned_raw_len
            && raw_committed.is_char_boundary(st.cleaned_raw_len)
            && raw_committed[..st.cleaned_raw_len] == st.cleaned_raw_prefix
        {
            let tail = raw_committed[st.cleaned_raw_len..].trim_start();
            return join_cleaned_segments(&st.cleaned_output, tail);
        }
        raw_committed.to_string()
    }

    /// Finalize `session_id` after Stage-1 ASR completes. If earlier sentences were already
    /// cleaned speculatively while speaking (and the final tail has no retroactive retraction
    /// or Command Mode selection), only cleans the remaining short tail for near-instant paste!
    pub async fn finish_session_and_process(
        &self,
        session_id: u64,
        settings: &AppSettings,
        local_llm: Option<&Arc<LocalLlmManager>>,
        request: &PostProcessRequest<'_>,
    ) -> PostProcessOutcome {
        // Stop launching any new speculative chunks for this session.
        let mut wait_needed = false;
        {
            let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if st.session_id == session_id {
                st.active = false;
                wait_needed = st.in_flight;
            }
        }

        // Wait briefly (up to 450 ms) if a speculative chunk is just finishing on the GPU
        // so we reuse its work and don't contend on `--parallel 1`.
        if wait_needed {
            let wait_deadline = Instant::now() + Duration::from_millis(450);
            while Instant::now() < wait_deadline {
                let still_running = {
                    let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    st.session_id == session_id && st.in_flight
                };
                if !still_running {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
        }

        let (cleaned_raw_prefix, cleaned_output) = {
            let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if st.session_id == session_id {
                (st.cleaned_raw_prefix.clone(), st.cleaned_output.clone())
            } else {
                (String::new(), String::new())
            }
        };

        let in_command_mode = request.context.is_some_and(|c| c.has_selected_text());
        if !in_command_mode && !cleaned_raw_prefix.is_empty() && !cleaned_output.is_empty() {
            if let Some(tail_raw) =
                match_cleaned_prefix(request.raw_transcript, &cleaned_raw_prefix)
            {
                if !contains_retroactive_correction(tail_raw) {
                    if tail_raw.trim().is_empty() {
                        info!("Speculative Stage-2 fast path: 100% already cleaned (0 ms tail)");
                        let mapped = apply_dictionary_mappings_fallback(
                            &cleaned_output,
                            request.dictionary_mappings,
                        );
                        return PostProcessOutcome::Done(normalize_spoken_numbers_and_multipliers(
                            &mapped,
                        ));
                    }

                    let tail_words = tail_raw.split_whitespace().count();
                    info!(
                        "Speculative Stage-2 fast path: reusing {} pre-cleaned chars, cleaning {} tail words",
                        cleaned_output.len(),
                        tail_words
                    );
                    let prev_tail = last_n_words(&cleaned_output, 16);
                    let tail_req = PostProcessRequest {
                        raw_transcript: tail_raw,
                        custom_words: request.custom_words,
                        dictionary_mappings: request.dictionary_mappings,
                        context: request.context,
                    };
                    if let PostProcessOutcome::Done(cleaned_tail) = run_stage2_with_continuation(
                        settings,
                        local_llm,
                        &tail_req,
                        prev_tail.as_deref(),
                    )
                    .await
                    {
                        let combined = join_cleaned_segments(&cleaned_output, &cleaned_tail);
                        return PostProcessOutcome::Done(combined);
                    }
                } else {
                    debug!(
                        "Speculative Stage-2 falling back to full pass: retroactive correction in tail"
                    );
                }
            }
        }

        run_stage2(settings, local_llm, request).await
    }
}

/// Choose a clean cut byte length inside `uncleaned` for speculative background cleanup.
/// Prefers sentence boundaries (`.`, `?`, `!`, `\n`) once at least 10 words have accumulated,
/// or falls back to a word boundary with a 6-word lookahead buffer once 28+ words accumulate.
pub fn next_speculative_chunk(uncleaned: &str) -> Option<usize> {
    let words: Vec<(usize, &str)> = uncleaned
        .split_whitespace()
        .map(|w| {
            let offset = w.as_ptr() as usize - uncleaned.as_ptr() as usize;
            (offset, w)
        })
        .collect();

    if words.len() < 10 {
        return None;
    }

    // Prefer the latest sentence boundary leaving at least 10 words in the chunk.
    for (idx, (off, word)) in words.iter().enumerate().rev() {
        if idx + 1 < 10 {
            break;
        }
        if word.ends_with('.') || word.ends_with('?') || word.ends_with('!') {
            return Some(off + word.len());
        }
    }

    // If the user is speaking a long unpunctuated run-on (>= 28 words), cut cleanly
    // leaving 6 words of lookahead buffer so clauses stay coherent.
    if words.len() >= 28 {
        let cut_idx = words.len() - 6;
        let (off, word) = words[cut_idx - 1];
        return Some(off + word.len());
    }

    None
}

/// Match `cleaned_raw_prefix` against the start of `final_raw` on normalized lowercase words
/// (tolerating minor trailing punctuation differences at the cut boundary) and return the
/// remaining uncleaned tail slice of `final_raw`.
pub fn match_cleaned_prefix<'a>(final_raw: &'a str, cleaned_raw_prefix: &str) -> Option<&'a str> {
    fn norm_word(w: &str) -> String {
        w.chars()
            .filter(|c| c.is_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect()
    }

    let prefix_words: Vec<String> = cleaned_raw_prefix
        .split_whitespace()
        .map(norm_word)
        .filter(|w| !w.is_empty())
        .collect();
    if prefix_words.is_empty() {
        return None;
    }

    let mut matched = 0usize;
    let mut end_byte = 0usize;
    for w in final_raw.split_whitespace() {
        let nw = norm_word(w);
        if nw.is_empty() {
            continue;
        }
        if matched < prefix_words.len() && nw == prefix_words[matched] {
            matched += 1;
            let off = w.as_ptr() as usize - final_raw.as_ptr() as usize;
            end_byte = off + w.len();
            if matched == prefix_words.len() {
                return Some(final_raw[end_byte..].trim_start());
            }
        } else {
            return None;
        }
    }
    None
}

/// Returns true if `tail` contains a retroactive self-correction/retraction cue that may
/// need to revise or discard earlier already-cleaned sentences.
pub fn contains_retroactive_correction(tail: &str) -> bool {
    let lower = tail.to_lowercase();
    const CUES: &[&str] = &[
        "scratch that",
        "never mind",
        "nevermind",
        "forget that",
        "delete that",
        "cancel that",
        "start over",
        "wait no",
        "actually no",
        "no wait",
        "i mean ",
    ];
    CUES.iter().any(|cue| lower.contains(cue))
}

fn last_n_words(text: &str, n: usize) -> Option<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return None;
    }
    let start = words.len().saturating_sub(n);
    Some(words[start..].join(" "))
}

pub fn join_cleaned_segments(prefix: &str, suffix: &str) -> String {
    let p = prefix.trim_end();
    let s = suffix.trim_start();
    if p.is_empty() {
        return s.to_string();
    }
    if s.is_empty() {
        return p.to_string();
    }
    if s.starts_with(['.', ',', '!', '?', ';', ':', ')'])
        || p.ends_with('\n')
        || s.starts_with('\n')
    {
        format!("{p}{s}")
    } else {
        format!("{p} {s}")
    }
}

fn resolve_selected_prompt(settings: &AppSettings) -> Option<String> {
    if let Some(selected_id) = &settings.post_process_selected_prompt_id {
        if let Some(prompt) = settings
            .post_process_prompts
            .iter()
            .find(|p| &p.id == selected_id)
        {
            if !prompt.prompt.trim().is_empty() {
                return Some(prompt.prompt.clone());
            }
        }
    }
    // Fall back to the first non-empty prompt if selection was cleared.
    settings
        .post_process_prompts
        .iter()
        .find(|p| !p.prompt.trim().is_empty())
        .map(|p| p.prompt.clone())
}

async fn run_local_llm(
    settings: &AppSettings,
    local_llm: Option<&Arc<LocalLlmManager>>,
    provider_template: &PostProcessProvider,
    system_prompt: &str,
    user_content: &str,
    max_tokens: u32,
) -> PostProcessOutcome {
    let _active_guard = local_llm.map(|m| m.begin_request());

    let effective_base_url = match (settings.local_llm.mode, local_llm) {
        (LocalLlmMode::Managed, Some(mgr)) => match mgr.ensure_ready().await {
            Ok(url) => url,
            Err(err) => {
                warn!("Managed local llama-server is not ready: {err:#}");
                return PostProcessOutcome::Failed;
            }
        },
        (LocalLlmMode::Managed, None) => {
            // Unit tests without a Tauri LocalLlmManager state use provider_template.base_url directly.
            provider_template.base_url.clone()
        }
        (LocalLlmMode::External, _) => {
            let configured = LocalLlmManager::effective_base_url(&settings.local_llm);
            if configured.is_empty() {
                provider_template.base_url.clone()
            } else {
                configured
            }
        }
    };

    let mut local_provider = provider_template.clone();
    local_provider.base_url = effective_base_url;
    local_provider.supports_structured_output = false;

    let model = {
        let configured = LocalLlmManager::effective_model_name(&settings.local_llm);
        if configured.is_empty() {
            settings
                .post_process_models
                .get(LOCAL_LLM_PROVIDER_ID)
                .cloned()
                .unwrap_or_else(|| "local-model".to_string())
        } else {
            configured
        }
    };

    let timeout = Duration::from_secs(settings.local_llm.request_timeout_secs.clamp(2, 60));
    let options = ChatCompletionOptions {
        temperature: Some(0.0),
        max_tokens: Some(max_tokens),
        cache_prompt: Some(true),
        disable_thinking_template: true,
        timeout: Some(timeout),
    };

    let result = llm_client::send_chat_completion_with_options(
        &local_provider,
        String::new(),
        &model,
        user_content.to_string(),
        Some(system_prompt.to_string()),
        None,
        true,
        options,
    )
    .await;

    if let Some(mgr) = local_llm {
        mgr.maybe_unload_immediately();
    }

    match result {
        Ok(Some(content)) => {
            let cleaned = sanitize_llm_output(&content);
            if is_blank_transcription(&cleaned) {
                warn!("Local LLM returned blank output; falling back to raw transcript");
                PostProcessOutcome::Failed
            } else {
                debug!("Local LLM cleanup succeeded ({} chars)", cleaned.len());
                PostProcessOutcome::Done(cleaned)
            }
        }
        Ok(None) => {
            error!("Local LLM response had no content");
            PostProcessOutcome::Failed
        }
        Err(err) => {
            error!("Local LLM cleanup failed: {}", err);
            PostProcessOutcome::Failed
        }
    }
}

async fn run_remote_provider(
    settings: &AppSettings,
    provider: &PostProcessProvider,
    system_prompt: &str,
    user_content: &str,
    max_tokens: u32,
    timeout: Option<Duration>,
) -> PostProcessOutcome {
    let model = settings
        .post_process_models
        .get(&provider.id)
        .cloned()
        .unwrap_or_default();

    if model.trim().is_empty() {
        debug!(
            "Stage-2 post-processing skipped: provider '{}' has no model configured",
            provider.id
        );
        return PostProcessOutcome::Failed;
    }

    if provider.id == APPLE_INTELLIGENCE_PROVIDER_ID {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            if !apple_intelligence::check_apple_intelligence_availability() {
                debug!("Apple Intelligence unavailable");
                return PostProcessOutcome::Failed;
            }
            let token_limit = model.trim().parse::<i32>().unwrap_or(0);
            return match apple_intelligence::process_text_with_system_prompt(
                system_prompt,
                user_content,
                token_limit,
            ) {
                Ok(result) => {
                    let cleaned = sanitize_llm_output(&result);
                    if is_blank_transcription(&cleaned) {
                        PostProcessOutcome::Failed
                    } else {
                        PostProcessOutcome::Done(cleaned)
                    }
                }
                Err(err) => {
                    error!("Apple Intelligence post-processing failed: {}", err);
                    PostProcessOutcome::Failed
                }
            };
        }

        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            debug!("Apple Intelligence provider selected on unsupported platform");
            return PostProcessOutcome::Failed;
        }
    }

    let api_key = settings
        .post_process_api_keys
        .get(&provider.id)
        .cloned()
        .unwrap_or_default();

    let disable_reasoning = matches!(provider.id.as_str(), "custom" | "openrouter");
    let options = ChatCompletionOptions {
        temperature: Some(0.0),
        max_tokens: Some(max_tokens),
        cache_prompt: None,
        disable_thinking_template: provider.id == "custom",
        timeout,
    };

    if provider.supports_structured_output {
        let json_schema = serde_json::json!({
            "type": "object",
            "properties": {
                (TRANSCRIPTION_FIELD): {
                    "type": "string",
                    "description": "The cleaned and processed transcription text"
                }
            },
            "required": [TRANSCRIPTION_FIELD],
            "additionalProperties": false
        });

        match llm_client::send_chat_completion_with_options(
            provider,
            api_key.clone(),
            &model,
            user_content.to_string(),
            Some(system_prompt.to_string()),
            Some(json_schema),
            disable_reasoning,
            options.clone(),
        )
        .await
        {
            Ok(Some(content)) => {
                let without_think = strip_think_block(&content);
                let extracted = match serde_json::from_str::<serde_json::Value>(without_think) {
                    Ok(json) => json
                        .get(TRANSCRIPTION_FIELD)
                        .and_then(|t| t.as_str())
                        .map(sanitize_llm_output)
                        .unwrap_or_else(|| sanitize_llm_output(without_think)),
                    Err(e) => {
                        error!("Failed to parse structured output JSON: {e}");
                        sanitize_llm_output(without_think)
                    }
                };
                if is_blank_transcription(&extracted) {
                    return PostProcessOutcome::Failed;
                }
                return PostProcessOutcome::Done(extracted);
            }
            Ok(None) => return PostProcessOutcome::Failed,
            Err(e) => {
                warn!(
                    "Structured output failed for provider '{}': {}. Retrying plain mode.",
                    provider.id, e
                );
            }
        }
    }

    match llm_client::send_chat_completion_with_options(
        provider,
        api_key,
        &model,
        user_content.to_string(),
        Some(system_prompt.to_string()),
        None,
        disable_reasoning,
        options,
    )
    .await
    {
        Ok(Some(content)) => {
            let cleaned = sanitize_llm_output(&content);
            if is_blank_transcription(&cleaned) {
                PostProcessOutcome::Failed
            } else {
                PostProcessOutcome::Done(cleaned)
            }
        }
        Ok(None) => {
            error!("LLM API response has no content");
            PostProcessOutcome::Failed
        }
        Err(err) => {
            error!(
                "LLM post-processing failed for provider '{}': {}",
                provider.id, err
            );
            PostProcessOutcome::Failed
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::get_default_settings;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::Mutex;
    use std::thread;

    fn serve_capturing_request(body: &'static str) -> (String, Arc<Mutex<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(String::new()));
        let captured_clone = Arc::clone(&captured);

        thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 16384];
            let n = stream.read(&mut buf).unwrap_or(0);
            *captured_clone.lock().unwrap() = String::from_utf8_lossy(&buf[..n]).to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).unwrap();
        });

        (format!("http://{address}"), captured)
    }

    #[test]
    fn system_prompt_injects_terms_and_mappings_statically() {
        let words = vec!["Tauri".to_string(), "Qwen3".to_string()];
        let mappings = vec![
            DictionaryMapping {
                id: "1".into(),
                spoken: "next js".into(),
                written: "Next.js".into(),
            },
            DictionaryMapping {
                id: "2".into(),
                spoken: "".into(),
                written: "llama-server".into(),
            },
        ];

        let p1 = build_system_prompt("Clean this transcript.", &words, &mappings);
        let p2 = build_system_prompt("Clean this transcript.", &words, &mappings);
        assert_eq!(
            p1, p2,
            "system prompt must be byte-identical for KV caching"
        );
        assert!(p1.contains("Preferred terms: Tauri, Qwen3, llama-server"));
        assert!(p1.contains("\"next js\" -> \"Next.js\""));
    }

    #[test]
    fn sanitizer_strips_think_and_transcript_echoes() {
        assert_eq!(
            sanitize_llm_output("<think>hmm</think>\n<transcript>\nMeet at 4 PM.\n</transcript>"),
            "Meet at 4 PM."
        );
    }

    #[test]
    fn fallback_dictionary_mappings_respect_phrase_order_and_case() {
        let mappings = vec![
            DictionaryMapping {
                id: "1".into(),
                spoken: "next js".into(),
                written: "Next.js".into(),
            },
            DictionaryMapping {
                id: "2".into(),
                spoken: "next js app".into(),
                written: "Next.js App".into(),
            },
            DictionaryMapping {
                id: "3".into(),
                spoken: "cube ctl".into(),
                written: "kubectl".into(),
            },
        ];

        let out = apply_dictionary_mappings_fallback(
            "Use Next JS App and cube ctl instead of next js.",
            &mappings,
        );
        assert_eq!(out, "Use Next.js App and kubectl instead of Next.js.");
    }

    #[test]
    fn local_llm_sends_temperature_zero_cache_prompt_and_transcript_delimiters() {
        let (url, captured) =
            serve_capturing_request(r#"{"choices":[{"message":{"content":"Meet at 4 PM."}}]}"#);
        let mut settings = get_default_settings();
        settings.post_process_provider_id = LOCAL_LLM_PROVIDER_ID.to_string();
        settings.local_llm.mode = LocalLlmMode::External;
        settings.local_llm.external_base_url = url;
        settings.local_llm.external_model = "qwen3-4b".to_string();

        let req = PostProcessRequest {
            raw_transcript: "um meet at 3 wait no 4 pm",
            custom_words: &["Qwen3".to_string()],
            dictionary_mappings: &[],
            context: None,
        };

        let outcome = tauri::async_runtime::block_on(run_stage2(&settings, None, &req));
        assert_eq!(
            outcome,
            PostProcessOutcome::Done("Meet at 4 PM.".to_string())
        );

        let raw_http = captured.lock().unwrap().clone();
        assert!(raw_http.contains("\"temperature\":0.0"));
        assert!(raw_http.contains("\"cache_prompt\":true"));
        assert!(raw_http.contains("\"enable_thinking\":false"));
        assert!(raw_http.contains("<transcript>\\num meet at 3 wait no 4 pm\\n</transcript>"));
        assert!(raw_http.contains("Preferred terms: Qwen3"));
    }

    #[test]
    fn local_llm_fails_over_to_configured_cloud_provider() {
        let (fallback_url, _captured) =
            serve_capturing_request(r#"{"choices":[{"message":{"content":"Cloud cleaned."}}]}"#);

        let mut settings = get_default_settings();
        settings.post_process_provider_id = LOCAL_LLM_PROVIDER_ID.to_string();
        settings.local_llm.mode = LocalLlmMode::External;
        // Dead loopback port triggers local failure.
        settings.local_llm.external_base_url = "http://127.0.0.1:1".to_string();
        settings.local_llm.fallback_provider_id = Some("groq".to_string());
        if let Some(groq) = settings.post_process_provider_mut("groq") {
            groq.base_url = fallback_url;
        }
        settings
            .post_process_models
            .insert("groq".to_string(), "llama-3.1-8b-instant".to_string());

        let req = PostProcessRequest {
            raw_transcript: "um cloud test",
            custom_words: &[],
            dictionary_mappings: &[],
            context: None,
        };

        let outcome = tauri::async_runtime::block_on(run_stage2(&settings, None, &req));
        assert_eq!(
            outcome,
            PostProcessOutcome::Done("Cloud cleaned.".to_string())
        );
    }

    #[test]
    fn cloud_provider_fails_over_offline_to_local_llm() {
        let (local_url, captured) = serve_capturing_request(
            r#"{"choices":[{"message":{"content":"Local offline rescue."}}]}"#,
        );

        let mut settings = get_default_settings();
        settings.post_process_provider_id = "cerebras".to_string();
        if let Some(cerebras) = settings.post_process_provider_mut("cerebras") {
            cerebras.base_url = "http://127.0.0.1:1".to_string();
        }
        settings
            .post_process_models
            .insert("cerebras".to_string(), "llama-3.3-70b".to_string());
        settings.context.cloud_to_local_fallback = true;
        settings.local_llm.mode = LocalLlmMode::External;
        settings.local_llm.external_base_url = local_url;
        settings.local_llm.external_model = "qwen3-4b".to_string();

        let ctx = ContextCapture {
            app_name: "T3 Code (Nightly).exe".into(),
            window_title: "Handy".into(),
            screen_context: Some("Gemma 3 4B".into()),
            ..Default::default()
        };
        let req = PostProcessRequest {
            raw_transcript: "test jama three",
            custom_words: &[],
            dictionary_mappings: &[],
            context: Some(&ctx),
        };

        let outcome = tauri::async_runtime::block_on(run_stage2(&settings, None, &req));
        assert_eq!(
            outcome,
            PostProcessOutcome::Done("Local offline rescue.".to_string())
        );
        let raw_http = captured.lock().unwrap().clone();
        assert!(raw_http.contains("Gemma 3 4B"));
    }

    #[test]
    fn sanitize_trims_trailing_markdown_spaces_per_line() {
        assert_eq!(
            sanitize_llm_output("1. First  \n2. Second  \n"),
            "1. First\n2. Second"
        );
    }

    #[test]
    fn normalizes_spoken_numbers_and_multipliers_without_breaking_idioms() {
        assert_eq!(
            normalize_spoken_numbers_and_multipliers(
                "Make the processing one hundred times faster and pick option one, two, or three."
            ),
            "Make the processing 100x faster and pick option 1, 2, or 3."
        );
        assert_eq!(
            normalize_spoken_numbers_and_multipliers(
                "Run ten times more tests for five minutes at fifty percent load on tier two."
            ),
            "Run 10x more tests for 5 minutes at 50% load on tier 2."
        );
        // Preserve natural English idioms
        assert_eq!(
            normalize_spoken_numbers_and_multipliers(
                "This is one of the best tools someone built once upon a time."
            ),
            "This is one of the best tools someone built once upon a time."
        );
    }

    #[test]
    fn speculative_chunking_and_prefix_matching_work_cleanly() {
        assert!(next_speculative_chunk("short sentence here.").is_none());

        let committed =
            "First we inspect the active window and run full display OCR on Windows. Then we keep talking";
        let cut = next_speculative_chunk(committed).unwrap();
        assert_eq!(
            &committed[..cut],
            "First we inspect the active window and run full display OCR on Windows."
        );

        let final_raw =
            "First we inspect the active window and run full display OCR on Windows! Then we keep talking about numbers.";
        let tail = match_cleaned_prefix(final_raw, &committed[..cut]).unwrap();
        assert_eq!(tail, "Then we keep talking about numbers.");
        assert!(!contains_retroactive_correction(tail));
        assert!(contains_retroactive_correction(
            "Wait no scratch that completely"
        ));
    }
}
