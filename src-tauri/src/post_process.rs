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
    AppSettings, DictionaryMapping, LocalLlmMode, PostProcessProvider, StyleMode, VoiceSnippet,
    APPLE_INTELLIGENCE_PROVIDER_ID, LOCAL_LLM_PROVIDER_ID,
};
use log::{debug, error, info, warn};
use once_cell::sync::Lazy;
use regex::Regex;
use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Manager};

const TRANSCRIPTION_FIELD: &str = "transcription";

const WAKE_GENERATE_SYSTEM_PROMPT: &str = "You are a concise writing assistant inside a dictation app.\n\
Fulfill the spoken instruction and output ONLY the final text to insert at the user's cursor.\n\
- No preamble, no explanations, no surrounding quotes, and no markdown code fences unless requested.\n\
- Match the active app style or Style override in <context> when provided.\n\
- If <selected_text> is provided, transform that selected text according to the instruction and output ONLY the replacement text.\n\
- Preserve any placeholder tokens like [[NL]], [[NP]], or [[SNIP_0]] verbatim.";

/// Lightweight rolling in-memory tracker for cloud Stage-2 requests (last 24 hours).
/// Zero disk writes and zero background threads.
struct CloudUsageEntry {
    ts_secs: u64,
    est_words: u64,
}

static CLOUD_USAGE: Lazy<Mutex<VecDeque<CloudUsageEntry>>> =
    Lazy::new(|| Mutex::new(VecDeque::new()));

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn record_cloud_usage(output_text: &str) {
    let now = now_unix_secs();
    let cutoff = now.saturating_sub(86_400);
    let est_words = output_text.split_whitespace().count() as u64;
    let mut guard = CLOUD_USAGE.lock().unwrap_or_else(|e| e.into_inner());
    while guard.front().is_some_and(|e| e.ts_secs < cutoff) {
        guard.pop_front();
    }
    guard.push_back(CloudUsageEntry {
        ts_secs: now,
        est_words,
    });
}

/// Returns `(requests_last_hour, requests_last_24h, words_last_24h)`.
pub fn get_cloud_usage_counts() -> (u32, u32, u64) {
    let now = now_unix_secs();
    let hour_cutoff = now.saturating_sub(3_600);
    let day_cutoff = now.saturating_sub(86_400);
    let mut guard = CLOUD_USAGE.lock().unwrap_or_else(|e| e.into_inner());
    while guard.front().is_some_and(|e| e.ts_secs < day_cutoff) {
        guard.pop_front();
    }
    let mut req_hour = 0u32;
    let mut req_day = 0u32;
    let mut words_day = 0u64;
    for e in guard.iter() {
        req_day = req_day.saturating_add(1);
        words_day = words_day.saturating_add(e.est_words);
        if e.ts_secs >= hour_cutoff {
            req_hour = req_hour.saturating_add(1);
        }
    }
    (req_hour, req_day, words_day)
}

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
            .clamp(128, 2048)
    } else {
        // Tighter output ceiling on plain dictation cleanup keeps worst-case
        // latency bounded while still giving >2x room for punctuation & formatting.
        transcript_words
            .saturating_mul(2)
            .saturating_add(48)
            .clamp(64, 2048)
    };
    budget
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

/// Fast zero-regex whole-word case-insensitive substring replacer for ASCII needles.
/// Returns `None` if `needle` is non-ASCII (caller falls back to regex), or `Some((out, matched))`.
fn replace_whole_word_ascii_ci(
    text: &str,
    needle: &str,
    replacement: &str,
    consume_trailing_dot_bang: bool,
) -> Option<(String, bool)> {
    if !needle.is_ascii() || needle.is_empty() {
        return None;
    }
    let bytes = text.as_bytes();
    let nb = needle.as_bytes();
    let nlen = nb.len();
    if nlen > bytes.len() {
        return Some((text.to_string(), false));
    }

    let starts_word = nb[0].is_ascii_alphanumeric();
    let ends_word = nb[nlen - 1].is_ascii_alphanumeric();
    let f0_l = nb[0].to_ascii_lowercase();
    let f0_u = nb[0].to_ascii_uppercase();

    let mut out: Option<String> = None;
    let mut last_end = 0usize;
    let mut i = 0usize;

    while i + nlen <= bytes.len() {
        let b = bytes[i];
        if b != f0_l && b != f0_u {
            i += 1;
            continue;
        }
        if starts_word && i > 0 && bytes[i - 1].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        if !bytes[i..i + nlen].eq_ignore_ascii_case(nb) {
            i += 1;
            continue;
        }
        let mut end = i + nlen;
        if ends_word && end < bytes.len() && bytes[end].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        if consume_trailing_dot_bang && end < bytes.len() && matches!(bytes[end], b'.' | b'!') {
            end += 1;
        }

        let buf = out.get_or_insert_with(|| String::with_capacity(text.len() + 16));
        buf.push_str(&text[last_end..i]);
        buf.push_str(replacement);
        last_end = end;
        i = end;
    }

    match out {
        Some(mut buf) => {
            buf.push_str(&text[last_end..]);
            Some((buf, true))
        }
        None => Some((text.to_string(), false)),
    }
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
        if let Some((replaced, matched)) =
            replace_whole_word_ascii_ci(&result, spoken, written, false)
        {
            if matched {
                result = replaced;
            }
            continue;
        }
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

#[inline]
fn contains_ascii_ci(haystack: &str, needle: &[u8]) -> bool {
    let hb = haystack.as_bytes();
    let nlen = needle.len();
    if nlen == 0 || nlen > hb.len() {
        return false;
    }
    let f0_l = needle[0].to_ascii_lowercase();
    let f0_u = needle[0].to_ascii_uppercase();
    for i in 0..=hb.len() - nlen {
        let b = hb[i];
        if (b == f0_l || b == f0_u) && hb[i..i + nlen].eq_ignore_ascii_case(needle) {
            return true;
        }
    }
    false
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

    let mut out = if contains_ascii_ci(text, b"times") {
        let s = RE_HUNDRED_THOUSAND_MULT
            .replace_all(text, |caps: &regex::Captures| {
                let num = spoken_number_to_digits(&caps[1]).unwrap_or(&caps[1]);
                format!("{num}x {}", &caps[2])
            })
            .into_owned();
        RE_SMALL_MULT
            .replace_all(&s, |caps: &regex::Captures| {
                let num = spoken_number_to_digits(&caps[1]).unwrap_or(&caps[1]);
                format!("{num}x {}", &caps[2])
            })
            .into_owned()
    } else {
        text.to_string()
    };

    if out.contains(',') {
        out = RE_THREE_SEQ
            .replace_all(&out, |caps: &regex::Captures| {
                let n1 = spoken_number_to_digits(&caps[1]).unwrap_or(&caps[1]);
                let n2 = spoken_number_to_digits(&caps[2]).unwrap_or(&caps[2]);
                let conj = &caps[3];
                let n3 = spoken_number_to_digits(&caps[4]).unwrap_or(&caps[4]);
                format!("{n1}, {n2}, {conj} {n3}")
            })
            .into_owned();
    }

    if contains_ascii_ci(&out, b" or ") || contains_ascii_ci(&out, b" to ") {
        out = RE_TWO_SEQ
            .replace_all(&out, |caps: &regex::Captures| {
                let n1 = spoken_number_to_digits(&caps[1]).unwrap_or(&caps[1]);
                let conj = &caps[2];
                let n2 = spoken_number_to_digits(&caps[3]).unwrap_or(&caps[3]);
                format!("{n1} {conj} {n2}")
            })
            .into_owned();
    }

    out = RE_LABELED_NUM
        .replace_all(&out, |caps: &regex::Captures| {
            let label = &caps[1];
            let n = spoken_number_to_digits(&caps[2]).unwrap_or(&caps[2]);
            format!("{label} {n}")
        })
        .into_owned();

    if contains_ascii_ci(&out, b"percent") {
        out = RE_PERCENT
            .replace_all(&out, |caps: &regex::Captures| {
                let n = spoken_number_to_digits(&caps[1]).unwrap_or(&caps[1]);
                format!("{n}%")
            })
            .into_owned();
    }

    out = RE_UNIT_QTY
        .replace_all(&out, |caps: &regex::Captures| {
            let n = spoken_number_to_digits(&caps[1]).unwrap_or(&caps[1]);
            format!("{n} {}", &caps[2])
        })
        .into_owned();

    out
}

/// Result of parsing inline spoken formatting/action commands before cleanup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceCommandParse {
    /// Transcript with `"new line"` / `"new paragraph"` protected as `[[NL]]` / `[[NP]]`
    /// and trailing `"press enter"` stripped.
    pub text: String,
    /// True when the speaker ended with `"press enter"` / `"hit enter"`.
    pub submit_enter: bool,
    /// Trailing line breaks requested right at the end of the dictation.
    pub trailing_breaks: String,
}

/// Extract per-dictation spoken voice commands (`"new line"`, `"next line"`,
/// `"new paragraph"`, and trailing `"press enter"` / `"hit enter"`).
pub fn extract_voice_commands(raw: &str, enabled: bool) -> VoiceCommandParse {
    if !enabled || raw.trim().is_empty() {
        return VoiceCommandParse {
            text: raw.to_string(),
            submit_enter: false,
            trailing_breaks: String::new(),
        };
    }

    static RE_PRESS_ENTER: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"(?i)[\s,.;:]*\b(?:press|hit)\s+enter\b[\s.!?]*$").unwrap());
    static RE_NEW_PARA: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"(?i)[\s,.]*\bnew\s+paragraph\b[\s,.]*").unwrap());
    static RE_NEW_LINE: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"(?i)[\s,.]*\b(?:new|next)\s+line\b[\s,.]*").unwrap());
    static RE_TRAIL_TOKENS: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"(?:\s*\[\[N[PL]\]\]\s*)+$").unwrap());

    let mut submit_enter = false;
    let stripped = if RE_PRESS_ENTER.is_match(raw) {
        submit_enter = true;
        RE_PRESS_ENTER.replace(raw, "").into_owned()
    } else {
        raw.to_string()
    };

    let with_para = RE_NEW_PARA.replace_all(&stripped, " [[NP]] ").into_owned();
    let with_lines = RE_NEW_LINE.replace_all(&with_para, " [[NL]] ").into_owned();

    let mut trailing_breaks = String::new();
    let body = if let Some(m) = RE_TRAIL_TOKENS.find(&with_lines) {
        let tok_slice = m.as_str();
        for tok in tok_slice.split_whitespace() {
            if tok == "[[NP]]" {
                trailing_breaks.push_str("\n\n");
            } else if tok == "[[NL]]" {
                trailing_breaks.push('\n');
            }
        }
        with_lines[..m.start()].trim().to_string()
    } else {
        with_lines.trim().to_string()
    };

    VoiceCommandParse {
        text: body,
        submit_enter,
        trailing_breaks,
    }
}

/// Restore `[[NL]]` / `[[NP]]` tokens after Stage-2 cleanup (or deterministic fallback)
/// into real newlines and capitalize the first ASCII letter of each new line.
pub fn restore_voice_command_tokens(text: &str, trailing_breaks: &str) -> String {
    static RE_NP: Lazy<Regex> = Lazy::new(|| Regex::new(r"\s*\[\[NP\]\]\s*").unwrap());
    static RE_NL: Lazy<Regex> = Lazy::new(|| Regex::new(r"\s*\[\[NL\]\]\s*").unwrap());

    let mut out = RE_NP.replace_all(text, "\n\n").into_owned();
    out = RE_NL.replace_all(&out, "\n").into_owned();

    // Capitalize the first alphabetic character right after a newline.
    let mut fixed = String::with_capacity(out.len() + trailing_breaks.len());
    let mut after_nl = false;
    for ch in out.trim().chars() {
        if ch == '\n' {
            fixed.push(ch);
            after_nl = true;
        } else if after_nl && ch.is_ascii_lowercase() {
            fixed.push(ch.to_ascii_uppercase());
            after_nl = false;
        } else {
            fixed.push(ch);
            if !ch.is_whitespace() {
                after_nl = false;
            }
        }
    }
    fixed.push_str(trailing_breaks);
    fixed
}

/// Replace matched spoken snippet triggers with LLM-safe tokens (`[[SNIP_0]]`) before
/// Stage 2 so URLs, emails, and multi-line templates are preserved verbatim.
pub fn protect_voice_snippets(
    text: &str,
    snippets: &[VoiceSnippet],
) -> (String, Vec<(String, String)>) {
    let mut active: Vec<(&str, &str)> = snippets
        .iter()
        .filter_map(|s| {
            let trig = s.trigger.trim();
            let body = s.text.as_str();
            if trig.is_empty() || body.trim().is_empty() {
                None
            } else {
                Some((trig, body))
            }
        })
        .collect();

    if active.is_empty() {
        return (text.to_string(), Vec::new());
    }

    // Longer triggers match first so "my work booking link" wins over "my booking link".
    active.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

    let mut out = text.to_string();
    let mut replacements: Vec<(String, String)> = Vec::new();
    for (trigger, body) in active {
        let token = format!("[[SNIP_{}]]", replacements.len());
        if let Some((replaced, matched)) = replace_whole_word_ascii_ci(&out, trigger, &token, true)
        {
            if matched {
                out = replaced;
                replacements.push((token, body.to_string()));
            }
            continue;
        }
        let escaped = regex::escape(trigger);
        let starts_word = trigger.chars().next().is_some_and(char::is_alphanumeric);
        let ends_word = trigger.chars().last().is_some_and(char::is_alphanumeric);
        let pattern = format!(
            "(?i){}{}{}[.!]?",
            if starts_word { r"\b" } else { "" },
            escaped,
            if ends_word { r"\b" } else { "" },
        );
        if let Ok(re) = Regex::new(&pattern) {
            if re.is_match(&out) {
                out = re.replace_all(&out, token.as_str()).into_owned();
                replacements.push((token, body.to_string()));
            }
        }
    }
    (out, replacements)
}

/// Expand `[[SNIP_N]]` tokens back to their exact snippet text (and fall back to direct
/// trigger replacement in case a model dropped/altered a token).
pub fn restore_voice_snippets(
    text: &str,
    replacements: &[(String, String)],
    snippets: &[VoiceSnippet],
) -> String {
    let mut out = text.to_string();
    for (token, body) in replacements {
        out = out.replace(token, body);
    }
    if replacements.is_empty() && !snippets.is_empty() {
        let (protected, matched) = protect_voice_snippets(&out, snippets);
        if !matched.is_empty() {
            out = protected;
            for (token, body) in matched {
                out = out.replace(&token, &body);
            }
        }
    }
    out
}

/// Parse a wake-phrase command (`"Hey Mandy, write a polite follow-up for Tuesday"`).
/// Returns the spoken instruction after the wake phrase when matched.
/// Zero-regex fast ASCII prefix parser (~10 ns vs ~15 us for regex compilation).
pub fn parse_wake_command(raw: &str, wake_word: &str) -> Option<String> {
    let trimmed = raw.trim_start();
    let tb = trimmed.as_bytes();

    // Fast reject: must start with "hey", "okay", or "ok" (case-insensitive).
    let after_greeting = if tb.len() >= 3 && tb[..3].eq_ignore_ascii_case(b"hey") {
        &trimmed[3..]
    } else if tb.len() >= 4 && tb[..4].eq_ignore_ascii_case(b"okay") {
        &trimmed[4..]
    } else if tb.len() >= 2 && tb[..2].eq_ignore_ascii_case(b"ok") {
        &trimmed[2..]
    } else {
        return None;
    };

    // Optional comma, then at least one whitespace character.
    let after_comma = after_greeting.strip_prefix(',').unwrap_or(after_greeting);
    let after_ws = after_comma.trim_start();
    if after_ws.len() == after_comma.len() {
        return None;
    }

    let wake_clean: String = wake_word
        .trim()
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == ' ' || *c == '-')
        .collect();
    if wake_clean.is_empty() {
        return None;
    }

    let after_wake = if wake_clean.is_ascii() && after_ws.len() >= wake_clean.len() {
        if after_ws.is_char_boundary(wake_clean.len())
            && after_ws[..wake_clean.len()].eq_ignore_ascii_case(&wake_clean)
        {
            &after_ws[wake_clean.len()..]
        } else {
            return None;
        }
    } else {
        let lower_ws = after_ws.to_lowercase();
        let lower_wake = wake_clean.to_lowercase();
        if !lower_ws.starts_with(&lower_wake) {
            return None;
        }
        let wake_chars = wake_clean.chars().count();
        let byte_end = after_ws
            .char_indices()
            .nth(wake_chars)
            .map(|(idx, _)| idx)
            .unwrap_or(after_ws.len());
        &after_ws[byte_end..]
    };

    // Optional single punctuation mark (`,`, `.`, `!`, `?`, `:`), then 1+ whitespace.
    let after_punct = after_wake
        .strip_prefix([',', '.', '!', '?', ':'])
        .unwrap_or(after_wake);
    let instruction_raw = after_punct.trim_start();
    if instruction_raw.len() == after_punct.len() {
        return None;
    }
    let instruction = instruction_raw.trim();
    if instruction.is_empty() {
        None
    } else {
        Some(instruction.to_string())
    }
}

/// Instant `<0.1 ms` deterministic cleanup for short trivial utterances (`< 7` words)
/// with no self-correction, list cue, style override, wake command, selection, or
/// phonetically matched on-screen term — saving GPU wakeups and LLM latency.
pub fn try_short_utterance_fast_path(
    raw_transcript: &str,
    settings: &AppSettings,
    request: &PostProcessRequest<'_>,
) -> Option<String> {
    if !settings.context.short_utterance_fast_path {
        return None;
    }
    if !matches!(settings.style_mode, StyleMode::Auto | StyleMode::Clean) {
        return None;
    }
    if request.context.is_some_and(|c| c.has_selected_text()) {
        return None;
    }
    if settings.context.wake_command_enabled
        && parse_wake_command(raw_transcript, &settings.context.command_wake_word).is_some()
    {
        return None;
    }

    let trimmed = raw_transcript.trim();
    let word_count = trimmed.split_whitespace().count();
    if word_count == 0 || word_count >= 10 {
        return None;
    }

    // For 7..9 word utterances, stay conservative: require a single clean clause
    // with no internal sentence boundary so multi-sentence dictations still get
    // full Stage-2 punctuation & polish.
    if word_count >= 7 {
        let interior = trimmed.trim_end_matches(['.', '!', '?']);
        if interior.contains(['.', '!', '?', ';', ':', '\n']) {
            return None;
        }
    }

    // Never skip LLM on self-corrections, lists, or spoken voice-command/snippet tokens.
    static RE_COMPLEX: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r"(?i)\b(?:actually|i mean|no wait|wait no|scratch that|rather|instead|never mind|nevermind|first|second|third|bullet)\b",
        )
        .unwrap()
    });
    if RE_COMPLEX.is_match(trimmed) {
        return None;
    }

    // Never skip LLM if an on-screen OCR/window term phonetically matches a spoken word!
    if context::has_matching_screen_terms(trimmed, request.context) {
        return None;
    }

    static RE_FILLERS: Lazy<Regex> =
        Lazy::new(|| Regex::new(r"(?i)\b(?:um+|uh+|erm+|uhm+|you know|like,)\b[,.]?\s*").unwrap());
    static RE_SPACE_PUNCT: Lazy<Regex> = Lazy::new(|| Regex::new(r"\s+([,.!?])").unwrap());
    static RE_MULTI_SPACE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\s{2,}").unwrap());

    let mut out = RE_FILLERS.replace_all(trimmed, "").into_owned();
    out = apply_dictionary_mappings_fallback(&out, request.dictionary_mappings);
    out = normalize_spoken_numbers_and_multipliers(&out);
    out = RE_SPACE_PUNCT.replace_all(&out, "$1").into_owned();
    out = RE_MULTI_SPACE.replace_all(&out, " ").trim().to_string();

    if out.is_empty() {
        return None;
    }

    // Capitalize first ASCII letter when not a code token / URL / snippet placeholder.
    if !out.starts_with("[[") && !out.starts_with("http") {
        let mut chars = out.chars();
        if let Some(first) = chars.next() {
            if first.is_ascii_lowercase() {
                out = format!("{}{}", first.to_ascii_uppercase(), chars.as_str());
            }
        }
    }

    // Add terminal period only if missing terminal punctuation and not ending in a token/URL.
    if !out.ends_with(['.', '!', '?', ':', ';']) && !out.ends_with("]]") {
        // Simple question heuristic for short questions ("how are you", "what time is it").
        let lower = out.to_ascii_lowercase();
        let is_question = lower.starts_with("who ")
            || lower.starts_with("what ")
            || lower.starts_with("where ")
            || lower.starts_with("when ")
            || lower.starts_with("why ")
            || lower.starts_with("how ")
            || lower.starts_with("can you ")
            || lower.starts_with("do you ")
            || lower.starts_with("did you ")
            || lower.starts_with("is it ")
            || lower.starts_with("are you ");
        out.push(if is_question { '?' } else { '.' });
    }

    Some(out)
}

/// Execute Stage-2 post-processing with support for the managed/external local
/// `llama-server` sidecar, cloud providers, automatic failover, spoken snippets,
/// voice commands, wake-phrase Command Mode, style modes, and short-utterance fast-path.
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

    // Protect spoken snippets before any LLM/fast-path processing so URLs & templates
    // come through verbatim.
    let (snippet_safe_input, snippet_tokens) =
        protect_voice_snippets(request.raw_transcript, &settings.voice_snippets);

    // StyleMode::Raw bypasses LLM completely (instant, 0 GPU/cloud usage) while still
    // applying dictionary mappings, unambiguous on-screen term rescue, snippets, and formatting.
    if settings.style_mode == StyleMode::Raw {
        let mapped =
            apply_dictionary_mappings_fallback(&snippet_safe_input, request.dictionary_mappings);
        let screen_rescued = context::apply_screen_term_replacements(&mapped, request.context);
        let restored =
            restore_voice_snippets(&screen_rescued, &snippet_tokens, &settings.voice_snippets);
        return PostProcessOutcome::Done(restored);
    }

    let wake_instruction = if settings.context.wake_command_enabled {
        parse_wake_command(&snippet_safe_input, &settings.context.command_wake_word)
    } else {
        None
    };

    // Short-utterance fast-path (<7 trivial words, no correction/list/on-screen term/style override):
    // skip LLM round-trip for <1ms latency and lower GPU load.
    if previous_cleaned_tail.is_none() && wake_instruction.is_none() {
        let fast_req = PostProcessRequest {
            raw_transcript: &snippet_safe_input,
            custom_words: request.custom_words,
            dictionary_mappings: request.dictionary_mappings,
            context: request.context,
        };
        if let Some(fast_out) =
            try_short_utterance_fast_path(&snippet_safe_input, settings, &fast_req)
        {
            debug!("Stage-2 short-utterance fast path applied (<7 words)");
            let restored =
                restore_voice_snippets(&fast_out, &snippet_tokens, &settings.voice_snippets);
            return PostProcessOutcome::Done(restored);
        }
    }

    let Some(prompt_template) = resolve_selected_prompt(settings) else {
        debug!("Stage-2 post-processing skipped: no prompt configured");
        return PostProcessOutcome::Failed;
    };

    let selected_text = request
        .context
        .filter(|c| !c.redacted_for_privacy)
        .and_then(|c| c.selected_text.as_deref());

    // Compute screen matches AND repeated active-window topic terms in a SINGLE corpus pass,
    // pre-apply high-confidence rescues, and pass both directly into the prompt builder so
    // dense 48KB OCR screens are scanned only ONCE per dictation.
    let (pre_rescued_input, precomputed_llm_matches, precomputed_repeated_terms) =
        if wake_instruction.is_none() && selected_text.is_none() {
            let analysis = context::analyze_screen_context(&snippet_safe_input, request.context);
            let rescued =
                context::apply_screen_term_matches(&snippet_safe_input, &analysis.matches);
            let remaining: Vec<context::ScreenTermMatch> = analysis
                .matches
                .into_iter()
                .filter(|m| !m.auto_replace)
                .collect();
            (rescued, Some(remaining), Some(analysis.repeated_terms))
        } else {
            (snippet_safe_input.clone(), None, None)
        };

    let (system_prompt, effective_raw_for_llm) = if let Some(ref instruction) = wake_instruction {
        let sys = build_system_prompt(
            WAKE_GENERATE_SYSTEM_PROMPT,
            request.custom_words,
            request.dictionary_mappings,
        );
        (sys, instruction.as_str())
    } else {
        let mut base = prompt_template;
        if !snippet_tokens.is_empty()
            || pre_rescued_input.contains("[[NL]]")
            || pre_rescued_input.contains("[[NP]]")
        {
            base.push_str("\n\nKeep placeholder tokens like [[NL]], [[NP]], and [[SNIP_0]] exactly as written.");
        }
        let sys = build_system_prompt(&base, request.custom_words, request.dictionary_mappings);
        (sys, pre_rescued_input.as_str())
    };

    let user_content = context::format_user_message_with_precomputed_analysis(
        effective_raw_for_llm,
        request.context,
        previous_cleaned_tail,
        settings.style_mode,
        precomputed_llm_matches.as_deref(),
        precomputed_repeated_terms.as_deref(),
    );
    let max_tokens = if wake_instruction.is_some() && selected_text.is_none() {
        // Generative wake command ("Hey Mandy, write a short email...") needs generous room.
        1024
    } else {
        dynamic_max_tokens(effective_raw_for_llm, selected_text)
    };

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

    // Deterministic safety net: ensure explicit spoken -> written dictionary mappings,
    // protected snippets, and unambiguous numeric/multiplier forms always land cleanly.
    // Note: we intentionally do NOT run regex OCR auto-replacement over Stage-2 LLM output
    // because the LLM has full sentence context to decide whether an on-screen term applies;
    // regex OCR rescue runs only in Raw/non-LLM/fallback paths.
    match outcome {
        PostProcessOutcome::Done(text) => {
            // Guard against small-model prompt regurgitation (e.g. echoing Personal Dictionary
            // or <context> headers into the output): fall back cleanly instead of pasting garbage.
            if text.contains("Personal Dictionary (always prefer")
                || text.contains("Personal Dictation (always prefer")
                || text.contains("Repeated terms on screen (use ONLY")
                || text.contains("On-screen terms matching spoken words (use ONLY")
                || text.contains("<context>")
                || text.contains("</context>")
            {
                warn!("Stage-2 LLM echoed prompt/context markers; rejecting corrupted output");
                return PostProcessOutcome::Failed;
            }
            let mapped = apply_dictionary_mappings_fallback(&text, request.dictionary_mappings);
            let normalized = normalize_spoken_numbers_and_multipliers(&mapped);
            let restored =
                restore_voice_snippets(&normalized, &snippet_tokens, &settings.voice_snippets);
            PostProcessOutcome::Done(restored)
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
    cleaned_with_context: bool,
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
        st.cleaned_with_context = true;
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
        st.cleaned_with_context = true;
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

            // Never speculatively clean in Command/Edit Mode, Raw mode, or wake-phrase commands.
            let skip_for_command_mode = settings.style_mode == StyleMode::Raw
                || ctx.as_ref().is_some_and(|c| c.has_selected_text())
                || (settings.context.wake_command_enabled
                    && parse_wake_command(&new_raw_prefix, &settings.context.command_wake_word)
                        .is_some());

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
                        st.cleaned_with_context &= ctx.is_some();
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

        // Wait briefly (up to 1500 ms) if a speculative chunk is already running on the GPU
        // so we reuse its work and never fire a duplicate identical completion on `--parallel 1`.
        if wait_needed {
            let wait_deadline = Instant::now() + Duration::from_millis(1500);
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

        let (cleaned_raw_prefix, cleaned_output, cleaned_with_context) = {
            let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if st.session_id == session_id {
                (
                    st.cleaned_raw_prefix.clone(),
                    st.cleaned_output.clone(),
                    st.cleaned_with_context,
                )
            } else {
                (String::new(), String::new(), false)
            }
        };

        let in_command_mode = settings.style_mode == StyleMode::Raw
            || request.context.is_some_and(|c| c.has_selected_text())
            || (settings.context.wake_command_enabled
                && parse_wake_command(request.raw_transcript, &settings.context.command_wake_word)
                    .is_some());
        let missed_prefix_screen_terms = !cleaned_with_context
            && !cleaned_raw_prefix.is_empty()
            && context::has_matching_screen_terms(&cleaned_raw_prefix, request.context);
        if !in_command_mode
            && !missed_prefix_screen_terms
            && !cleaned_raw_prefix.is_empty()
            && !cleaned_output.is_empty()
        {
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
    for w in final_raw.split_whitespace() {
        let nw = norm_word(w);
        if nw.is_empty() {
            continue;
        }
        if matched < prefix_words.len() && nw == prefix_words[matched] {
            matched += 1;
            if matched == prefix_words.len() {
                let off = w.as_ptr() as usize - final_raw.as_ptr() as usize;
                let end_byte = off + w.len();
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
                record_cloud_usage(&extracted);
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
                record_cloud_usage(&cleaned);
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
        settings.context.short_utterance_fast_path = false;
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

    #[test]
    fn voice_commands_and_snippets_preserve_newlines_enter_and_urls() {
        let parsed = extract_voice_commands(
            "Sounds good new line thanks new paragraph see you Monday press enter",
            true,
        );
        assert!(parsed.submit_enter);
        assert_eq!(
            parsed.text,
            "Sounds good [[NL]] thanks [[NP]] see you Monday"
        );
        let restored = restore_voice_command_tokens(&parsed.text, &parsed.trailing_breaks);
        assert_eq!(restored, "Sounds good\nThanks\n\nSee you Monday");

        let snippets = vec![VoiceSnippet {
            id: "1".into(),
            trigger: "my booking link".into(),
            text: "https://cal.com/aryan/30min".into(),
        }];
        let (protected, tokens) =
            protect_voice_snippets("Sure, use my booking link anytime.", &snippets);
        assert!(protected.contains("[[SNIP_0]]"));
        let expanded = restore_voice_snippets(&protected, &tokens, &snippets);
        assert_eq!(expanded, "Sure, use https://cal.com/aryan/30min anytime.");
    }

    #[test]
    fn wake_command_and_short_utterance_fast_path_behave_safely() {
        assert_eq!(
            parse_wake_command(
                "Hey Mandy, write a short polite decline for Friday",
                "Mandy"
            ),
            Some("write a short polite decline for Friday".to_string())
        );
        assert_eq!(
            parse_wake_command("Okay Mandy write three bullets", "Mandy"),
            Some("write three bullets".to_string())
        );
        assert_eq!(
            parse_wake_command("Send this to Mandy tomorrow", "Mandy"),
            None
        );

        // Short trivial phrase uses fast path (no HTTP call even with dead port)
        let mut settings = get_default_settings();
        settings.post_process_provider_id = LOCAL_LLM_PROVIDER_ID.to_string();
        settings.local_llm.mode = LocalLlmMode::External;
        settings.local_llm.external_base_url = "http://127.0.0.1:1".to_string();
        settings.local_llm.external_model = "gemma".to_string();
        let req = PostProcessRequest {
            raw_transcript: "um sounds good to me",
            custom_words: &[],
            dictionary_mappings: &[],
            context: None,
        };
        let out = tauri::async_runtime::block_on(run_stage2(&settings, None, &req));
        assert_eq!(
            out,
            PostProcessOutcome::Done("Sounds good to me.".to_string())
        );

        // Short phrase with on-screen phonetic match MUST NOT skip LLM
        let ctx = ContextCapture {
            window_title: "Tripo3D Studio".into(),
            ..Default::default()
        };
        let req_ocr = PostProcessRequest {
            raw_transcript: "open tripod now",
            custom_words: &[],
            dictionary_mappings: &[],
            context: Some(&ctx),
        };
        assert!(try_short_utterance_fast_path("open tripod now", &settings, &req_ocr).is_none());

        // Short phrase with a contextually suspicious word ("cash") or OOV gibberish ("amarchy")
        // when those terms repeat on the active screen MUST yield to Stage-2 LLM, while an
        // unrelated everyday short reply STILL uses the fast path.
        let discord_ctx = ContextCapture {
            app_name: "Discord.exe".into(),
            window_title: "Discord".into(),
            active_screen_text: Some(
                "user1: I love cachyos and omarchy\nuser2: cachyos is fast, omarchy too\n".into(),
            ),
            ..Default::default()
        };
        let req_ctx_cash = PostProcessRequest {
            raw_transcript: "I installed cash today",
            custom_words: &[],
            dictionary_mappings: &[],
            context: Some(&discord_ctx),
        };
        assert!(
            try_short_utterance_fast_path("I installed cash today", &settings, &req_ctx_cash)
                .is_none()
        );
        let req_ctx_gibberish = PostProcessRequest {
            raw_transcript: "try out amarchy now",
            custom_words: &[],
            dictionary_mappings: &[],
            context: Some(&discord_ctx),
        };
        assert!(try_short_utterance_fast_path(
            "try out amarchy now",
            &settings,
            &req_ctx_gibberish
        )
        .is_none());
        let req_ctx_normal = PostProcessRequest {
            raw_transcript: "sounds good thanks",
            custom_words: &[],
            dictionary_mappings: &[],
            context: Some(&discord_ctx),
        };
        assert_eq!(
            try_short_utterance_fast_path("sounds good thanks", &settings, &req_ctx_normal),
            Some("Sounds good thanks.".to_string())
        );

        // StyleMode::Raw bypasses LLM and expands snippets directly
        settings.style_mode = StyleMode::Raw;
        settings.voice_snippets = vec![VoiceSnippet {
            id: "s1".into(),
            trigger: "my repo".into(),
            text: "https://github.com/Axyl07/Mandy".into(),
        }];
        let req_raw = PostProcessRequest {
            raw_transcript: "check my repo",
            custom_words: &[],
            dictionary_mappings: &[],
            context: None,
        };
        let raw_out = tauri::async_runtime::block_on(run_stage2(&settings, None, &req_raw));
        assert_eq!(
            raw_out,
            PostProcessOutcome::Done("check https://github.com/Axyl07/Mandy".to_string())
        );
    }
}
