//! Official Telegram TinyASR model registry and gzip decompression helpers.
//!
//! Telegram's `TelegramMessenger/TinyASR` repository publishes quantized INT4
//! Zipformer speech recognition packs (~29–38 MiB gzipped each, 37 language
//! packs covering 75 languages & script variants) plus a shared Silero VAD
//! ONNX file (`models/silero_vad.onnx.gz`, ~1.9 MiB).
//!
//! Each pack is downloaded via Mandy's standard Hugging Face downloader into
//! the shared HF cache and atomically decompressed into `<models_dir>/tinyasr/`
//! so the isolated worker process can stream-load `.tzf` weights directly from
//! disk (`tinyasr::Models::load_file`) with minimal RAM (~46–100 MiB).

use crate::managers::model::{ModelInfo, ModelSource};
use anyhow::{Context, Result};
use flate2::read::GzDecoder;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter};
use std::path::{Path, PathBuf};

/// Official Hugging Face repository hosting Telegram's TinyASR packs.
pub const TINYASR_REPO_ID: &str = "TelegramMessenger/TinyASR";

/// Pinned commit SHA of `TelegramMessenger/TinyASR` matching `tinyasr` v10 format.
pub const TINYASR_REVISION: &str = "688bb321efd4609a4ff1378647faba0a6ce4e48e";

/// Shared Silero VAD file inside `TelegramMessenger/TinyASR` required by `tinyasr::Models::load_file`.
pub const TINYASR_VAD_HF_FILENAME: &str = "models/silero_vad.onnx.gz";
pub const TINYASR_VAD_SIZE_BYTES: u64 = 1_936_861;
pub const TINYASR_VAD_LOCAL_NAME: &str = "silero_vad.onnx";

/// Subdirectory inside Mandy's `models_dir` storing uncompressed `.tzf` packs and `silero_vad.onnx`.
pub const TINYASR_SUBDIR: &str = "tinyasr";

/// Prefix for all TinyASR model IDs in Mandy's registry.
pub const TINYASR_ID_PREFIX: &str = "tinyasr-";

/// Static specification for one Telegram TinyASR language pack.
#[derive(Debug, Clone, Copy)]
pub struct TinyAsrPackSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    /// Path inside `TelegramMessenger/TinyASR`, e.g. `"models/en-ru-uk.tzf.gz"`.
    pub hf_filename: &'static str,
    /// Uncompressed filename inside `<models_dir>/tinyasr/`, e.g. `"en-ru-uk.tzf"`.
    pub local_filename: &'static str,
    /// Exact gzipped download size in bytes from Hugging Face.
    pub size_bytes: u64,
    /// Primary ISO language codes supported by this pack (matches `TelegramMessenger/TinyASR/models.json`).
    pub languages: &'static [&'static str],
    /// Normalized 0..100 accuracy score (derived from Telegram's published FLEURS/CommonVoice benchmarks).
    pub accuracy_score: f32,
    /// Normalized 0..100 speed score (~40–120× realtime on desktop CPUs).
    pub speed_score: f32,
}

pub const TINYASR_PACKS: &[TinyAsrPackSpec] = &[
    TinyAsrPackSpec {
        id: "tinyasr-en-ru-uk",
        name: "TinyASR (English, Russian, Ukrainian)",
        description: "Ultra-light 32 MB INT4 Zipformer by Telegram. Fast local CPU streaming with punctuation.",
        hf_filename: "models/en-ru-uk.tzf.gz",
        local_filename: "en-ru-uk.tzf",
        size_bytes: 33_400_935,
        languages: &["en", "ru", "uk"],
        accuracy_score: 70.0,
        speed_score: 96.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-en-es-it-pt",
        name: "TinyASR (Spanish, Italian, Portuguese)",
        description: "Ultra-light 31 MB INT4 Zipformer by Telegram. Fast local CPU streaming with punctuation.",
        hf_filename: "models/en-es-it-pt.tzf.gz",
        local_filename: "en-es-it-pt.tzf",
        size_bytes: 32_201_841,
        languages: &["es", "it", "pt"],
        accuracy_score: 70.0,
        speed_score: 96.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-fr-de",
        name: "TinyASR (French, German)",
        description: "Ultra-light 31 MB INT4 Zipformer by Telegram. Fast local CPU streaming with punctuation.",
        hf_filename: "models/fr-de.tzf.gz",
        local_filename: "fr-de.tzf",
        size_bytes: 32_274_593,
        languages: &["fr", "de"],
        accuracy_score: 69.0,
        speed_score: 96.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-hi-mr-ur",
        name: "TinyASR (Hindi, Marathi, Urdu)",
        description: "Ultra-light 30 MB INT4 Zipformer by Telegram. Fast local CPU streaming with punctuation.",
        hf_filename: "models/hi-mr-ur.tzf.gz",
        local_filename: "hi-mr-ur.tzf",
        size_bytes: 31_845_582,
        languages: &["hi", "mr", "ur"],
        accuracy_score: 68.0,
        speed_score: 96.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-zh",
        name: "TinyASR (Chinese)",
        description: "Ultra-light 36 MB INT4 Zipformer by Telegram for Simplified and Traditional Chinese.",
        hf_filename: "models/zh.tzf.gz",
        local_filename: "zh.tzf",
        size_bytes: 37_248_428,
        languages: &["zh"],
        accuracy_score: 69.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-ja",
        name: "TinyASR (Japanese)",
        description: "Ultra-light 37 MB INT4 Zipformer by Telegram for Japanese with fast CPU streaming.",
        hf_filename: "models/ja.tzf.gz",
        local_filename: "ja.tzf",
        size_bytes: 38_764_152,
        languages: &["ja"],
        accuracy_score: 68.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-ko",
        name: "TinyASR (Korean)",
        description: "Ultra-light 36 MB INT4 Zipformer by Telegram for Korean with fast CPU streaming.",
        hf_filename: "models/ko.tzf.gz",
        local_filename: "ko.tzf",
        size_bytes: 37_771_646,
        languages: &["ko"],
        accuracy_score: 68.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-ar",
        name: "TinyASR (Arabic)",
        description: "Ultra-light 30 MB INT4 Zipformer by Telegram covering Modern Standard and regional Arabic.",
        hf_filename: "models/ar.tzf.gz",
        local_filename: "ar.tzf",
        size_bytes: 31_288_180,
        languages: &["ar"],
        accuracy_score: 67.0,
        speed_score: 96.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-pl-cs-sk",
        name: "TinyASR (Polish, Czech, Slovak)",
        description: "Ultra-light 30 MB INT4 Zipformer by Telegram. Fast local CPU streaming with punctuation.",
        hf_filename: "models/pl-cs-sk.tzf.gz",
        local_filename: "pl-cs-sk.tzf",
        size_bytes: 31_813_763,
        languages: &["pl", "cs", "sk"],
        accuracy_score: 68.0,
        speed_score: 96.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-nl-sv-no-da-is-af",
        name: "TinyASR (Dutch, Nordic, Afrikaans)",
        description: "Ultra-light 37 MB INT4 Zipformer by Telegram for Dutch, Swedish, Norwegian, Danish, Icelandic, and Afrikaans.",
        hf_filename: "models/nl-sv-no-da-is-af.tzf.gz",
        local_filename: "nl-sv-no-da-is-af.tzf",
        size_bytes: 38_278_216,
        languages: &["nl", "sv", "nb", "nn", "da", "is", "af"],
        accuracy_score: 68.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-tr-az",
        name: "TinyASR (Turkish, Azerbaijani)",
        description: "Ultra-light 30 MB INT4 Zipformer by Telegram. Fast local CPU streaming with punctuation.",
        hf_filename: "models/tr-az.tzf.gz",
        local_filename: "tr-az.tzf",
        size_bytes: 31_313_496,
        languages: &["tr", "az"],
        accuracy_score: 68.0,
        speed_score: 96.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-vi",
        name: "TinyASR (Vietnamese)",
        description: "Ultra-light 35 MB INT4 Zipformer by Telegram for Vietnamese with fast CPU streaming.",
        hf_filename: "models/vi.tzf.gz",
        local_filename: "vi.tzf",
        size_bytes: 36_794_068,
        languages: &["vi"],
        accuracy_score: 68.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-id-ms",
        name: "TinyASR (Indonesian, Malay)",
        description: "Ultra-light 30 MB INT4 Zipformer by Telegram for Indonesian and Malay.",
        hf_filename: "models/id-ms.tzf.gz",
        local_filename: "id-ms.tzf",
        size_bytes: 31_307_736,
        languages: &["id", "ms"],
        accuracy_score: 68.0,
        speed_score: 96.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-th-lo",
        name: "TinyASR (Thai, Lao)",
        description: "Ultra-light 35 MB INT4 Zipformer by Telegram for Thai and Lao.",
        hf_filename: "models/th-lo.tzf.gz",
        local_filename: "th-lo.tzf",
        size_bytes: 36_804_870,
        languages: &["th", "lo"],
        accuracy_score: 66.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-fa",
        name: "TinyASR (Persian)",
        description: "Ultra-light 34 MB INT4 Zipformer by Telegram for Persian (Farsi).",
        hf_filename: "models/fa.tzf.gz",
        local_filename: "fa.tzf",
        size_bytes: 35_815_690,
        languages: &["fa"],
        accuracy_score: 67.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-he",
        name: "TinyASR (Hebrew)",
        description: "Ultra-light 36 MB INT4 Zipformer by Telegram for Hebrew.",
        hf_filename: "models/he.tzf.gz",
        local_filename: "he.tzf",
        size_bytes: 37_799_563,
        languages: &["he"],
        accuracy_score: 67.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-el",
        name: "TinyASR (Greek)",
        description: "Ultra-light 34 MB INT4 Zipformer by Telegram for Greek.",
        hf_filename: "models/el.tzf.gz",
        local_filename: "el.tzf",
        size_bytes: 35_845_004,
        languages: &["el"],
        accuracy_score: 67.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-ro-sq",
        name: "TinyASR (Romanian, Albanian)",
        description: "Ultra-light 35 MB INT4 Zipformer by Telegram for Romanian and Albanian.",
        hf_filename: "models/ro-sq.tzf.gz",
        local_filename: "ro-sq.tzf",
        size_bytes: 36_809_390,
        languages: &["ro", "sq"],
        accuracy_score: 67.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-hu-fi-et",
        name: "TinyASR (Hungarian, Finnish, Estonian)",
        description: "Ultra-light 36 MB INT4 Zipformer by Telegram for Hungarian, Finnish, and Estonian.",
        hf_filename: "models/hu-fi-et.tzf.gz",
        local_filename: "hu-fi-et.tzf",
        size_bytes: 37_774_766,
        languages: &["hu", "fi", "et"],
        accuracy_score: 67.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-bg-sr-hr-bs-sl-mk",
        name: "TinyASR (South Slavic)",
        description: "Ultra-light 35 MB INT4 Zipformer by Telegram for Bulgarian, Serbian, Croatian, Bosnian, Slovenian, and Macedonian.",
        hf_filename: "models/bg-sr-hr-bs-sl-mk.tzf.gz",
        local_filename: "bg-sr-hr-bs-sl-mk.tzf",
        size_bytes: 36_792_910,
        languages: &["bg", "sr", "hr", "bs", "sl", "mk"],
        accuracy_score: 67.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-ta-te-kn-ml",
        name: "TinyASR (Tamil, Telugu, Kannada, Malayalam)",
        description: "Ultra-light 37 MB INT4 Zipformer by Telegram for South Indian languages.",
        hf_filename: "models/ta-te-kn-ml.tzf.gz",
        local_filename: "ta-te-kn-ml.tzf",
        size_bytes: 38_749_394,
        languages: &["ta", "te", "kn", "ml"],
        accuracy_score: 66.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-gu-bn-pa-si-or-as",
        name: "TinyASR (Gujarati, Punjabi, Sinhala, Odia, Assamese)",
        description: "Ultra-light 37 MB INT4 Zipformer by Telegram for Gujarati, Punjabi, Sinhala, Odia, and Assamese.",
        hf_filename: "models/gu-bn-pa-si-or-as.tzf.gz",
        local_filename: "gu-bn-pa-si-or-as.tzf",
        size_bytes: 38_290_793,
        languages: &["gu", "pa", "si", "or", "as"],
        accuracy_score: 66.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-bn",
        name: "TinyASR (Bengali)",
        description: "Ultra-light 34 MB INT4 Zipformer by Telegram for Bengali.",
        hf_filename: "models/bn.tzf.gz",
        local_filename: "bn.tzf",
        size_bytes: 35_834_382,
        languages: &["bn"],
        accuracy_score: 67.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-be",
        name: "TinyASR (Belarusian)",
        description: "Ultra-light 35 MB INT4 Zipformer by Telegram for Belarusian.",
        hf_filename: "models/be.tzf.gz",
        local_filename: "be.tzf",
        size_bytes: 36_771_925,
        languages: &["be"],
        accuracy_score: 66.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-lt-lv",
        name: "TinyASR (Lithuanian, Latvian)",
        description: "Ultra-light 35 MB INT4 Zipformer by Telegram for Lithuanian and Latvian.",
        hf_filename: "models/lt-lv.tzf.gz",
        local_filename: "lt-lv.tzf",
        size_bytes: 36_807_639,
        languages: &["lt", "lv"],
        accuracy_score: 66.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-yue",
        name: "TinyASR (Cantonese)",
        description: "Ultra-light 38 MB INT4 Zipformer by Telegram for Cantonese.",
        hf_filename: "models/yue.tzf.gz",
        local_filename: "yue.tzf",
        size_bytes: 39_728_127,
        languages: &["yue"],
        accuracy_score: 66.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-am",
        name: "TinyASR (Amharic)",
        description: "Ultra-light 35 MB INT4 Zipformer by Telegram for Amharic.",
        hf_filename: "models/am.tzf.gz",
        local_filename: "am.tzf",
        size_bytes: 36_730_123,
        languages: &["am"],
        accuracy_score: 65.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-ku",
        name: "TinyASR (Kurdish)",
        description: "Ultra-light 35 MB INT4 Zipformer by Telegram for Kurmanji and Sorani Kurdish.",
        hf_filename: "models/ku.tzf.gz",
        local_filename: "ku.tzf",
        size_bytes: 36_787_158,
        languages: &["ku"],
        accuracy_score: 65.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-my",
        name: "TinyASR (Burmese)",
        description: "Ultra-light 34 MB INT4 Zipformer by Telegram for Burmese.",
        hf_filename: "models/my.tzf.gz",
        local_filename: "my.tzf",
        size_bytes: 35_838_550,
        languages: &["my"],
        accuracy_score: 65.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-en-km",
        name: "TinyASR (Khmer)",
        description: "Ultra-light 29 MB INT4 Zipformer by Telegram for Khmer.",
        hf_filename: "models/en-km.tzf.gz",
        local_filename: "en-km.tzf",
        size_bytes: 30_127_841,
        languages: &["km"],
        accuracy_score: 65.0,
        speed_score: 96.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-uz",
        name: "TinyASR (Uzbek)",
        description: "Ultra-light 33 MB INT4 Zipformer by Telegram for Uzbek (Latin and Cyrillic).",
        hf_filename: "models/uz.tzf.gz",
        local_filename: "uz.tzf",
        size_bytes: 34_192_838,
        languages: &["uz"],
        accuracy_score: 66.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-kk-ky",
        name: "TinyASR (Kazakh, Kyrgyz)",
        description: "Ultra-light 36 MB INT4 Zipformer by Telegram for Kazakh and Kyrgyz.",
        hf_filename: "models/kk-ky.tzf.gz",
        local_filename: "kk-ky.tzf",
        size_bytes: 37_766_858,
        languages: &["kk", "ky"],
        accuracy_score: 66.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-tg",
        name: "TinyASR (Tajik)",
        description: "Ultra-light 35 MB INT4 Zipformer by Telegram for Tajik.",
        hf_filename: "models/tg.tzf.gz",
        local_filename: "tg.tzf",
        size_bytes: 36_742_394,
        languages: &["tg"],
        accuracy_score: 65.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-tk",
        name: "TinyASR (Turkmen)",
        description: "Ultra-light 35 MB INT4 Zipformer by Telegram for Turkmen.",
        hf_filename: "models/tk.tzf.gz",
        local_filename: "tk.tzf",
        size_bytes: 36_778_359,
        languages: &["tk"],
        accuracy_score: 65.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-mn",
        name: "TinyASR (Mongolian)",
        description: "Ultra-light 35 MB INT4 Zipformer by Telegram for Mongolian.",
        hf_filename: "models/mn.tzf.gz",
        local_filename: "mn.tzf",
        size_bytes: 36_715_471,
        languages: &["mn"],
        accuracy_score: 65.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-tt-ba",
        name: "TinyASR (Tatar, Bashkir)",
        description: "Ultra-light 36 MB INT4 Zipformer by Telegram for Tatar and Bashkir.",
        hf_filename: "models/tt-ba.tzf.gz",
        local_filename: "tt-ba.tzf",
        size_bytes: 37_754_681,
        languages: &["tt", "ba"],
        accuracy_score: 65.0,
        speed_score: 95.0,
    },
    TinyAsrPackSpec {
        id: "tinyasr-ka-hy",
        name: "TinyASR (Georgian, Armenian)",
        description: "Ultra-light 35 MB INT4 Zipformer by Telegram for Georgian and Armenian.",
        hf_filename: "models/ka-hy.tzf.gz",
        local_filename: "ka-hy.tzf",
        size_bytes: 36_813_389,
        languages: &["ka", "hy"],
        accuracy_score: 66.0,
        speed_score: 95.0,
    },
];

pub fn is_tinyasr_model_id(id: &str) -> bool {
    id.starts_with(TINYASR_ID_PREFIX)
}

pub fn spec_by_id(id: &str) -> Option<&'static TinyAsrPackSpec> {
    TINYASR_PACKS.iter().find(|spec| spec.id == id)
}

pub fn is_tinyasr_path(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    name.ends_with(".tzf") || name.ends_with(".tzf.gz")
}

pub fn tinyasr_dir(models_dir: &Path) -> PathBuf {
    models_dir.join(TINYASR_SUBDIR)
}

pub fn decompressed_pack_path(models_dir: &Path, spec: &TinyAsrPackSpec) -> PathBuf {
    tinyasr_dir(models_dir).join(spec.local_filename)
}

pub fn vad_onnx_path(models_dir: &Path) -> PathBuf {
    tinyasr_dir(models_dir).join(TINYASR_VAD_LOCAL_NAME)
}

/// Build Mandy [`ModelInfo`] entries for all official Telegram TinyASR packs.
pub fn tinyasr_model_infos() -> Vec<ModelInfo> {
    TINYASR_PACKS
        .iter()
        .map(|spec| {
            let size_mb = ((spec.size_bytes + 512 * 1024) / (1024 * 1024)).max(1);
            ModelInfo {
                id: spec.id.to_string(),
                name: spec.name.to_string(),
                description: spec.description.to_string(),
                filename: spec.hf_filename.to_string(),
                source: ModelSource::HuggingFace {
                    repo_id: TINYASR_REPO_ID.to_string(),
                    revision: TINYASR_REVISION.to_string(),
                },
                size_mb,
                is_downloaded: false,
                is_downloading: false,
                partial_size: 0,
                accuracy_score: spec.accuracy_score,
                speed_score: spec.speed_score,
                supports_translation: false,
                is_recommended: false,
                supported_languages: spec.languages.iter().map(|s| (*s).to_string()).collect(),
                supports_language_selection: spec.languages.len() > 1,
                is_custom: false,
                supports_streaming: true,
                supports_language_detection: false,
            }
        })
        .collect()
}

/// Atomically decompress a gzip file (`src_gz`) to `dst_path` if `dst_path` is missing or empty.
pub fn ensure_decompressed(src_gz: &Path, dst_path: &Path) -> Result<()> {
    if dst_path.is_file() && fs::metadata(dst_path).map(|m| m.len() > 0).unwrap_or(false) {
        return Ok(());
    }
    if let Some(parent) = dst_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create TinyASR directory {:?}", parent))?;
    }
    let tmp_path = dst_path.with_extension(format!(
        "{}.tmp-{}",
        dst_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("bin"),
        std::process::id()
    ));

    let copy_result = (|| -> Result<()> {
        let input = File::open(src_gz)
            .with_context(|| format!("failed to open gzip archive {:?}", src_gz))?;
        let mut decoder = GzDecoder::new(BufReader::new(input));
        let output = File::create(&tmp_path)
            .with_context(|| format!("failed to create temporary file {:?}", tmp_path))?;
        let mut writer = BufWriter::new(output);
        io::copy(&mut decoder, &mut writer)
            .with_context(|| format!("failed to decompress {:?} -> {:?}", src_gz, dst_path))?;
        use std::io::Write;
        writer.flush()?;
        Ok(())
    })();

    if let Err(err) = copy_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    fs::rename(&tmp_path, dst_path).with_context(|| {
        let _ = fs::remove_file(&tmp_path);
        format!("failed to finalize decompressed file {:?}", dst_path)
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::collections::HashSet;
    use std::io::Write;

    #[test]
    fn pack_ids_and_filenames_are_unique_and_well_formed() {
        let mut ids = HashSet::new();
        let mut hf_files = HashSet::new();
        let mut local_files = HashSet::new();

        for spec in TINYASR_PACKS {
            assert!(is_tinyasr_model_id(spec.id), "bad id {}", spec.id);
            assert!(ids.insert(spec.id), "duplicate id {}", spec.id);
            assert!(
                spec.hf_filename.starts_with("models/") && spec.hf_filename.ends_with(".tzf.gz"),
                "bad hf filename {}",
                spec.hf_filename
            );
            assert!(
                hf_files.insert(spec.hf_filename),
                "duplicate hf filename {}",
                spec.hf_filename
            );
            assert!(
                spec.local_filename.ends_with(".tzf"),
                "bad local filename {}",
                spec.local_filename
            );
            assert!(
                local_files.insert(spec.local_filename),
                "duplicate local filename {}",
                spec.local_filename
            );
            assert!(!spec.languages.is_empty(), "no languages on {}", spec.id);
            assert!(spec.size_bytes > 10_000_000, "unexpected size {}", spec.id);
        }
        assert!(spec_by_id("tinyasr-en-ru-uk").is_some());
    }

    #[test]
    fn model_infos_advertise_streaming_and_hf_source() {
        let infos = tinyasr_model_infos();
        assert_eq!(infos.len(), TINYASR_PACKS.len());
        let en = infos.iter().find(|m| m.id == "tinyasr-en-ru-uk").unwrap();
        assert!(en.supports_streaming);
        assert!(en.supports_language_selection);
        assert_eq!(en.size_mb, 32);
        assert!(matches!(
            &en.source,
            ModelSource::HuggingFace { repo_id, revision }
                if repo_id == TINYASR_REPO_ID && revision == TINYASR_REVISION
        ));
    }

    #[test]
    fn ensure_decompressed_round_trips_and_is_idempotent() {
        let dir = std::env::temp_dir().join(format!(
            "mandy-tinyasr-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let gz = dir.join("sample.tzf.gz");
        let dst = dir.join("tinyasr").join("sample.tzf");

        let payload = b"tinyasr-unit-test-payload-0123456789";
        let mut enc = GzEncoder::new(File::create(&gz).unwrap(), Compression::fast());
        enc.write_all(payload).unwrap();
        enc.finish().unwrap();

        ensure_decompressed(&gz, &dst).unwrap();
        assert_eq!(fs::read(&dst).unwrap(), payload);

        // Second call succeeds without re-reading gzip
        ensure_decompressed(&gz, &dst).unwrap();
        assert_eq!(fs::read(&dst).unwrap(), payload);

        let _ = fs::remove_dir_all(&dir);
    }
}
