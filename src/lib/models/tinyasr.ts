import {
  languageIdentity,
  modelMatchesLanguage,
  type CatalogModel,
  type MachineTier,
} from "@handy-computer/models";
import type { ModelInfo } from "@/bindings";

export const TINYASR_ID_PREFIX = "tinyasr-";

/** Estimated WER/CER (%) per primary language from Telegram's published TinyASR benchmarks. */
const TINYASR_ERROR_BY_LANG: Record<string, number> = {
  en: 5.8,
  ru: 4.6,
  uk: 5.4,
  es: 4.8,
  it: 5.2,
  pt: 5.6,
  fr: 6.0,
  de: 5.4,
  pl: 5.8,
  cs: 6.4,
  sk: 6.5,
  nl: 6.2,
  sv: 6.5,
  nb: 6.6,
  nn: 7.0,
  da: 6.8,
  hi: 7.4,
  mr: 7.8,
  ur: 7.8,
  zh: 5.8,
  ja: 6.2,
  ko: 6.0,
  ar: 8.4,
  tr: 6.6,
  vi: 6.6,
  id: 6.4,
  ms: 6.8,
};

export const isTinyAsrId = (id: string): boolean =>
  id.startsWith(TINYASR_ID_PREFIX);

export const isTinyAsrModel = (model: CatalogModel | undefined): boolean =>
  !!model && isTinyAsrId(model.id);

export const tinyasrErrorFor = (
  model: CatalogModel,
  language: string,
): number | undefined => {
  if (!modelMatchesLanguage(model, language)) return undefined;
  const id = languageIdentity(language);
  return TINYASR_ERROR_BY_LANG[id] ?? 7.2;
};

/**
 * Estimated wait time (seconds) for a 30-second dictation on CPU.
 * Telegram's TinyASR benchmarks report ~39x-120x realtime on desktop/mobile CPUs.
 */
export const tinyasrWaitSeconds = (tier: MachineTier): number =>
  tier === "cpu" ? 0.6 : 0.35;

/**
 * Synthesizes a `CatalogModel`-compatible descriptor for a Telegram TinyASR pack
 * seeded by the Rust backend so Mandy's Models table renders grades, speed bars,
 * Live preview badges, and language matching identically to catalog models.
 */
export const toTinyAsrCatalogModel = (info: ModelInfo): CatalogModel =>
  ({
    id: info.id,
    name: info.name,
    description: info.description,
    repository: "TelegramMessenger/TinyASR",
    revision: "",
    license: "Apache-2.0",
    family: "tinyasr",
    parameters: 60_000_000,
    languages: info.supported_languages,
    capabilities: {
      streaming: true,
      translate: false,
      languageDetection: false,
      timestamps: true,
    },
    streaming: true,
    translation: false,
    quant: "INT4",
    role: "asr",
    curated: true,
    files: {},
  }) as unknown as CatalogModel;
