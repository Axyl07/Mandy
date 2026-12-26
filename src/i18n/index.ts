import i18n from "i18next";
import { initReactI18next } from "react-i18next";
import { locale } from "@tauri-apps/plugin-os";
import enTranslation from "./locales/en/translation.json";
import { LANGUAGE_METADATA } from "./languages";
import { commands } from "@/bindings";
import {
  getLanguageDirection,
  updateDocumentDirection,
  updateDocumentLanguage,
} from "@/lib/utils/rtl";

// Lazy-discover non-English translation files so only English is bundled eagerly
// (~1.6 MB of unused locale JSON is kept out of initial Main & Overlay JS chunks
// and loaded on demand in <1 ms when another language is selected).
const localeModules = import.meta.glob<{ default: Record<string, unknown> }>([
  "./locales/*/translation.json",
  "!./locales/en/translation.json",
]);

const localeLoaders: Record<
  string,
  () => Promise<{ default: Record<string, unknown> }>
> = {};
for (const [path, loader] of Object.entries(localeModules)) {
  const langCode = path.match(/\.\/locales\/(.+)\/translation\.json/)?.[1];
  if (langCode) {
    localeLoaders[langCode] = loader;
  }
}

// Build supported languages list from discovered locales + metadata (en + lazy locales)
export const SUPPORTED_LANGUAGES = ["en", ...Object.keys(localeLoaders)]
  .map((code) => {
    const meta = LANGUAGE_METADATA[code];
    if (!meta) {
      console.warn(`Missing metadata for locale "${code}" in languages.ts`);
      return { code, name: code, nativeName: code, priority: undefined };
    }
    return {
      code,
      name: meta.name,
      nativeName: meta.nativeName,
      priority: meta.priority,
    };
  })
  .sort((a, b) => {
    // Sort by priority first (lower = higher), then alphabetically
    if (a.priority !== undefined && b.priority !== undefined) {
      return a.priority - b.priority;
    }
    if (a.priority !== undefined) return -1;
    if (b.priority !== undefined) return 1;
    return a.name.localeCompare(b.name);
  });

export type SupportedLanguageCode = string;

// Check if a language code is supported
export const getSupportedLanguage = (
  langCode: string | null | undefined,
): SupportedLanguageCode | null => {
  if (!langCode) return null;

  const normalized = langCode.toLowerCase().replace(/_/g, "-");
  const subtags = normalized.split("-");
  const language = subtags[0];
  const isHant = subtags.includes("hant");
  const isHans = subtags.includes("hans");
  const isTraditionalRegion = ["tw", "hk", "mo"].some((region) =>
    subtags.includes(region),
  );

  // Try exact match first
  let supported = SUPPORTED_LANGUAGES.find(
    (lang) => lang.code.toLowerCase() === normalized,
  );
  if (!supported) {
    let fallback = language;
    if (language === "zh" && (isHant || (!isHans && isTraditionalRegion))) {
      fallback = "zh-tw";
    } else if (language === "yue") {
      // Cantonese uses Traditional Chinese unless explicitly tagged as Hans.
      fallback = isHans ? "zh" : "zh-tw";
    }
    supported = SUPPORTED_LANGUAGES.find(
      (lang) => lang.code.toLowerCase() === fallback,
    );
  }
  return supported ? supported.code : null;
};

const lazyLocaleBackend = {
  type: "backend" as const,
  init() {},
  read(
    language: string,
    _namespace: string,
    callback: (
      err: Error | null,
      data?: Record<string, unknown> | false,
    ) => void,
  ) {
    if (language === "en") {
      callback(null, enTranslation as Record<string, unknown>);
      return;
    }
    const loader =
      localeLoaders[language] ??
      Object.entries(localeLoaders).find(
        ([code]) => code.toLowerCase() === language.toLowerCase(),
      )?.[1];
    if (!loader) {
      callback(null, false);
      return;
    }
    loader()
      .then((mod) => callback(null, mod.default))
      .catch((err) =>
        callback(err instanceof Error ? err : new Error(String(err))),
      );
  },
};

// Initialize i18n with English bundled synchronously; other locales load lazily.
i18n
  .use(lazyLocaleBackend)
  .use(initReactI18next)
  .init({
    resources: {
      en: { translation: enTranslation as Record<string, unknown> },
    },
    partialBundledLanguages: true,
    lng: "en",
    fallbackLng: "en",
    interpolation: {
      escapeValue: false, // React already escapes values
    },
    react: {
      useSuspense: false, // Disable suspense for SSR compatibility
    },
  });

// Sync language from app settings (optionally reusing already-fetched app_language
// to avoid redundant IPC round-trips on overlay open).
export const syncLanguageFromSettings = async (
  knownAppLanguage?: string | null,
) => {
  try {
    let appLanguage = knownAppLanguage;
    if (appLanguage === undefined) {
      const result = await commands.getAppSettings();
      appLanguage =
        result.status === "ok" ? (result.data.app_language ?? null) : null;
    }
    if (appLanguage) {
      const supported = getSupportedLanguage(appLanguage);
      if (supported && supported !== i18n.language) {
        await i18n.changeLanguage(supported);
      }
    } else {
      // Fall back to system locale detection if no saved preference
      const systemLocale = await locale();
      const supported = getSupportedLanguage(systemLocale);
      if (supported && supported !== i18n.language) {
        await i18n.changeLanguage(supported);
      }
    }
  } catch (e) {
    console.warn("Failed to sync language from settings:", e);
  }
};

// Run language sync on init
syncLanguageFromSettings();

// Listen for language changes to update HTML dir and lang attributes
i18n.on("languageChanged", (lng) => {
  const dir = getLanguageDirection(lng);
  updateDocumentDirection(dir);
  updateDocumentLanguage(lng);
});

// Re-export RTL utilities for convenience
export { getLanguageDirection, isRTLLanguage } from "@/lib/utils/rtl";

export default i18n;
