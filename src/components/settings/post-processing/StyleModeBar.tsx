import React from "react";
import { useTranslation } from "react-i18next";
import type { StyleMode } from "@/bindings";
import { useSettings } from "@/hooks/useSettings";
import { SettingContainer } from "@/components/ui";

const STYLE_MODES: StyleMode[] = [
  "auto",
  "clean",
  "email",
  "chat",
  "ai_prompt",
  "notes",
  "raw",
];

interface StyleModeBarProps {
  grouped?: boolean;
}

export const StyleModeBar: React.FC<StyleModeBarProps> = React.memo(
  ({ grouped = true }) => {
    const { t } = useTranslation();
    const { getSetting, updateSetting, isUpdating } = useSettings();
    const activeMode: StyleMode = getSetting("style_mode") ?? "auto";
    const busy = isUpdating("style_mode");

    return (
      <SettingContainer
        title={t("settings.postProcessing.styleMode.title")}
        description={t("settings.postProcessing.styleMode.description")}
        descriptionMode="tooltip"
        layout="stacked"
        grouped={grouped}
      >
        <div
          role="radiogroup"
          aria-label={t("settings.postProcessing.styleMode.title")}
          className="flex flex-wrap gap-1.5"
        >
          {STYLE_MODES.map((mode) => {
            const active = activeMode === mode;
            return (
              <button
                key={mode}
                type="button"
                role="radio"
                aria-checked={active}
                disabled={busy}
                onClick={() => void updateSetting("style_mode", mode)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer disabled:opacity-50 ${
                  active
                    ? "bg-logo-primary/20 text-text ring-1 ring-inset ring-logo-primary/40"
                    : "bg-background text-ink-2 border border-line hover:text-text hover:border-line-strong"
                }`}
              >
                {t(`settings.postProcessing.styleMode.options.${mode}`)}
              </button>
            );
          })}
        </div>
      </SettingContainer>
    );
  },
);

StyleModeBar.displayName = "StyleModeBar";
