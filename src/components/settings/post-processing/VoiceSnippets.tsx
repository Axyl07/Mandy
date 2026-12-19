import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import { ArrowRight, Plus, X } from "lucide-react";
import type { VoiceSnippet } from "@/bindings";
import { useSettings } from "@/hooks/useSettings";
import { SettingContainer, Textarea } from "@/components/ui";
import { Button } from "../../ui/Button";
import { Input } from "../../ui/Input";

export const VoiceSnippets: React.FC = React.memo(() => {
  const { t } = useTranslation();
  const { getSetting, updateSetting, isUpdating } = useSettings();
  const snippets = getSetting("voice_snippets") ?? [];

  const [triggerDraft, setTriggerDraft] = useState("");
  const [textDraft, setTextDraft] = useState("");

  const trimmedTrigger = triggerDraft.trim();
  const trimmedText = textDraft.trim();
  const busy = isUpdating("voice_snippets");

  const handleAdd = () => {
    if (!trimmedTrigger || !trimmedText) return;
    const duplicate = snippets.some(
      (s) => s.trigger.toLowerCase() === trimmedTrigger.toLowerCase(),
    );
    if (duplicate) {
      setTriggerDraft("");
      setTextDraft("");
      return;
    }

    const next: VoiceSnippet = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      trigger: trimmedTrigger,
      text: textDraft.trimEnd(),
    };
    void updateSetting("voice_snippets", [...snippets, next]);
    setTriggerDraft("");
    setTextDraft("");
  };

  const handleRemove = (id: string) => {
    void updateSetting(
      "voice_snippets",
      snippets.filter((s) => s.id !== id),
    );
  };

  return (
    <SettingContainer
      title={t("settings.postProcessing.snippets.title")}
      description={t("settings.postProcessing.snippets.description")}
      descriptionMode="tooltip"
      layout="stacked"
      grouped={true}
    >
      <div className="space-y-3">
        <div className="grid grid-cols-1 gap-2">
          <div className="flex items-center gap-2">
            <Input
              type="text"
              variant="compact"
              className="flex-1 min-w-0"
              value={triggerDraft}
              onChange={(e) => setTriggerDraft(e.target.value)}
              placeholder={t(
                "settings.postProcessing.snippets.triggerPlaceholder",
              )}
              disabled={busy}
            />
            <Button
              variant="primary"
              size="md"
              onClick={handleAdd}
              disabled={!trimmedTrigger || !trimmedText || busy}
              className="inline-flex items-center gap-1 shrink-0"
            >
              <Plus className="w-3.5 h-3.5" strokeWidth={1.75} />
              <span>{t("settings.postProcessing.snippets.add")}</span>
            </Button>
          </div>
          <Textarea
            rows={2}
            value={textDraft}
            onChange={(e) => setTextDraft(e.target.value)}
            placeholder={t("settings.postProcessing.snippets.textPlaceholder")}
            disabled={busy}
            className="text-sm"
          />
        </div>

        {snippets.length > 0 ? (
          <div className="rounded-lg border border-line divide-y divide-line overflow-hidden">
            {snippets.map((item) => (
              <div
                key={item.id}
                className="flex items-start justify-between gap-3 px-3 py-2 text-sm"
              >
                <div className="min-w-0 flex-1 space-y-0.5">
                  <div className="flex items-center gap-2">
                    <span className="font-medium text-text truncate">
                      {item.trigger}
                    </span>
                    <ArrowRight
                      className="w-3.5 h-3.5 text-ink-3 shrink-0"
                      strokeWidth={1.5}
                      aria-hidden="true"
                    />
                  </div>
                  <p className="text-xs text-ink-2 whitespace-pre-wrap break-words">
                    {item.text}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => handleRemove(item.id)}
                  disabled={busy}
                  aria-label={t("settings.postProcessing.snippets.remove", {
                    trigger: item.trigger,
                  })}
                  className="p-1 rounded text-ink-3 hover:text-text hover:bg-wash transition-colors cursor-pointer shrink-0"
                >
                  <X className="w-3.5 h-3.5" strokeWidth={1.75} />
                </button>
              </div>
            ))}
          </div>
        ) : (
          <p className="text-xs text-ink-3">
            {t("settings.postProcessing.snippets.empty")}
          </p>
        )}
      </div>
    </SettingContainer>
  );
});

VoiceSnippets.displayName = "VoiceSnippets";
