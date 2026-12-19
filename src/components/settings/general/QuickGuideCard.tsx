import React, { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { ClipboardCheck } from "lucide-react";
import { commands } from "@/bindings";
import { SettingContainer, SettingsGroup } from "@/components/ui";
import { Button } from "@/components/ui/Button";
import { useSettings } from "@/hooks/useSettings";

export const QuickGuideCard: React.FC = React.memo(() => {
  const { t } = useTranslation();
  const { getSetting } = useSettings();
  const wakeWord = getSetting("context")?.command_wake_word || "Mandy";
  const [countdown, setCountdown] = useState<number | null>(null);
  const [pasteStatus, setPasteStatus] = useState<
    "idle" | "pasted" | "blocked" | "error"
  >("idle");
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, []);

  const handleTestPaste = async () => {
    if (countdown !== null) return;
    setPasteStatus("idle");
    setCountdown(3);
    timerRef.current = setInterval(() => {
      setCountdown((prev) => (prev !== null && prev > 1 ? prev - 1 : prev));
    }, 1000);

    try {
      const res = await commands.testPasteDelayed(3);
      if (res.status === "ok") {
        setPasteStatus(res.data === "blocked" ? "blocked" : "pasted");
      } else {
        setPasteStatus("error");
      }
    } catch {
      setPasteStatus("error");
    } finally {
      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
      setCountdown(null);
    }
  };

  const guideItems = [
    {
      title: t("settings.general.quickGuide.items.holdOrTap.title"),
      detail: t("settings.general.quickGuide.items.holdOrTap.detail"),
    },
    {
      title: t("settings.general.quickGuide.items.voiceCommands.title"),
      detail: t("settings.general.quickGuide.items.voiceCommands.detail"),
    },
    {
      title: t("settings.general.quickGuide.items.wakeCommand.title"),
      detail: t("settings.general.quickGuide.items.wakeCommand.detail", {
        wakeWord,
      }),
    },
    {
      title: t("settings.general.quickGuide.items.editSelection.title"),
      detail: t("settings.general.quickGuide.items.editSelection.detail"),
    },
    {
      title: t("settings.general.quickGuide.items.snippets.title"),
      detail: t("settings.general.quickGuide.items.snippets.detail"),
    },
    {
      title: t("settings.general.quickGuide.items.overlayFinish.title"),
      detail: t("settings.general.quickGuide.items.overlayFinish.detail"),
    },
  ];

  return (
    <SettingsGroup title={t("settings.general.quickGuide.title")}>
      <SettingContainer
        title={t("settings.general.quickGuide.cheatSheetTitle")}
        description={t("settings.general.quickGuide.cheatSheetDescription")}
        descriptionMode="tooltip"
        layout="stacked"
        grouped={true}
      >
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          {guideItems.map((item) => (
            <div
              key={item.title}
              className="rounded-lg border border-line bg-background px-3 py-2 space-y-0.5"
            >
              <p className="text-xs font-medium text-text">{item.title}</p>
              <p className="text-xs text-ink-3 leading-relaxed">
                {item.detail}
              </p>
            </div>
          ))}
        </div>
      </SettingContainer>

      <SettingContainer
        title={t("settings.general.quickGuide.testPaste.title")}
        description={t("settings.general.quickGuide.testPaste.description")}
        descriptionMode="tooltip"
        layout="horizontal"
        grouped={true}
      >
        <div className="flex items-center gap-3">
          {pasteStatus !== "idle" && (
            <span className="text-xs text-ink-2">
              {t(`settings.general.quickGuide.testPaste.status.${pasteStatus}`)}
            </span>
          )}
          <Button
            variant="secondary"
            size="sm"
            onClick={() => void handleTestPaste()}
            disabled={countdown !== null}
            className="inline-flex items-center gap-1.5"
          >
            <ClipboardCheck className="w-4 h-4" strokeWidth={1.5} />
            <span>
              {countdown !== null
                ? t("settings.general.quickGuide.testPaste.counting", {
                    seconds: countdown,
                  })
                : t("settings.general.quickGuide.testPaste.button")}
            </span>
          </Button>
        </div>
      </SettingContainer>
    </SettingsGroup>
  );
});

QuickGuideCard.displayName = "QuickGuideCard";
