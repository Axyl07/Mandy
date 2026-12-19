import React, { useCallback, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Plus, X } from "lucide-react";
import {
  type AppStyleProfile,
  type ContextConfig,
  type ToneStyle,
} from "@/bindings";
import { useSettings } from "@/hooks/useSettings";
import { Dropdown, SettingContainer, ToggleSwitch } from "@/components/ui";
import { Button } from "../../ui/Button";
import { Input } from "../../ui/Input";

const DEFAULT_PRIVACY_DENYLIST = [
  "1password",
  "bitwarden",
  "keepass",
  "lastpass",
  "dashlane",
  "enpass",
  "protonpass",
  "incognito",
  "inprivate",
  "private browsing",
  "credential",
  "consent.exe",
];

const DEFAULT_CONTEXT_CONFIG: Required<ContextConfig> = {
  active_window_enabled: true,
  screen_context_enabled: true,
  command_mode_enabled: true,
  clipboard_selection_fallback: false,
  app_profiles_enabled: true,
  custom_profiles: [],
  privacy_denylist: DEFAULT_PRIVACY_DENYLIST,
  cloud_to_local_fallback: true,
  voice_commands_enabled: true,
  wake_command_enabled: true,
  command_wake_word: "Mandy",
  short_utterance_fast_path: true,
};

export const ContextSettingsPanel: React.FC = React.memo(() => {
  const { t } = useTranslation();
  const { settings, updateSetting, isUpdating } = useSettings();

  const config: Required<ContextConfig> = useMemo(
    () => ({
      ...DEFAULT_CONTEXT_CONFIG,
      ...(settings?.context ?? {}),
      custom_profiles: settings?.context?.custom_profiles ?? [],
      privacy_denylist:
        settings?.context?.privacy_denylist ?? DEFAULT_PRIVACY_DENYLIST,
    }),
    [settings?.context],
  );

  const isCloudPrimary =
    (settings?.post_process_provider_id ?? "local_llm") !== "local_llm";

  const [profileMatchDraft, setProfileMatchDraft] = useState("");
  const [profileToneDraft, setProfileToneDraft] = useState<ToneStyle>("casual");
  const [profileNoteDraft, setProfileNoteDraft] = useState("");
  const [denylistDraft, setDenylistDraft] = useState("");
  const [wakeWordDraft, setWakeWordDraft] = useState<string | null>(null);

  const patchConfig = useCallback(
    async (patch: Partial<ContextConfig>) => {
      const next: ContextConfig = {
        ...config,
        ...patch,
      };
      await updateSetting("context", next);
    },
    [config, updateSetting],
  );

  const toneOptions = useMemo(
    () => [
      {
        value: "balanced",
        label: t("settings.postProcessing.context.tones.balanced"),
      },
      {
        value: "casual",
        label: t("settings.postProcessing.context.tones.casual"),
      },
      {
        value: "formal",
        label: t("settings.postProcessing.context.tones.formal"),
      },
      {
        value: "technical",
        label: t("settings.postProcessing.context.tones.technical"),
      },
    ],
    [t],
  );

  const handleAddProfile = useCallback(() => {
    const appMatch = profileMatchDraft.trim();
    if (!appMatch) return;

    const nextProfile: AppStyleProfile = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      name: appMatch,
      app_match: appMatch,
      tone: profileToneDraft,
      custom_instructions: profileNoteDraft.trim(),
      enabled: true,
    };

    void patchConfig({
      custom_profiles: [...config.custom_profiles, nextProfile],
    });
    setProfileMatchDraft("");
    setProfileNoteDraft("");
  }, [
    config.custom_profiles,
    patchConfig,
    profileMatchDraft,
    profileNoteDraft,
    profileToneDraft,
  ]);

  const handleRemoveProfile = useCallback(
    (id: string) => {
      void patchConfig({
        custom_profiles: config.custom_profiles.filter((p) => p.id !== id),
      });
    },
    [config.custom_profiles, patchConfig],
  );

  const handleAddDenylistEntry = useCallback(() => {
    const entry = denylistDraft.trim().toLowerCase();
    if (!entry) return;
    if (config.privacy_denylist.some((d) => d.toLowerCase() === entry)) {
      setDenylistDraft("");
      return;
    }
    void patchConfig({
      privacy_denylist: [...config.privacy_denylist, entry],
    });
    setDenylistDraft("");
  }, [config.privacy_denylist, denylistDraft, patchConfig]);

  const handleRemoveDenylistEntry = useCallback(
    (entry: string) => {
      void patchConfig({
        privacy_denylist: config.privacy_denylist.filter((d) => d !== entry),
      });
    },
    [config.privacy_denylist, patchConfig],
  );

  const busy = isUpdating("context");

  return (
    <>
      <ToggleSwitch
        checked={config.active_window_enabled}
        onChange={(checked) =>
          void patchConfig({ active_window_enabled: checked })
        }
        isUpdating={busy}
        label={t("settings.postProcessing.context.activeWindow.title")}
        description={t(
          "settings.postProcessing.context.activeWindow.description",
        )}
        descriptionMode="tooltip"
        grouped={true}
      />

      <ToggleSwitch
        checked={config.screen_context_enabled}
        onChange={(checked) =>
          void patchConfig({ screen_context_enabled: checked })
        }
        isUpdating={busy}
        label={t("settings.postProcessing.context.screenContext.title")}
        description={t(
          "settings.postProcessing.context.screenContext.description",
        )}
        descriptionMode="tooltip"
        grouped={true}
      />

      <ToggleSwitch
        checked={config.command_mode_enabled}
        onChange={(checked) =>
          void patchConfig({ command_mode_enabled: checked })
        }
        isUpdating={busy}
        label={t("settings.postProcessing.context.commandMode.title")}
        description={t(
          "settings.postProcessing.context.commandMode.description",
        )}
        descriptionMode="tooltip"
        grouped={true}
      />

      {config.command_mode_enabled && (
        <ToggleSwitch
          checked={config.clipboard_selection_fallback}
          onChange={(checked) =>
            void patchConfig({ clipboard_selection_fallback: checked })
          }
          isUpdating={busy}
          label={t("settings.postProcessing.context.clipboardFallback.title")}
          description={t(
            "settings.postProcessing.context.clipboardFallback.description",
          )}
          descriptionMode="tooltip"
          grouped={true}
        />
      )}

      <ToggleSwitch
        checked={config.voice_commands_enabled}
        onChange={(checked) =>
          void patchConfig({ voice_commands_enabled: checked })
        }
        isUpdating={busy}
        label={t("settings.postProcessing.context.voiceCommands.title")}
        description={t(
          "settings.postProcessing.context.voiceCommands.description",
        )}
        descriptionMode="tooltip"
        grouped={true}
      />

      <ToggleSwitch
        checked={config.wake_command_enabled}
        onChange={(checked) =>
          void patchConfig({ wake_command_enabled: checked })
        }
        isUpdating={busy}
        label={t("settings.postProcessing.context.wakeCommand.title")}
        description={t(
          "settings.postProcessing.context.wakeCommand.description",
        )}
        descriptionMode="tooltip"
        grouped={true}
      />

      {config.wake_command_enabled && (
        <SettingContainer
          title={t("settings.postProcessing.context.wakeWord.title")}
          description={t(
            "settings.postProcessing.context.wakeWord.description",
          )}
          descriptionMode="tooltip"
          layout="horizontal"
          grouped={true}
        >
          <Input
            type="text"
            variant="compact"
            className="w-40"
            value={wakeWordDraft ?? config.command_wake_word}
            onChange={(e) => setWakeWordDraft(e.target.value)}
            onBlur={() => {
              if (wakeWordDraft !== null) {
                const next = wakeWordDraft.trim() || "Mandy";
                setWakeWordDraft(null);
                if (next !== config.command_wake_word) {
                  void patchConfig({ command_wake_word: next });
                }
              }
            }}
            placeholder={t(
              "settings.postProcessing.context.wakeWord.placeholder",
            )}
            disabled={busy}
          />
        </SettingContainer>
      )}

      <ToggleSwitch
        checked={config.short_utterance_fast_path}
        onChange={(checked) =>
          void patchConfig({ short_utterance_fast_path: checked })
        }
        isUpdating={busy}
        label={t("settings.postProcessing.context.fastPath.title")}
        description={t("settings.postProcessing.context.fastPath.description")}
        descriptionMode="tooltip"
        grouped={true}
      />

      {isCloudPrimary && (
        <ToggleSwitch
          checked={config.cloud_to_local_fallback}
          onChange={(checked) =>
            void patchConfig({ cloud_to_local_fallback: checked })
          }
          isUpdating={busy}
          label={t("settings.postProcessing.context.cloudToLocal.title")}
          description={t(
            "settings.postProcessing.context.cloudToLocal.description",
          )}
          descriptionMode="tooltip"
          grouped={true}
        />
      )}

      <ToggleSwitch
        checked={config.app_profiles_enabled}
        onChange={(checked) =>
          void patchConfig({ app_profiles_enabled: checked })
        }
        isUpdating={busy}
        label={t("settings.postProcessing.context.appProfiles.title")}
        description={t(
          "settings.postProcessing.context.appProfiles.description",
        )}
        descriptionMode="tooltip"
        grouped={true}
      />

      {/* Custom per-app tone overrides */}
      <SettingContainer
        title={t("settings.postProcessing.context.customProfiles.title")}
        description={t(
          "settings.postProcessing.context.customProfiles.description",
        )}
        descriptionMode="tooltip"
        layout="stacked"
        grouped={true}
      >
        <div className="space-y-2.5">
          <div className="grid grid-cols-1 sm:grid-cols-[1fr_auto] gap-2">
            <Input
              type="text"
              value={profileMatchDraft}
              onChange={(e) => setProfileMatchDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  handleAddProfile();
                }
              }}
              placeholder={t(
                "settings.postProcessing.context.customProfiles.matchPlaceholder",
              )}
              variant="compact"
            />
            <Dropdown
              options={toneOptions}
              selectedValue={profileToneDraft}
              onSelect={(v) => setProfileToneDraft(v as ToneStyle)}
            />
          </div>

          <div className="flex gap-2">
            <Input
              type="text"
              value={profileNoteDraft}
              onChange={(e) => setProfileNoteDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  handleAddProfile();
                }
              }}
              placeholder={t(
                "settings.postProcessing.context.customProfiles.notePlaceholder",
              )}
              variant="compact"
              className="flex-1"
            />
            <Button
              onClick={handleAddProfile}
              variant="secondary"
              size="sm"
              disabled={!profileMatchDraft.trim() || busy}
              className="inline-flex items-center gap-1 shrink-0"
            >
              <Plus className="w-3.5 h-3.5" />
              {t("settings.postProcessing.context.customProfiles.add")}
            </Button>
          </div>

          {config.custom_profiles.length > 0 && (
            <div className="space-y-1.5 pt-1">
              {config.custom_profiles.map((profile) => (
                <div
                  key={profile.id}
                  className="flex items-center justify-between gap-2 px-3 py-2 rounded-md border border-line bg-wash/60 text-sm"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="font-medium truncate">
                        {profile.app_match}
                      </span>
                      <span className="text-xs px-1.5 py-0.5 rounded bg-surface border border-line text-ink-2 shrink-0">
                        {t(
                          `settings.postProcessing.context.tones.${profile.tone}`,
                        )}
                      </span>
                    </div>
                    {profile.custom_instructions && (
                      <p className="text-xs text-ink-3 truncate mt-0.5">
                        {profile.custom_instructions}
                      </p>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => handleRemoveProfile(profile.id)}
                    aria-label={t(
                      "settings.postProcessing.context.customProfiles.removeAria",
                      { name: profile.app_match },
                    )}
                    className="p-1 rounded text-ink-3 hover:text-text hover:bg-surface transition-colors"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      </SettingContainer>

      {/* Privacy denylist */}
      <SettingContainer
        title={t("settings.postProcessing.context.privacyDenylist.title")}
        description={t(
          "settings.postProcessing.context.privacyDenylist.description",
        )}
        descriptionMode="tooltip"
        layout="stacked"
        grouped={true}
      >
        <div className="space-y-2.5">
          <div className="flex gap-2">
            <Input
              type="text"
              value={denylistDraft}
              onChange={(e) => setDenylistDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  handleAddDenylistEntry();
                }
              }}
              placeholder={t(
                "settings.postProcessing.context.privacyDenylist.placeholder",
              )}
              variant="compact"
              className="flex-1"
            />
            <Button
              onClick={handleAddDenylistEntry}
              variant="secondary"
              size="sm"
              disabled={!denylistDraft.trim() || busy}
              className="inline-flex items-center gap-1 shrink-0"
            >
              <Plus className="w-3.5 h-3.5" />
              {t("settings.postProcessing.context.privacyDenylist.add")}
            </Button>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {config.privacy_denylist.map((entry) => (
              <span
                key={entry}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md border border-line bg-wash/70 text-xs text-ink-2"
              >
                <span>{entry}</span>
                <button
                  type="button"
                  onClick={() => handleRemoveDenylistEntry(entry)}
                  aria-label={t(
                    "settings.postProcessing.context.privacyDenylist.removeAria",
                    { entry },
                  )}
                  className="text-ink-3 hover:text-text transition-colors"
                >
                  <X className="w-3 h-3" />
                </button>
              </span>
            ))}
          </div>
        </div>
      </SettingContainer>
    </>
  );
});

ContextSettingsPanel.displayName = "ContextSettingsPanel";
