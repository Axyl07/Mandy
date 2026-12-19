use crate::context::{inspect_current_context, ContextCapture};
use crate::managers::local_llm::{LocalLlmManager, LocalLlmModelInfo, LocalLlmStatus};
use crate::settings::{
    get_settings, write_settings, ContextConfig, DictionaryMapping, LocalLlmConfig,
    LocalLlmRuntimeBackend, StyleMode, VoiceSnippet, LOCAL_LLM_PROVIDER_ID,
};
use std::sync::Arc;
use tauri::{AppHandle, State};

#[tauri::command]
#[specta::specta]
pub fn get_local_llm_models(
    manager: State<'_, Arc<LocalLlmManager>>,
) -> Result<Vec<LocalLlmModelInfo>, String> {
    Ok(manager.list_models())
}

#[tauri::command]
#[specta::specta]
pub fn get_local_llm_status(
    manager: State<'_, Arc<LocalLlmManager>>,
) -> Result<LocalLlmStatus, String> {
    Ok(manager.status())
}

#[tauri::command]
#[specta::specta]
pub async fn download_local_llm_model(
    manager: State<'_, Arc<LocalLlmManager>>,
    model_id: String,
) -> Result<String, String> {
    manager
        .download_model(&model_id)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
#[specta::specta]
pub fn cancel_local_llm_download(
    manager: State<'_, Arc<LocalLlmManager>>,
    id: String,
) -> Result<(), String> {
    manager.cancel_download(&id);
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn delete_local_llm_model(
    manager: State<'_, Arc<LocalLlmManager>>,
    model_id: String,
) -> Result<(), String> {
    manager.delete_model(&model_id).map_err(|e| e.to_string())
}

#[tauri::command]
#[specta::specta]
pub async fn install_local_llm_runtime(
    app: AppHandle,
    manager: State<'_, Arc<LocalLlmManager>>,
    backend: Option<LocalLlmRuntimeBackend>,
) -> Result<String, String> {
    let selected = backend.unwrap_or_else(|| get_settings(&app).local_llm.runtime_backend);
    manager
        .install_runtime(selected)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
#[specta::specta]
pub async fn start_local_llm_server(
    manager: State<'_, Arc<LocalLlmManager>>,
) -> Result<LocalLlmStatus, String> {
    manager.ensure_ready().await.map_err(|e| e.to_string())?;
    Ok(manager.status())
}

#[tauri::command]
#[specta::specta]
pub fn stop_local_llm_server(
    manager: State<'_, Arc<LocalLlmManager>>,
) -> Result<LocalLlmStatus, String> {
    manager.stop_server();
    Ok(manager.status())
}

#[tauri::command]
#[specta::specta]
pub async fn test_local_llm_connection(
    manager: State<'_, Arc<LocalLlmManager>>,
) -> Result<String, String> {
    manager.test_connection().await.map_err(|e| e.to_string())
}

#[tauri::command]
#[specta::specta]
pub fn update_local_llm_config(
    app: AppHandle,
    manager: State<'_, Arc<LocalLlmManager>>,
    config: LocalLlmConfig,
) -> Result<(), String> {
    let mut settings = get_settings(&app);
    let restart_needed = settings.local_llm.mode != config.mode
        || settings.local_llm.selected_model_id != config.selected_model_id
        || settings.local_llm.custom_model_path != config.custom_model_path
        || settings.local_llm.server_binary_path != config.server_binary_path
        || settings.local_llm.port != config.port
        || settings.local_llm.ctx_size != config.ctx_size
        || settings.local_llm.gpu_layers != config.gpu_layers
        || settings.local_llm.low_vram_kv_cache != config.low_vram_kv_cache;

    // Keep the built-in local_llm provider's base_url and model in sync.
    let effective_url = LocalLlmManager::effective_base_url(&config);
    let effective_model = LocalLlmManager::effective_model_name(&config);
    if let Some(provider) = settings.post_process_provider_mut(LOCAL_LLM_PROVIDER_ID) {
        provider.base_url = effective_url;
    }
    settings
        .post_process_models
        .insert(LOCAL_LLM_PROVIDER_ID.to_string(), effective_model);
    settings.local_llm = config;
    write_settings(&app, settings);

    if restart_needed && manager.is_running() {
        manager.stop_server();
    }
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn change_post_process_primary_hotkey_setting(
    app: AppHandle,
    enabled: bool,
) -> Result<(), String> {
    let mut settings = get_settings(&app);
    settings.post_process_primary_hotkey = enabled;
    write_settings(&app, settings);
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn update_dictionary_mappings(
    app: AppHandle,
    mappings: Vec<DictionaryMapping>,
) -> Result<(), String> {
    let mut settings = get_settings(&app);
    settings.dictionary_mappings = mappings
        .into_iter()
        .filter_map(|mut m| {
            m.spoken = m.spoken.trim().to_string();
            m.written = m.written.trim().to_string();
            if m.written.is_empty() {
                None
            } else {
                Some(m)
            }
        })
        .collect();
    write_settings(&app, settings);
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn update_context_config(app: AppHandle, config: ContextConfig) -> Result<(), String> {
    let mut settings = get_settings(&app);
    let mut cleaned = config;
    cleaned.custom_profiles = cleaned
        .custom_profiles
        .into_iter()
        .filter_map(|mut p| {
            p.name = p.name.trim().to_string();
            p.app_match = p.app_match.trim().to_string();
            p.custom_instructions = p.custom_instructions.trim().to_string();
            if p.app_match.is_empty() {
                None
            } else {
                if p.name.is_empty() {
                    p.name = p.app_match.clone();
                }
                Some(p)
            }
        })
        .collect();
    cleaned.privacy_denylist = cleaned
        .privacy_denylist
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    cleaned.command_wake_word = cleaned.command_wake_word.trim().to_string();
    if cleaned.command_wake_word.is_empty() {
        cleaned.command_wake_word = "Mandy".to_string();
    }
    settings.context = cleaned;
    write_settings(&app, settings);
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn update_voice_snippets(app: AppHandle, snippets: Vec<VoiceSnippet>) -> Result<(), String> {
    let mut settings = get_settings(&app);
    settings.voice_snippets = snippets
        .into_iter()
        .filter_map(|mut s| {
            s.trigger = s.trigger.trim().to_string();
            s.text = s.text.trim_end().to_string();
            if s.trigger.is_empty() || s.text.trim().is_empty() {
                None
            } else {
                Some(s)
            }
        })
        .collect();
    write_settings(&app, settings);
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn change_style_mode_setting(app: AppHandle, mode: StyleMode) -> Result<(), String> {
    let mut settings = get_settings(&app);
    settings.style_mode = mode;
    write_settings(&app, settings);
    crate::tray::update_tray_menu(&app);
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub async fn test_paste_delayed(app: AppHandle, delay_secs: Option<u32>) -> Result<String, String> {
    let secs = delay_secs.unwrap_or(3).clamp(1, 5);
    tokio::time::sleep(std::time::Duration::from_secs(u64::from(secs))).await;
    let app_clone = app.clone();
    let outcome = tauri::async_runtime::spawn_blocking(move || {
        crate::utils::paste("Hello from Mandy".to_string(), app_clone)
    })
    .await
    .map_err(|e| e.to_string())??;
    Ok(match outcome {
        crate::utils::PasteOutcome::Pasted => "pasted".to_string(),
        crate::utils::PasteOutcome::Blocked => "blocked".to_string(),
    })
}

#[tauri::command]
#[specta::specta]
pub fn inspect_active_context(app: AppHandle) -> Result<ContextCapture, String> {
    let settings = get_settings(&app);
    Ok(inspect_current_context(&settings.context, Some(&app)))
}
