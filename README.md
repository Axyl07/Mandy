<div align="center">
  <img src="src-tauri/icons/icon.png" alt="Mandy Logo" width="96" height="96" />
  <h1>Mandy</h1>
  <p><strong>Private, context-aware voice dictation and smart editing for desktop — powered by local ASR and local LLMs on your own hardware, with optional cloud switching.</strong></p>
</div>

**Mandy** is a privacy-first, two-stage speech-to-text and AI writing assistant built on top of [Handy](https://github.com/cjpais/Handy). Press your hotkey, speak naturally (or highlight existing text and speak an edit command), and Mandy transcribes, cleans up, formats, and pastes ready-to-send text anywhere on your desktop.

Everything runs **on your own computer by default** — you decide whether your transcripts never leave your GPU/CPU or selectively route to a cloud provider when you want maximum model intelligence.

---

## Why Mandy?

- **Complete Privacy & Transcript Control**: Speech recognition (Stage 1) and LLM cleanup (Stage 2) both run locally on your machine by default. No audio, screen context, or transcripts are sent to third-party servers unless you explicitly choose an online provider.
- **Local AI Post-Processing (No API Bill Required)**: Built-in managed `llama-server` sidecar with one-click runtime installation (**CUDA 12.4**, **Vulkan**, or **CPU**) and curated GGUF models tuned for 8 GB VRAM GPUs like the **RTX 3070**, or bring your own external `llama-server`, Ollama, or LM Studio endpoint.
- **Switch to Online Models Anytime**: Need a frontier model for heavy rewriting or want to free up local VRAM? Switch Stage 2 in Settings to **OpenAI**, **Anthropic**, **OpenRouter**, **Groq**, **Cerebras**, **Z.AI**, **AWS Bedrock (Mantle)**, or any OpenAI-compatible **Custom** endpoint — with automatic **Cloud ↔ Local failover** if a provider goes offline.
- **Context-Aware Spelling & Tone**: Understands which app you are typing in, reads optional on-screen context hints safely (strictly excluding passwords, private windows, and terminals), applies per-app tone profiles, and enforces your Personal Dictionary.
- **Selected-Text Command / Edit Mode**: Highlight text in any app, press your dictation hotkey, and speak an instruction (_"make this shorter"_, _"fix grammar"_, _"rewrite as bullet points"_) to transform the selection in-place.

---

## What Mandy Adds (Stage-2 & Context Intelligence)

Mandy separates speech capture from language intelligence into an **ASR-agnostic two-stage pipeline**:

```
  Microphone ──▶ Stage 1: Local ASR ──▶ Stage 2: Cleanup & Edit LLM ──▶ Paste / Clipboard
                 (Qwen3-ASR,             (Local llama-server or         (Active app +
                  Parakeet, Whisper…)     Cloud Provider + Context)      optional Ctrl+V)
```

### 1. Managed Local LLM Sidecar (`llama-server`)

Configure everything inside **Settings → Post Process**:

- **One-Click Runtime & GGUF Downloader**: Auto-installs `llama-server` (**CUDA 12.4** on Windows x64, **Vulkan** on Linux x64, or **CPU**) and curated quantized models stored under your Mandy data directory (`llm_models/` and `llama_runtime/`):
  - **Qwen3 4B (`Q4_K_M`)** — ~2.9 GB VRAM (balanced cleanup accuracy & self-correction resolution)
  - **Gemma 3 4B Instruct (`Q4_K_M`)** — ~2.9 GB VRAM (strong English prose & on-screen proper-noun spelling)
  - **Qwen2.5 3B Instruct (`Q4_K_M`)** — ~2.4 GB VRAM (fast non-thinking instruction following)
  - **Qwen3 1.7B (`Q4_K_M`)** — ~1.5 GB VRAM (ultra-lightweight for gaming or heavy GPU workloads)
  - Or point to any **Custom `.gguf` file**, or switch to **External Server** mode (`Ollama`, `LM Studio`, or your own `llama-server`).
- **Built for Low Latency & 8 GB GPUs**:
  - **Keypress Warm-Up**: Starts loading/waking `llama-server` the instant you press your hotkey, so it warms up in parallel while you speak.
  - **KV-Cache Prefix Reuse**: Places static instructions and your Personal Dictionary in the `system` prompt and wraps changing text (`<context>`, `<selected_text>`, `<transcript>`) in the `user` message (`cache_prompt: true`, thinking disabled, dynamic `max_tokens` budget).
  - **Low-VRAM KV Cache**: Enables Flash Attention + `Q8_0` KV-cache quantization (`-fa on -ctk q8_0 -ctv q8_0`) by default with configurable context size and GPU layers.
  - **Idle Auto-Unload & Zero VRAM Leaks**: Automatically unloads `llama-server` after your chosen idle timeout (default **5 minutes**) and attaches it to a Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) so GPU memory is always freed on exit or crash.
- **Primary Hotkey Integration**: Post-processing runs automatically on your primary dictation shortcut (toggleable via **Post-Process Primary Hotkey**), with **Smart Dictation Cleanup** enabled out of the box to strip filler words (_um, uh, like_), resolve self-corrections (_"actually"_, _"scratch that"_), format spoken lists/paragraphs, and trim trailing line whitespace.

### 2. Cloud Providers & Bi-Directional Offline Failover

Use local AI for daily privacy, or switch to a cloud provider per workflow:

- **Supported Providers**: Local LLM (`llama-server`), OpenAI, Anthropic, OpenRouter, Groq, Cerebras, Z.AI, AWS Bedrock (Mantle), Apple Intelligence (Apple Silicon macOS), and Custom OpenAI-compatible endpoints.
- **Cloud → Local Offline Failover**: When a cloud provider is active and your network or API fails, Mandy automatically falls back to your local `llama-server` so dictation keeps working offline.
- **Local → Cloud Fallback**: Optionally configure a fallback cloud provider if local inference is stopped or times out.

### 3. Desktop Context, Privacy Guardrails & Per-App Styles

Configure under **Settings → Post Process → Context & Smart Editing**:

- **Active Window & On-Screen Context Hints**: Snapshots the active window synchronously at keypress (`<0.2 ms`) and runs bounded off-thread UI Automation extraction (`<= 120 ms`, capped at `600` characters) to pick up exact spellings of names, filenames, and technical terms visible on screen without delaying mic capture.
- **Selected-Text Command / Edit Mode**: Reads highlighted text via UI Automation (`TextPattern::GetSelection`) when present and turns your spoken prompt into an in-place rewrite. Optional legacy clipboard fallback (`Ctrl+C`) is off by default and strictly blocked inside terminal emulators to prevent accidental `SIGINT`.
- **Automatic & Custom Per-App Tone Profiles**: Built-in category rules (**Chat → Casual**, **Email / Docs → Formal**, **Code → Technical**) plus custom per-app rules matched by executable name or window title with optional extra instructions.
- **Strict Privacy Denylist & Password Guard**: Never reads screen context or selections from password fields (`IsPassword`) or denylisted apps/titles (comes pre-populated with `1password`, `bitwarden`, `keepass`, `lastpass`, `dashlane`, `enpass`, `protonpass`, `incognito`, `inprivate`, `private browsing`, `credential`, `consent.exe`, and is customizable in Settings).

### 4. Personal Dictionary (Prompt + Deterministic Safety Net)

- Add **Preferred Terms** (exact spelling/capitalization) and **Spoken → Written** replacements (e.g., `"cube ctl" → "kubectl"`).
- Entries are injected into the Stage-2 prompt **and** enforced deterministically after LLM output (longest match first), guaranteeing exact spellings even when using compact 1.7B–4B local models or when LLM post-processing is off/unavailable.

### 5. Keep Dictations on Your Clipboard (`Ctrl+V`)

By default, Mandy restores your previous clipboard after pasting into a focused textbox. If you also want your final cleaned transcription left on your clipboard for manual `Ctrl+V` pasting (helpful when dictating without a textbox selected):

1. Open **Settings → Advanced**.
2. Set **Clipboard Handling** to **Copy to Clipboard**.

---

## Quick Start (Mandy)

1. **Install Mandy** using the Windows setup installer (`Mandy_<version>_x64-setup.exe`) or build from source via [BUILD.md](BUILD.md).
2. **Choose a Speech Model (Settings → Models)**: Pick a fast local ASR model such as **Parakeet Unified English 0.6B**, **Qwen3-ASR 0.6B / 1.7B**, **Cohere Transcribe 2**, or **Whisper**.
3. **Set Up Local AI Cleanup (Settings → Post Process)**:
   - Under **Local LLM**, click **Install Runtime** (downloads `llama-server` for CUDA 12.4 / Vulkan / CPU), download a GGUF model (e.g. `Qwen3 4B` or `Gemma 3 4B Instruct`), and click **Start**.
   - _(Optional)_ Or select an online provider (**OpenAI**, **Anthropic**, **Groq**, **Cerebras**, **OpenRouter**, etc.) and paste your API key.
4. **Press Your Shortcut & Speak**: Dictate naturally into any app, or highlight text and speak an edit command.

### Migrating from Upstream Handy (`com.pais.handy` → `com.axyl.mandy`)

Mandy uses its own app identifier (`com.axyl.mandy`) and install directory so it stays cleanly separated from upstream Handy:

- **Windows Data Directory**: `%APPDATA%\com.axyl.mandy\`
- **Windows Logs Directory**: `%LOCALAPPDATA%\com.axyl.mandy\logs\`
- **macOS Data Directory**: `~/Library/Application Support/com.axyl.mandy/`
- **Linux Data Directory**: `~/.config/com.axyl.mandy/` (or `~/.local/share/com.axyl.mandy/`)

If you previously ran upstream Handy, ASR models cached in `~/.cache/huggingface/hub/` are detected automatically without redownloading; you can also copy/move `settings_store.json`, `history.db`, and `models/` from `com.pais.handy` into `com.axyl.mandy`.

### Development Setup

For prerequisites and platform-specific build instructions, see [BUILD.md](BUILD.md).

```bash
# Install frontend dependencies and start Tauri dev mode
bun install
bun run tauri dev
```

---

## Upstream Handy Foundation

Mandy inherits all core speech capture, cross-platform input injection, and desktop utility features from [Handy](https://github.com/cjpais/Handy):

### Core Speech-to-Text Engine

- **Push-to-Talk, Toggle, or Hybrid Shortcuts**: Hold to record and release to transcribe, tap to toggle on/off, or configure separate shortcuts.
- **Voice Activity Detection (VAD)**: Silero VAD filters silence before transcription.
- **Wide ASR Catalog**: Supports **Whisper** (`Tiny`/`Small`/`Medium`/`Large v3 Turbo`), **Parakeet** (`Unified EN 0.6B`, `TDT 0.6B v3`, `Nemotron Streaming`), **Qwen3-ASR** (`0.6B`, `1.7B`), **Cohere Transcribe 2**, **Canary**, **Moonshine**, **SenseVoice**, **Granite Speech**, **Voxtral**, and custom GGML `.bin` Whisper models dropped in `{app_data_dir}/models/`.
- **Transcription History & Audio Playback**: Browse past transcriptions and saved recordings locally, or export/copy results anytime.
- **Cross-Platform Pasting**: Supports **Clipboard** (`Ctrl+V` / `Ctrl+Shift+V` / `Shift+Insert`), **Direct Typing**, **Auto-Submit**, optional **Reliable Paste (Beta)** (`Debug` mode via `Ctrl+Shift+D` / `Cmd+Shift+D`), and custom **External Script** pasting.
- **Recording Overlay & Audio Feedback**: Compact pill/waveform overlay during listening & thinking, plus subtle start/stop audio cues.

### CLI Flags & Scripting

Both remote-control flags (sent to an already-running instance) and startup flags work across Windows, macOS, and Linux (Note: the binary executable name remains `handy` / `handy.exe`):

```bash
handy --toggle-transcription    # Toggle recording on/off
handy --toggle-post-process     # Toggle recording with post-processing on/off
handy --cancel                  # Cancel the current operation
handy --start-hidden            # Start without showing the main window
handy --no-tray                 # Start without the system tray icon
handy --debug                   # Enable debug mode with verbose logging
handy --list-models             # List available ASR model IDs (--json supported)
handy --list-devices            # List compute devices (--device-index N)
handy --transcribe-file out.wav # Headlessly transcribe a 16 kHz mono WAV and exit
handy --help                    # Show all available flags
```

### Transcription Hook (macOS & Linux)

Place an executable script at `hooks/transcription` inside Mandy's app data folder to transform text on `stdin` and output the final text on `stdout` before pasting (30-second timeout; empty output cancels paste).

### Platform & Troubleshooting Notes

- **Administrator Apps (Windows)**: Windows UIPI blocks synthetic paste keystrokes into elevated (Admin) windows; run Mandy as Administrator if you need to dictate into elevated terminals/apps.
- **Previous Clipboard Content Pasted Instead of Transcription**: Enable **Reliable Paste (Beta)** or increase **Paste Delay (After)** in Debug mode (`Ctrl+Shift+D` / `Cmd+Shift+D`).
- **Vulkan Implicit Layers on Windows**: Mandy disables implicit Vulkan layers by default to avoid crashes from third-party game overlays; launch with `HANDY_KEEP_VULKAN_IMPLICIT_LAYERS=1` in PowerShell to opt out for debugging.
- **Linux Display Servers & Wayland**: Install `wtype` or `dotool` (Wayland) / `xdotool` (X11) for paste injection, ensure `gtk-layer-shell` is installed, and configure global shortcuts via `--toggle-transcription` or `pkill -USR2 -n handy`. See `WEBKIT_DMABUF_RENDERER_FORCE_SHM=1` / `HANDY_NO_GTK_LAYER_SHELL=1` if you encounter WebKitGTK or compositor issues.

---

## License & Acknowledgments

MIT License — see [LICENSE](LICENSE).

- **Upstream Foundation**: Built on [Handy](https://github.com/cjpais/Handy) by [cjpais](https://github.com/cjpais) and contributors. Mandy uses its own name, muted ocean-teal theme, wave mark, icons, and bundle identifier (`com.axyl.mandy`) in accordance with upstream's branding notice.
- **Powered By**: `llama.cpp` (`llama-server`), `transcribe-rs` / `transcribe-cpp` / `ggml`, Silero VAD, Qwen / Gemma / Parakeet / Whisper open-weights models, and Tauri v2.
