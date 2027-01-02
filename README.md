<div align="center">

<img src="docs/media/banner.svg" alt="Mandy — local-first dictation with an AI cleanup stage" width="100%" />

[![Latest release](https://img.shields.io/badge/download-latest-267d7f?style=flat-square&labelColor=191f20&logo=github&logoColor=f4f8f8)](https://github.com/Axyl07/Mandy/releases)
[![Platforms](https://img.shields.io/badge/platforms-Windows%20%C2%B7%20macOS%20%C2%B7%20Linux-267d7f?style=flat-square&labelColor=191f20)](#quick-start)
[![Stack](https://img.shields.io/badge/stack-Tauri%202%20%C2%B7%20Rust%20%C2%B7%20React-267d7f?style=flat-square&labelColor=191f20)](#development-setup)
[![Local first](https://img.shields.io/badge/local--first-offline%20by%20default-267d7f?style=flat-square&labelColor=191f20)](#what-mandy-adds)
[![License](https://img.shields.io/badge/license-MIT-267d7f?style=flat-square&labelColor=191f20)](LICENSE)

**A private, offline-first speech-to-text and smart dictation application built on [Handy](https://github.com/cjpais/Handy) — adding real-time local AI cleanup, full-display screen recognition, selected-text editing, and smart formatting to bridge the last mile from raw transcripts to send-ready text.**

Press a shortcut, speak naturally, and get clean, context-aware text pasted straight into whatever app you are using. Both speech recognition and AI cleanup run locally on your machine by default, with full freedom to switch to a cloud provider or hybrid failover whenever you choose.

</div>

---

## Contents

- [Demo Videos](#demo-videos)
- [How Mandy Works](#how-mandy-works)
- [Closing the Last Mile Beyond Handy](#closing-the-last-mile-beyond-handy)
- [Screenshots](#screenshots)
- [What Mandy Adds](#what-mandy-adds)
  - [Ultra-Light Idle Architecture & Native Win32 Overlay](#ultra-light-idle-architecture--native-win32-overlay)
  - [Native Telegram TinyASR Support](#native-telegram-tinyasr-support)
  - [Real-Time Local LLM Post-Processing](#real-time-local-llm-post-processing)
  - [Full-Display Screen Recognition & Phonetic Term Rescue](#full-display-screen-recognition--phonetic-term-rescue)
  - [Smart Formatting, Digits & Multipliers, Personal Dictionary](#smart-formatting-digits--multipliers-personal-dictionary)
  - [Per-App Tone Profiles & Selected-Text Edit Mode](#per-app-tone-profiles--selected-text-edit-mode)
  - [Clickable Recording Overlay Controls](#clickable-recording-overlay-controls)
  - [Online Providers & Bi-Directional Failover](#online-providers--bi-directional-failover)
- [Quick Start](#quick-start)
- [Core Dictation Engine (from Handy)](#core-dictation-engine-from-handy)
- [Known Issues & Troubleshooting](#known-issues--troubleshooting)
- [Verify Release Signatures](#verify-release-signatures)
- [License](#license)
- [Acknowledgments](#acknowledgments)

---

## Demo Videos

Interactive walkthrough of Mandy's real UI — 1-click style modes, graded local speech models (`Parakeet`, `Qwen3-ASR`, `Whisper`), managed `llama-server` (`Gemma 3 4B`) + Screen Context controls, live Discord dictation with the floating `RecordingOverlay` and full-display OCR term rescue (`Cash OS` → `cachyos`, `omarki` → `omarchy`, `iperland` → `hyprland`, `one hundred times` → `100x`), and dictation history stats.

<table>
  <tr>
    <td width="75%" valign="middle" align="center">
      <a href="https://github.com/Axyl07/Mandy/releases/download/demo-media/mandy-demo-16x9.mp4">
        <img src="docs/media/demo-16x9.webp" alt="Mandy animated walkthrough demo in 16:9 widescreen (1920×1080)" width="100%" />
      </a>
    </td>
    <td width="25%" valign="middle" align="center">
      <a href="https://github.com/Axyl07/Mandy/releases/download/demo-media/mandy-demo-9x16.mp4">
        <img src="docs/media/demo-9x16.webp" alt="Mandy animated walkthrough demo in 9:16 vertical portrait (1080×1920)" width="100%" />
      </a>
    </td>
  </tr>
  <tr>
    <td align="center"><sub><strong>16:9 Widescreen</strong> (<code>1920×1080</code> · 30 fps) — <a href="https://github.com/Axyl07/Mandy/releases/download/demo-media/mandy-demo-16x9.mp4">Full 1080p MP4</a> · <a href="docs/media/demo-16x9.mp4">Repo copy</a></sub></td>
    <td align="center"><sub><strong>9:16 Vertical</strong> (<code>1080×1920</code> · 30 fps) — <a href="https://github.com/Axyl07/Mandy/releases/download/demo-media/mandy-demo-9x16.mp4">Full 1080p MP4</a> · <a href="docs/media/demo-9x16.mp4">Repo copy</a></sub></td>
  </tr>
</table>

---

## How Mandy Works

Mandy keeps a strict two-stage pipeline, and the second stage is deliberately **ASR-agnostic**. Whatever speech model you pick in Handy, its raw transcript flows through the same cleanup, context-awareness, personal dictionary, and Command Mode logic. ASR-specific extras — such as passing custom vocabulary into Whisper's `initial_prompt`, or using streaming when a backend supports it — are optional adapter capabilities, never hard dependencies, so you can swap speech models at any time without changing how cleanup behaves.

<img src="docs/media/pipeline.svg" alt="Pipeline diagram: any ASR model feeds one ASR-agnostic local LLM cleanup stage, which pastes into the active app" width="100%" />

---

## Closing the Last Mile Beyond Handy

[Handy](https://github.com/cjpais/Handy) already delivers fast, reliable offline speech recognition. **Mandy** builds directly on that foundation with the high-leverage AI and OS-context polish that eliminates manual cleanups afterward—turning raw speech output into send-ready writing across **Windows**, **macOS**, and **Linux**:

| Where Mandy Goes Further       | Upstream Handy                                                | Mandy                                                                                                                                    |
| :----------------------------- | :------------------------------------------------------------ | :--------------------------------------------------------------------------------------------------------------------------------------- |
| **Idle Footprint & Speed**     | Always-resident Settings + overlay WebViews (~124 MB RAM, ~34 MB VRAM) | **On-demand Settings WebView + pure-Rust Win32 layered overlay**: **1.17 MB** idle Private RAM (**105× less**), **0 MB** idle VRAM, **0** idle WebView2 processes, `0.16 ms` overlay reveal, in-memory settings cache, and off-critical-path history persistence |
| **Ultra-Light CPU ASR**        | Requires `transcribe-cpp` GGML/GGUF models                             | Built-in pure-Rust **Telegram TinyASR** engine (37 INT4 packs · `29–38 MB` each · 75 languages · `156 ms` cold load · `0 MB` VRAM · live streaming) |
| **Stage-2 AI Cleanup**         | Basic post-processing prompt or raw transcript                | Managed local `llama-server` sidecar (CUDA / Vulkan / Metal / CPU) + smart cleanup prompt with `4096`-token context & KV cache reuse     |
| **Long Dictation Latency**     | Runs post-processing only after recording stops               | **Real-time incremental cleanup** processes completed clauses while you speak so release only cleans the final tail                      |
| **Screen & Term Recognition**  | Relies solely on ASR audio guesses                            | **Full-display OCR (Windows) + visible window & accessibility context** with phonetic/fuzzy matching (`"tripod"` → `Tripo3D`)            |
| **Numbers & Multipliers**      | Keeps raw spoken words (`"one two three"`, `"hundred times"`) | Automatic numeral & multiplier formatting (`1, 2, 3`, `100x faster`, `5 minutes`) while preserving natural idioms (`"one of"`, `"once"`) |
| **Tone & Context Awareness**   | Identical style regardless of app                             | **Per-app tone profiles** (Casual in chat, Formal in email/docs, Technical in editors/terminals) + custom rules                          |
| **Selected-Text Edit Mode**    | Dictate & paste only                                          | Highlight text, hold shortcut, speak an instruction (_"make this shorter"_, _"turn into bullet points"_) to edit in place                |
| **Personal Dictionary**        | Custom word list on supported backends                        | Prompt-injected + **deterministic post-LLM spoken-to-written replacements** across every ASR model                                       |
| **Privacy Guardrails**         | Local audio processing                                        | Password-field blocks, terminal `Ctrl+C` guards, and **pre-OCR black-out masking** of denylisted/private windows                         |
| **Cloud Failover**             | Single configured endpoint                                    | **Bi-directional failover**: Cloud → Local `llama-server` offline fallback, and optional Local → Cloud fallback                          |
| **Recording Overlay Controls** | Cancel button only                                            | **Clickable Finish button** (left teal indicator morphs into a stop square on hover) + Cancel (`×`) with zero focus stealing             |
| **Visual Identity**            | Pink accent theme                                             | **Muted deep ocean-teal `oklch()` theme**, custom Mandy branding, and isolated `com.axyl.mandy` app data                                 |

---

## Screenshots

<table>
  <tr>
    <td width="50%"><img src="docs/media/screenshots/settings-post-process.png" alt="Mandy Settings — Post Process: managed llama-server, curated local cleanup models, idle auto-unload" /></td>
    <td width="50%"><img src="docs/media/screenshots/settings-context.png" alt="Mandy Settings — Context & Smart Editing: active window awareness, on-screen hints, selected-text edit mode, per-app tone profiles" /></td>
  </tr>
  <tr>
    <td align="center"><sub><strong>Settings → Post Process</strong> — managed <code>llama-server</code>, curated 8 GB GPU models, idle auto-unload.</sub></td>
    <td align="center"><sub><strong>Settings → Context &amp; Smart Editing</strong> — screen context, edit mode, tone profiles, privacy denylist.</sub></td>
  </tr>
</table>

<table>
  <tr>
    <td width="72%" valign="top"><img src="docs/media/screenshots/settings-models.png" alt="Mandy Settings — Models: local speech models and registry, including models discovered on this computer" /></td>
    <td width="28%" valign="middle" align="center"><img src="docs/media/screenshots/overlay-pill.png" alt="Mandy recording overlay pill with teal finish dot, live waveform, and cancel button" width="240" /><br /><sub><strong>Recording overlay pill</strong> — teal finish button, live waveform, cancel.</sub></td>
  </tr>
</table>

---

## What Mandy Adds

### Ultra-Light Idle Architecture & Native Win32 Overlay

Mandy is engineered to stay nearly invisible in the background while remaining **100% compatible with upstream [Handy](https://github.com/cjpais/Handy)** settings, `history.db`, models, and UI updates:

- **On-demand Settings WebView (Windows, macOS, Linux)**: Closing Settings tears down the browser renderer completely instead of keeping it hidden in RAM, and hidden tray launches skip spawning it until you open Settings.
- **Pure-Rust native Win32 layered overlay (Windows)**: Replaces the always-resident hidden WebView2 overlay with a zero-dependency `UpdateLayeredWindow` pill and live streaming card (`0.16 ms` show latency, `0 MB` GPU VRAM, `0.00%` idle CPU, and **zero** background `msedgewebview2.exe` processes whenever Settings is closed). Set `HANDY_WEBVIEW_OVERLAY=1` to fall back to the WebView2 overlay anytime.
- **Lazy Linux & macOS overlay**: Skips spawning the hidden overlay WebView entirely whenever `overlay_style` is set to _None_.
- **End-to-end runtime optimizations**: In-memory `RwLock` settings cache (`62 µs` hot path), Windows working-set trimming (`SetProcessWorkingSetSize`), zero-GPU lazy TinyASR workers (skipping `ggml`/`Vulkan` DLL loads and boot-time GPU probes), off-critical-path WAV verification & SQLite history writes, cached feedback chimes, `--no-warmup` for faster `llama-server` cold starts, and automatic cleanup of redundant `.gz` download blobs.

Measured live on Windows x64 (RTX 3070 · 12 logical cores · TinyASR + Gemma 3 4B):

| Operating State / Metric | Before (`v0.12.2`) | After (`v0.12.3`) | Improvement |
| :----------------------- | -----------------: | -----------------: | ----------: |
| **Idle Tray — Active Private RAM** | `123.76 MB` | **`1.17 MB`** | **105.8× less (`-99.1%`)** |
| **Idle Tray — Working Set** | `535.62 MB` | **`3.90 MB`** | **137.3× less (`-99.3%`)** |
| **Idle Tray — Dedicated GPU VRAM** | `33.84 MB` | **`0.00 MB`** | **100% freed** |
| **Idle Tray — Processes / Threads** | `8` (`7` WebView2) / `219` | **`1` (`0` WebView2) / `27`** | **8× fewer** |
| **Mandy + TinyASR Warm (No LLM) RAM** | `187.27 MB` | **`8.51 MB`** (`1.61 MB` trimmed) | **22.0× less (`-95.5%`)** |
| **Full Warm Stack (TinyASR + Gemma 3 4B)** | `692.33 MB` | **`333.89 MB`** | **2.07× less (`-51.8%`)** |
| **TinyASR Cold Worker Spawn + Load** | `203–276 ms` | **`156 ms`** (`0 MB` VRAM) | **1.3× – 1.77× faster** |

### Native Telegram TinyASR Support

- **37 ultra-light INT4 language packs (`29–38 MB` each, 75 languages)**: One-click download in **Settings > Models** (including **TinyASR (English, Russian, Ukrainian)** under _For your languages_ and all regional packs via search) with automatic Silero VAD setup and automatic cleanup of compressed `.gz` download blobs (~34 MB saved per pack).
- **Pure-Rust zero-GPU SIMD CPU engine**: Runs inside Mandy's isolated `--cpu-only` transcription worker without loading GPU or `transcribe-cpp` drivers — delivering **real-time Live streaming preview**, constant-RAM long-form file transcription, native Personal Dictionary vocabulary biasing, and full Stage-2 local LLM + Screen OCR compatibility across Windows, macOS, and Linux.

### <img src="docs/media/icons/llm.svg" alt="" width="22" height="22" /> Real-Time Local LLM Post-Processing

Mandy runs a two-stage pipeline—local speech recognition followed by Stage-2 LLM cleanup—that works seamlessly with any speech model (`Parakeet`, `Qwen3-ASR`, `Whisper`, `Cohere Transcribe 2`, `Moonshine`, `Canary`, `SenseVoice`, etc.). Configure it under **Settings > Post Process**:

- **Managed `llama-server` sidecar**: Downloads official `llama.cpp` binaries automatically across **Windows** (CUDA 12.4, Vulkan, CPU), **Linux** (CUDA 12.8, Vulkan, CPU on x64 and ARM64), and **macOS** (Apple Silicon Metal and Intel), plus in-app GGUF model downloads. You can also connect an external `llama-server`, Ollama, or LM Studio endpoint.
- **Incremental real-time cleanup for long prompts**: On streaming and chunked ASR backends, Mandy cleans finished sentences and clauses incrementally in the background _while you are still speaking_ and updates the Live overlay in real time—drastically cutting post-release wait times on long dictations while safely re-running a full pass on Command Mode or mid-sentence self-corrections (_"wait no"_, _"actually"_, _"scratch that"_).
- **Curated models tuned for 8 GB GPUs**:
  - **Gemma 3 4B Instruct (`Q4_K_M`)**: Outstanding English prose, instruction following, and on-screen spelling rescue (~2.9 GB VRAM).
  - **Qwen3 4B (`Q4_K_M`)**: Strong balanced cleanup accuracy and self-correction handling (~2.9 GB VRAM).
  - **Qwen2.5 3B Instruct (`Q4_K_M`)**: Fast non-thinking model with a lighter memory footprint (~2.4 GB VRAM).
  - **Qwen3 1.7B (`Q4_K_M`)**: Ultra-lightweight option when running heavy workloads (~1.5 GB VRAM).
  - Custom `.gguf` models are supported too.
- **Low-latency VRAM discipline**: Starts warming `llama-server` on keypress while you speak, defaults to a `4096`-token context window (`ctx_size`) with `cache_prompt: true` static system-prompt KV-cache reuse, Flash Attention + `Q8_0` KV-cache quantization, automatic idle unloading (5 minutes by default), and OS-enforced cleanup on exit (Windows Job Objects / Linux `PR_SET_PDEATHSIG`) so VRAM is never leaked.

### <img src="docs/media/icons/display.svg" alt="" width="22" height="22" /> Full-Display Screen Recognition & Phonetic Term Rescue

Never fight phonetic misspellings of project names, products, UI labels, or people's names written on your monitor:

- **Full-display capture + native OS accessibility**:
  - **Windows**: Captures the active monitor off-thread via Win32 GDI + offline **WinRT `Windows.Media.Ocr.OcrEngine`** (scanning all visible windows, not just the focused box), collects visible window titles, and reads focused UI Automation context.
  - **macOS**: Reads active app/window metadata and focused elements via `NSWorkspace` and `AXUIElement` (with AppleScript fallback).
  - **Linux**: Reads active and visible windows via **Hyprland / Sway / X11** and focused elements via **AT-SPI2**.
- **Pre-OCR privacy masking**: Before OCR runs on Windows, any visible window matching your privacy denylist (1Password, Bitwarden, KeePass, LastPass, Dashlane, Enpass, Proton Pass, Incognito/InPrivate browser windows, UAC prompts, etc.) is painted out with a solid black rectangle so private credentials are never read or sent to any LLM. Password fields (`IsPassword` / `AXSecureTextField` / `ATSPI_ROLE_PASSWORD_TEXT`) are always skipped.
- **Post-ASR phonetic & fuzzy matching**: After transcription completes, Mandy matches spoken words and bigrams against every visible term on your display using phonetic skeletons, Soundex, Jaro-Winkler, and Levenshtein similarity—surfacing likely on-screen matches (such as `"tripod"` → `Tripo3D`, `"kaylith"` → `Kaelith`) directly to Stage 2 so the exact spelling on screen wins.

### <img src="docs/media/icons/digits.svg" alt="" width="22" height="22" /> Smart Formatting, Digits & Multipliers, Personal Dictionary

- **Crisp numbers and multipliers**: Automatically formats lists and quantities as digits (_"one, two, or three"_ → **`1, 2, or 3`**, _"five minutes"_ → **`5 minutes`**, _"fifty percent"_ → **`50%`**) and multipliers cleanly (_"one hundred times faster"_ → **`100x faster`**), backed by a deterministic post-LLM normalizer that leaves natural English idioms (_"one of the best"_, _"once"_, _"someone"_) untouched.
- **Personal Dictionary**: Add preferred spellings or explicit spoken-to-written rules (e.g., `"cube ctl"` → `"kubectl"`). Entries are injected into the Stage-2 prompt, passed to ASR backends that support biasing, and enforced deterministically after LLM output.
- **Keep transcripts on clipboard (`Ctrl+V`)**: By default, Mandy restores your previous clipboard after pasting. Switch **Settings > Advanced > Clipboard Handling** to **Copy to Clipboard** to keep the cleaned final text on your clipboard so `Ctrl+V` works anywhere—even if no text field was focused while you spoke.

### <img src="docs/media/icons/edit.svg" alt="" width="22" height="22" /> Per-App Tone Profiles & Selected-Text Edit Mode

Configure these options under **Settings > Post Process > Context & Smart Editing**:

- **Automatic tone & formatting profiles**: Adapts style to the app you are typing into—**Casual** in chat apps (`Slack`, `Discord`, `WhatsApp`, `Teams`), **Formal** in email and documents (`Gmail`, `Outlook`, `Notion`, `Word`), and **Technical** in code editors and terminals (`VS Code`, `Cursor`, `T3 Code`, terminals)—plus custom per-app rules matched by executable name, bundle ID, or window title.
- **Highlight-to-edit Command Mode**: Select existing text anywhere, trigger your shortcut, and speak a transformation (_"make this shorter and more casual"_, _"fix grammar"_, _"turn this into bullet points"_). Mandy reads the selection silently via OS accessibility APIs without touching your clipboard and pastes the rewritten result in place. An optional clipboard fallback for legacy apps is available and strictly blocked inside terminal emulators so `Ctrl+C` never interrupts a running shell process.

### <img src="docs/media/icons/overlay.svg" alt="" width="22" height="22" /> Clickable Recording Overlay Controls

- **Finish or cancel with your mouse**: During recording, click the **left teal indicator dot** (which morphs into a stop square on hover) in the floating pill to finish and transcribe immediately—just like releasing or re-tapping your shortcut—without stealing focus from your active app, or click `×` on the right to cancel.

### <img src="docs/media/icons/cloud.svg" alt="" width="22" height="22" /> Online Providers & Bi-Directional Failover

Prefer zero local LLM VRAM usage or larger 70B–120B cloud models? Select **OpenAI**, **Anthropic**, **OpenRouter**, **Groq**, **Cerebras**, **Z.AI**, **AWS Bedrock (Mantle)**, **Apple Intelligence**, or any **Custom** OpenAI-compatible endpoint in **Settings > Post Process**:

- **Cloud-to-local offline failover**: If your active cloud provider is offline or rate-limited, Mandy automatically falls back to your local `llama-server` (when installed) so dictation keeps working seamlessly.
- **Local-to-cloud fallback**: Optionally configure a cloud fallback when running in local mode if your local server is stopped or times out.

---

## Quick Start

### Installation

1. Download the latest installer for **Windows** (`.exe` / `.msi`), **macOS** (`.dmg`), or **Linux** (`.AppImage` / `.deb` / `.rpm`) from the [releases page](https://github.com/Axyl07/Mandy/releases) or build from source using [BUILD.md](BUILD.md).
2. Install and launch **Mandy**, granting microphone and accessibility permissions when prompted.
3. Open **Settings > Models** and download a speech model (such as `TinyASR` for ultra-light CPU streaming, `Parakeet Unified EN 0.6B`, `Qwen3-ASR 0.6B`, or `Whisper`).
4. Open **Settings > Post Process** to install `llama-server` and download a local LLM (e.g., `Gemma 3 4B`), or configure a cloud provider.
5. Set your keyboard shortcut in **Settings > General** and start dictating.

> **First-launch note (unsigned OS installers):** Mandy release packages are signed with Tauri `minisign` updater keys (verifiable below) so built-in auto-updates are cryptographically verified, but do not yet use paid Apple Developer or Microsoft Authenticode certificates:
>
> - **Windows SmartScreen:** Click **More info → Run anyway** on the first install.
> - **macOS Gatekeeper:** After dragging **Mandy** to Applications, remove the quarantine attribute once in Terminal: `xattr -dr com.apple.quarantine /Applications/Mandy.app`.

Mandy stores its settings, database, local models, and logs separately from upstream Handy under `com.axyl.mandy`:

- **Windows Data**: `C:\Users\{username}\AppData\Roaming\com.axyl.mandy\`
- **Windows Logs**: `C:\Users\{username}\AppData\Local\com.axyl.mandy\logs\`
- **macOS**: `~/Library/Application Support/com.axyl.mandy/`
- **Linux**: `~/.config/com.axyl.mandy/`

ASR models already cached under `~/.cache/huggingface/hub/` are detected automatically without redownloading.

### Development Setup

For platform-specific prerequisites and build instructions, see [BUILD.md](BUILD.md).

```bash
bun install
bun run tauri dev
```

---

## Core Dictation Engine (from Handy)

Mandy retains all of Handy's cross-platform speech capture, desktop integration, and utility tooling:

- **Configurable shortcuts**: Hold-to-record, tap-to-toggle, or dedicated Hold-only / Toggle-only bindings.
- **Silero VAD**: Filters silence before transcription.
- **Broad ASR model catalog**: Supports Telegram TinyASR (37 ultra-light `29–38 MB` INT4 packs across 75 languages), Whisper (`Tiny` / `Small` / `Medium` / `Large v3` / `Large v3 Turbo`), Parakeet (`Unified EN 0.6B`, `TDT 0.6B v3`, `Nemotron Streaming`), Qwen3-ASR (`0.6B`, `1.7B`), Cohere Transcribe 2, Canary, Moonshine, SenseVoice, Granite Speech, Voxtral, and custom Whisper GGML `.bin` models placed in `{app_data_dir}/models/`.
- **History & audio playback**: Browse past transcriptions alongside saved audio locally.
- **Pasting & feedback**: Supports clipboard paste (`Ctrl+V`, `Ctrl+Shift+V`, `Shift+Insert`), direct typing, optional auto-submit, reliable clipboard restoration (`Reliable Paste (Beta)` in Debug mode), live or minimal floating overlay, and sound cues.
- **Cross-platform support**: Works natively on Windows, macOS, and Linux.

### Debug Mode

Open Debug settings for troubleshooting, reliable paste, and paste timing delays by pressing:

- **macOS**: `Cmd+Shift+D`
- **Windows/Linux**: `Ctrl+Shift+D`

### CLI Parameters

Command-line flags work on Windows, macOS, and Linux for controlling a running instance, customizing startup behavior, or running headless transcriptions (note that the binary filename remains `handy` / `handy.exe`):

```bash
handy --toggle-transcription    # Toggle recording on/off
handy --toggle-post-process     # Toggle recording with post-processing on/off
handy --cancel                  # Cancel the current operation
handy --start-hidden            # Start without showing the main window
handy --no-tray                 # Start without the system tray icon
handy --debug                   # Enable debug mode with verbose logging
handy --list-models             # List available ASR models (--json supported)
handy --list-devices            # List compute devices (--device-index N)
handy --transcribe-file out.wav # Transcribe a 16 kHz mono WAV headlessly and exit
handy --help                    # Show all available flags
```

### Transcription Hook

On macOS and Linux, you can run a custom script before Mandy pastes text by placing an executable at `hooks/transcription` inside Mandy's data directory (`~/Library/Application Support/com.axyl.mandy/` on macOS, `~/.local/share/com.axyl.mandy/` on Linux). Mandy passes the final post-processed text via stdin and pastes stdout (with a 30-second timeout; empty output cancels pasting).

---

## Known Issues & Troubleshooting

### Administrator Apps (Windows)

Windows does not allow non-elevated apps to capture global shortcuts or paste into applications running as Administrator. To dictate into elevated apps, run Mandy as Administrator as well.

### Previous Clipboard Content Is Pasted Instead of the Transcription

If the transcription is correct in **History** but pasting inserts older clipboard content under load, open Debug mode (`Cmd+Shift+D` on macOS, `Ctrl+Shift+D` on Windows/Linux) and enable **Reliable Paste (Beta)** (macOS/Windows) or increase **Paste Delay (After)**.

### Vulkan Overlays and Capture Tools on Windows (`HANDY_KEEP_VULKAN_IMPLICIT_LAYERS`)

Mandy asks the Windows Vulkan loader to skip implicit layers by default to avoid crashes from third-party game overlay and capture hooks while keeping GPU acceleration enabled. To opt out for debugging, quit Mandy completely and launch it from PowerShell with:

```powershell
$env:HANDY_KEEP_VULKAN_IMPLICIT_LAYERS = "1"
& "$env:LOCALAPPDATA\Mandy\handy.exe"
```

### Linux Notes

- **Text input tools**: Clipboard and direct typing on Linux use `xdotool` (X11), `wtype` (Wayland), or `dotool` / `ydotool`.
- **Runtime dependency**: Ensure `libgtk-layer-shell0` (Ubuntu/Debian) or `gtk-layer-shell` (Fedora/Arch) is installed. Set `HANDY_NO_GTK_LAYER_SHELL=1` if the overlay causes issues under your Wayland compositor, or set **Overlay Position: None** in **Settings > Advanced**.
- **Wayland shortcuts**: Bind global shortcuts in GNOME, KDE, Sway, or Hyprland to `handy --toggle-transcription`, `handy --toggle-post-process`, or `pkill -USR2 -n handy`.

---

## Verify Release Signatures

Release artifacts can be verified against the public key in [`src-tauri/tauri.conf.json`](src-tauri/tauri.conf.json) under `plugins.updater.pubkey` using `minisign`:

```bash
ARTIFACT="Mandy_0.12.4_amd64.AppImage"

python3 - "$ARTIFACT" <<'PY'
import base64, pathlib, sys

artifact = sys.argv[1]
pub = pathlib.Path("mandy.pub.b64").read_text().strip()
pathlib.Path("mandy.pub").write_bytes(base64.b64decode(pub))

sig = pathlib.Path(f"{artifact}.sig").read_text().strip()
pathlib.Path(f"{artifact}.minisig").write_bytes(base64.b64decode(sig))
PY

minisign -Vm "$ARTIFACT" -p mandy.pub -x "$ARTIFACT.minisig"
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

Mandy is built on top of [Handy](https://github.com/cjpais/Handy) (MIT) by [@cjpais](https://github.com/cjpais) and contributors, using its own name, icons, deep ocean-teal theme, and bundle identifier (`com.axyl.mandy`).

---

## Acknowledgments

- **[Handy](https://github.com/cjpais/Handy)** for the open-source speech-to-text foundation
- **llama.cpp** for fast local LLM inference via `llama-server`
- **Silero** for lightweight voice activity detection
- **Whisper, Parakeet, Qwen, and Gemma** open-weight speech and language models
- **Tauri** for the cross-platform Rust desktop framework
