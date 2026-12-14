# Mandy

**A private, offline-first speech-to-text and smart dictation application with local LLM post-processing.**

Mandy is a cross-platform desktop application built on [Handy](https://github.com/cjpais/Handy). Press a shortcut, speak naturally, and get clean, properly formatted text pasted directly into whatever app you are using. Both speech recognition and AI cleanup run on your own computer by default, while giving you full control to switch to an online provider whenever you want a larger model.

## Why Mandy?

- **Private by default**: Speech transcription and LLM cleanup run locally on your machine. Nothing leaves your computer unless you explicitly select an online provider.
- **On-device AI post-processing**: Built-in managed `llama-server` sidecar removes filler words, fixes grammar and punctuation, formats lists, and resolves self-corrections using local quantized models on your GPU or CPU.
- **Complete control over who reads your transcripts**: Keep everything local, or switch to **OpenAI**, **Anthropic**, **OpenRouter**, **Groq**, **Cerebras**, **Z.AI**, **AWS Bedrock (Mantle)**, **Apple Intelligence**, or a **Custom** endpoint when you need stronger model quality. Automatic failover keeps dictation working offline if a cloud provider is unreachable.
- **Context-aware editing and spelling**: Uses active window metadata, optional on-screen hints, per-app tone profiles, and your Personal Dictionary so technical terms, names, and formatting match where you are typing.
- **Works across your workflow**: Highlight existing text and speak a command to edit it in place, or configure clipboard handling to keep transcribed text ready for `Ctrl+V`.

## What Mandy Adds

### Local LLM Post-Processing

Mandy runs a two-stage pipeline—local speech recognition followed by Stage-2 LLM cleanup—that works with any speech model (Qwen3-ASR, Parakeet, Whisper, Cohere Transcribe 2, Moonshine, etc.). You can configure it under **Settings > Post Process**:

- **Managed `llama-server` sidecar**: Installs official `llama.cpp` server binaries across **Windows** (CUDA 12.4, Vulkan, CPU), **Linux** (CUDA 12.8, Vulkan, CPU on x64 and ARM64), and **macOS** (Apple Silicon Metal and Intel) and downloads quantized GGUF models directly in the app. You can also point to an external `llama-server`, Ollama, or LM Studio instance.
- **Curated models tuned for 8 GB GPUs**:
  - **Qwen3 4B (`Q4_K_M`)**: Balanced cleanup accuracy, self-correction handling, and speed (~2.9 GB VRAM).
  - **Gemma 3 4B Instruct (`Q4_K_M`)**: Strong English prose and on-screen spelling accuracy (~2.9 GB VRAM).
  - **Qwen2.5 3B Instruct (`Q4_K_M`)**: Fast non-thinking model with lower memory footprint (~2.4 GB VRAM).
  - **Qwen3 1.7B (`Q4_K_M`)**: Lightweight option when running games or heavy GPU workloads (~1.5 GB VRAM).
  - Custom `.gguf` files are also supported.
- **Low-latency memory management**: Starts warming `llama-server` on keypress while you speak, keeps static instructions in the `system` prompt for KV-cache prefix reuse (`cache_prompt: true`), disables thinking tokens, enables Flash Attention + `Q8_0` KV-cache quantization by default, unloads idle models automatically (5 minutes by default), and terminates child servers cleanly on exit (Windows Job Objects / Linux `PR_SET_PDEATHSIG`) so VRAM is never leaked.
- **Automatic cleanup on primary shortcut**: Runs Stage-2 cleanup automatically on your main dictation shortcut using the **Smart Dictation Cleanup** prompt.

### Online Providers and Failover

When you want higher-capacity cloud models without keeping a local LLM loaded in VRAM, pick any supported provider in **Settings > Post Process** and add your API key.

- **Cloud-to-local failover**: If a cloud provider is active and your network or API fails, Mandy falls back to your local `llama-server` (when installed) so dictation continues working offline.
- **Local-to-cloud fallback**: Optionally set a cloud fallback provider when using local mode in case the local server is stopped or times out.

### Context Awareness, Style Profiles, and Edit Mode

Configure these options under **Settings > Post Process > Context & Smart Editing**:

- **Active window and on-screen context**: Captures the active app and window title at keypress and reads a bounded snippet (`<= 600` characters, `<= 120 ms` off-thread) using native OS accessibility APIs (**Windows UI Automation**, **macOS `NSWorkspace` / `AXUIElement`**, and **Linux Hyprland/Sway/X11 + AT-SPI2**) to pick up exact spellings of names, projects, and technical terms visible on screen without delaying audio capture.
- **Selected-text edit mode**: If text is selected when you press your shortcut, Mandy captures the selection and treats your speech as an editing instruction (such as _"make this shorter"_, _"fix grammar"_, or _"turn into bullet points"_). An optional legacy clipboard (`Ctrl+C` / `Cmd+C`) fallback is available for apps that do not expose accessibility text selections, and is automatically blocked inside terminal emulators across Windows, macOS, and Linux.
- **Per-app tone profiles**: Automatically applies **Casual** tone in chat apps, **Formal** in email/docs, and **Technical** in editors/terminals, alongside custom rules you can define by process name, bundle ID, or window title.
- **Privacy denylist and password guards**: Password fields (`IsPassword` / `AXSecureTextField` / `ATSPI_ROLE_PASSWORD_TEXT`) and denylisted apps or private browser windows (1Password, Bitwarden, KeePass, LastPass, Dashlane, Enpass, Proton Pass, Incognito/InPrivate, UAC prompts, etc.) are always excluded from screen and selection reads.

### Personal Dictionary and Clipboard Control

- **Personal Dictionary**: Add preferred spellings or spoken-to-written replacements (e.g., `"cube ctl"` -> `"kubectl"`). Entries are provided in the prompt and applied deterministically after LLM output so exact terms always come through cleanly.
- **Keep transcripts on clipboard (`Ctrl+V`)**: By default, Mandy restores your previous clipboard after pasting into a text field. To keep the cleaned transcript on your clipboard so you can paste it anywhere with `Ctrl+V` (including when no text box was focused), set **Settings > Advanced > Clipboard Handling** to **Copy to Clipboard**.

## Quick Start

### Installation

1. Download the latest installer for Windows (`.exe` / `.msi`), macOS (`.dmg`), or Linux (`.AppImage` / `.deb` / `.rpm`) from the [releases page](https://github.com/Axyl07/Mandy/releases) or build from source using [BUILD.md](BUILD.md).
2. Install and launch Mandy, then grant microphone and accessibility permissions if prompted.
3. Open **Settings > Models** and download a speech model (such as Parakeet Unified English 0.6B, Qwen3-ASR 0.6B, or Whisper).
4. Open **Settings > Post Process** to install `llama-server` and download a local LLM, or configure a cloud provider.
5. Set your keyboard shortcut in **Settings > General** and start dictating.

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

## Core Dictation Features (from Handy)

Mandy retains Handy's cross-platform speech capture, desktop integration, and utility tooling:

- **Configurable shortcuts**: Hold to record and release to stop, or tap to toggle recording on and off (Hold-only and Toggle-only modes are also supported).
- **Silero VAD**: Filters silence before transcription.
- **Wide ASR model catalog**: Supports Whisper (`Tiny` / `Small` / `Medium` / `Large v3` / `Large v3 Turbo`), Parakeet (`Unified EN 0.6B`, `TDT 0.6B v3`, `Nemotron Streaming`), Qwen3-ASR (`0.6B`, `1.7B`), Cohere Transcribe 2, Canary, Moonshine, SenseVoice, Granite Speech, Voxtral, and custom Whisper GGML `.bin` models placed in `{app_data_dir}/models/`.
- **History and audio recordings**: Browse past transcriptions and replay saved audio locally.
- **Pasting and overlay**: Supports clipboard paste (`Ctrl+V`, `Ctrl+Shift+V`, `Shift+Insert`), direct typing, optional auto-submit, reliable clipboard restoration (`Reliable Paste (Beta)` in Debug mode), external script output, a recording overlay, and audio feedback.
- **Cross-platform support**: Works on Windows, macOS, and Linux.

### Debug Mode

Access Debug settings for troubleshooting, reliable paste, and paste timing delays by pressing:

- **macOS**: `Cmd+Shift+D`
- **Windows/Linux**: `Ctrl+Shift+D`

### CLI Parameters

Command-line flags work on Windows, macOS, and Linux for controlling a running instance, customizing startup behavior, or running headless file transcriptions (note that the executable filename remains `handy` / `handy.exe`):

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

On macOS and Linux, you can run a custom script before Mandy pastes text by placing an executable at `hooks/transcription` inside Mandy's app data folder (`~/Library/Application Support/com.axyl.mandy/` on macOS, `~/.local/share/com.axyl.mandy/` on Linux). Mandy writes the final post-processed text to stdin and pastes stdout (with a 30-second timeout; empty output cancels pasting).

## Known Issues & Troubleshooting

### Administrator Apps (Windows)

Windows does not let non-elevated apps paste or capture global shortcuts into applications running as Administrator. To dictate into elevated apps, run Mandy as Administrator as well.

### Previous Clipboard Content Is Pasted Instead of the Transcription

If the transcription is correct in **History** but pasting inserts older clipboard content under load, open Debug mode (`Cmd+Shift+D` on macOS, `Ctrl+Shift+D` on Windows/Linux) and try **Reliable Paste (Beta)** (macOS/Windows) or increase **Paste Delay (After)**.

### Vulkan Overlays and Capture Tools on Windows (`HANDY_KEEP_VULKAN_IMPLICIT_LAYERS`)

Mandy asks the Windows Vulkan loader to skip implicit layers by default to avoid crashes from third-party game overlay and capture hooks. GPU acceleration stays enabled. To opt out for debugging, quit Mandy completely and launch it from PowerShell with:

```powershell
$env:HANDY_KEEP_VULKAN_IMPLICIT_LAYERS = "1"
& "$env:LOCALAPPDATA\Mandy\handy.exe"
```

### Linux Notes

- **Text input tools**: Clipboard and direct typing on Linux use `xdotool` (X11), `wtype` (Wayland), or `dotool` / `ydotool`.
- **Runtime dependency**: Ensure `libgtk-layer-shell0` (Ubuntu/Debian) or `gtk-layer-shell` (Fedora/Arch) is installed. Set `HANDY_NO_GTK_LAYER_SHELL=1` if the overlay causes issues under a Wayland compositor, or `Overlay Position: None` in **Settings > Advanced** if focus steals prevent pasting.
- **Wayland shortcuts**: Bind global shortcuts in GNOME, KDE, Sway, or Hyprland to `handy --toggle-transcription`, `handy --toggle-post-process`, or `pkill -USR2 -n handy`.

## Verify Release Signatures

Release artifacts can be verified against the public key in [`src-tauri/tauri.conf.json`](src-tauri/tauri.conf.json) under `plugins.updater.pubkey` using `minisign`:

```bash
ARTIFACT="Mandy_0.10.3_amd64.AppImage"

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

## License

MIT License - see [LICENSE](LICENSE) file for details.

Mandy is built on top of [Handy](https://github.com/cjpais/Handy) (MIT) by [@cjpais](https://github.com/cjpais) and contributors, using its own name, icons, theme, and bundle identifier (`com.axyl.mandy`).

## Acknowledgments

- **[Handy](https://github.com/cjpais/Handy)** for the open-source speech-to-text foundation
- **llama.cpp** for fast local LLM inference via `llama-server`
- **Silero** for lightweight voice activity detection
- **Whisper, Parakeet, Qwen, and Gemma** open-weight speech and language models
- **Tauri** for the cross-platform Rust desktop framework
