"""Generate crisp PDF documentation (Installation, User, Troubleshooting Guides) via PySide6 QPrinter."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Use native Windows platform plugin so QPrinter embeds real Windows Segoe UI / Consolas fonts
# (Qt's 'offscreen' plugin has no Windows font database and renders solid boxes instead of glyphs).
if os.name == "nt" and os.environ.get("QT_QPA_PLATFORM") == "offscreen":
    os.environ.pop("QT_QPA_PLATFORM", None)

from PySide6.QtCore import QMarginsF
from PySide6.QtGui import QPageLayout, QPageSize, QTextDocument
from PySide6.QtPrintSupport import QPrinter
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent.parent


def _render_html_to_pdf(title: str, subtitle: str, body_html: str, out_pdf: Path) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    html = f"""
    <html>
    <head>
      <style>
        body {{ font-family: "Segoe UI", "Khmer OS Siemreap", sans-serif; color: #1E293B; font-size: 10.5pt; line-height: 1.5; }}
        .header {{ background-color: #0F172A; color: #F8FAFC; padding: 18px 22px; border-radius: 6px; margin-bottom: 16px; }}
        .header h1 {{ margin: 0; font-size: 18pt; color: #FFFFFF; }}
        .header p {{ margin: 6px 0 0 0; font-size: 10pt; color: #38BDF8; }}
        h2 {{ color: #3730A3; border-bottom: 1px solid #CBD5E1; padding-bottom: 4px; margin-top: 16px; font-size: 13pt; }}
        h3 {{ color: #0F172A; margin-top: 12px; font-size: 11pt; }}
        code, pre {{ font-family: Consolas, monospace; background-color: #F1F5F9; padding: 2px 5px; border-radius: 3px; font-size: 9.5pt; }}
        pre {{ padding: 10px; border: 1px solid #CBD5E1; white-space: pre-wrap; }}
        table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
        th {{ background-color: #1E293B; color: #FFFFFF; text-align: left; padding: 6px 8px; font-size: 9.5pt; }}
        td {{ border: 1px solid #CBD5E1; padding: 6px 8px; font-size: 9.5pt; }}
        ul, ol {{ margin-top: 4px; }}
        .note {{ background-color: #EEF2FF; border-left: 4px solid #4F46E5; padding: 8px 12px; margin: 10px 0; }}
      </style>
    </head>
    <body>
      <div class="header">
        <h1>{title}</h1>
        <p>{subtitle}</p>
      </div>
      {body_html}
    </body>
    </html>
    """
    doc = QTextDocument()
    doc.setHtml(html)
    printer = QPrinter(QPrinter.PrinterMode.HighResolution)
    printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
    printer.setOutputFileName(str(out_pdf))
    layout = QPageLayout(
        QPageSize(QPageSize.PageSizeId.A4),
        QPageLayout.Orientation.Portrait,
        QMarginsF(14, 14, 14, 14),
        QPageLayout.Unit.Millimeter,
    )
    printer.setPageLayout(layout)
    doc.print_(printer)


def generate_all_pdfs(out_dir: Path) -> list[Path]:
    _ = QApplication.instance() or QApplication([])

    install_html = """
    <h2>1. System Requirements (Windows 10 / 11 64-bit)</h2>
    <table>
      <tr><th>Component</th><th>GPU Edition (Recommended)</th><th>CPU Edition</th></tr>
      <tr><td>Operating System</td><td>Windows 10 (1809+) or Windows 11, 64-bit</td><td>Windows 10 (1809+) or Windows 11, 64-bit</td></tr>
      <tr><td>GPU / VRAM</td><td>NVIDIA RTX / GTX GPU with CUDA 12.1+ driver &amp; &ge; 6 GB VRAM</td><td>Not required</td></tr>
      <tr><td>RAM</td><td>16 GB recommended (8 GB minimum)</td><td>16 GB recommended</td></tr>
      <tr><td>Disk Space</td><td>12 GB+ free (App runtime + VoxCPM 2 weights)</td><td>10 GB+ free</td></tr>
    </table>

    <h2>2. Installing via Windows Installer (Recommended)</h2>
    <ol>
      <li>Run <code>ZACK_AI_VOICE_STUDIO_SETUP.exe</code>.</li>
      <li>Choose your installation directory (default: <code>C:\\Program Files\\ZACK AI VOICE STUDIO\\</code>).</li>
      <li>Select your preferred AI Models directory (default: <code>%LOCALAPPDATA%\\ZACK AI VOICE STUDIO\\Models</code>).</li>
      <li>Optionally enable Desktop and Start Menu shortcuts and click <b>Install</b>.</li>
      <li>Launch <b>ZACK AI VOICE STUDIO</b>. All Projects, Voice Profiles, Logs, and Config are stored safely in <code>%LOCALAPPDATA%\\ZACK AI VOICE STUDIO\\</code> so Windows Program Files permissions never block saving.</li>
    </ol>

    <h2>3. Portable One-Folder Usage</h2>
    <p>Extract the <code>ZACK_AI_VOICE_STUDIO</code> folder to any writable location (e.g., <code>D:\\Apps\\ZACK_AI_VOICE_STUDIO</code>) and run <code>app\\ZACK_AI_VOICE_STUDIO.exe</code>. To keep Projects and Config inside the portable folder itself, place an empty file named <code>portable.flag</code> next to <code>ZACK_AI_VOICE_STUDIO.exe</code>.</p>

    <h2>4. Installing AI Models (VoxCPM 2 — Local &amp; Offline)</h2>
    <div class="note">
      <b>Important:</b> Large multi-gigabyte AI checkpoints are never embedded inside the executable. The studio never downloads models without your explicit consent.
    </div>
    <ol>
      <li>Open <b>AI Models Manager</b> from the left sidebar (module 12), or place downloaded model files directly in your configured <code>Models\\voxcpm2\\</code> folder.</li>
      <li><b>VoxCPM 2</b> (<code>openbmb/VoxCPM2</code>, Apache-2.0): Primary 48 kHz multilingual engine supporting 30 languages including <b>Khmer (km)</b>, English, Chinese, Japanese, Korean, Thai, and Vietnamese. Size: ~4.9 GB.</li>
      <li>You can point the studio to any existing Models folder via <b>Settings &rarr; AI Models Directory</b> or by setting the <code>ZACK_MODELS_DIR</code> environment variable.</li>
    </ol>
    """

    user_html = """
    <h2>1. Five-Step Narration Workflow</h2>
    <ol>
      <li><b>Step 1 — Write or Import Script:</b> Type or paste Khmer/English text directly into the large center Script Editor, or import <code>.txt</code>, <code>.docx</code>, <code>.pdf</code>, <code>.srt</code>, or <code>.vtt</code> files. Use <code>A-</code> / <code>A+</code> zoom for comfortable reading.</li>
      <li><b>Step 2 — Select Voice:</b> Browse the collapsible Left Voice Library (<code>Voices</code>) or full <b>Voice Library</b> gallery. Filter by Khmer categories (<i>Male Narrator, Female Narrator, Documentary, News Presenter, Young Male/Female, Mature, Storytelling, Cartoon</i>), audition real AI previews, star favorites, or compare up to 4 voices side by side.</li>
      <li><b>Step 3 — Voice Settings:</b> Open the collapsible Right Settings panel to tune Speed, Pitch, Emotion, Speaking Style, Pronunciation, and Render Mode (<i>Fast / Balanced / High Quality</i>).</li>
      <li><b>Step 4 — Generate Audio:</b> Click <b>Generate Audio</b> for the entire script, or use <b>Generate Part</b> for a selected paragraph, sentence, or quick preview. Monitor honest real-time stage, GPU/VRAM, CPU/RAM, and queue telemetry.</li>
      <li><b>Step 5 — Listen &amp; Export:</b> Audition via the bottom waveform player (Play, Pause, Resume, Stop, Replay, Speed, Volume, collapsible Waveform) and click <b>Export Audio</b> to save <code>MP3</code>, <code>WAV</code>, <code>SRT</code>, <code>VTT</code>, <code>TXT</code>, or a complete project bundle.</li>
    </ol>

    <h2>2. Single Voice vs. Multi-Voice Modes</h2>
    <ul>
      <li><b>Single Voice (Default):</b> Uses persistent <b>Voice Identity Anchor Locking</b> so every paragraph, sentence, and chunk retains the exact same speaker identity with zero random voice drift.</li>
      <li><b>Multi-Voice Mode:</b> Tag dialogue with <code>[NARRATOR]</code>, <code>[DARA]</code>, <code>[FATHER]</code>, <code>[MOTHER]</code>, or custom names. Assign each character manually in the Character Assignment table (never randomly assigned) and optionally export separate WAV tracks per character.</li>
    </ul>

    <h2>3. Full 13-Module Studio Suite</h2>
    <p>Beyond Text to Speech, the collapsible left sidebar includes: <b>Dashboard</b>, <b>Voice Library</b>, <b>Character Manager</b>, <b>Voice Cloning</b> (requires explicit voice ownership/consent), <b>Projects &amp; Recovery</b>, <b>Audio Editor</b> (EQ, Compressor, Reverb, Noise Reduction, BGM Ducking), <b>Subtitle Studio</b> (Khmer Unicode ASS/SRT/VTT), <b>Speech to Text</b>, <b>AI Voice Translator</b>, <b>Batch Processing</b>, <b>AI Models Manager</b>, and <b>Settings</b>.</p>
    """

    trouble_html = """
    <h2>1. Model Not Found / Missing Weights</h2>
    <p>If generation warns that VoxCPM 2 weights are missing, verify that your <code>Models\\voxcpm2</code> folder contains <code>config.json</code> and the model <code>.safetensors</code> files, then check <b>Settings &rarr; AI Models Directory</b>.</p>

    <h2>2. GPU Not Detected / Running on CPU</h2>
    <ul>
      <li>Confirm you installed the <b>GPU Edition</b> (CUDA 12.1) and have a recent NVIDIA Studio or Game Ready driver installed.</li>
      <li>Check <b>Settings &rarr; Compute Device</b> is set to <code>auto</code> or <code>cuda</code>.</li>
      <li>On 6 GB VRAM GPUs (e.g., RTX 4050 / RTX 3060), keep <b>Low VRAM Mode</b> on <code>auto</code> — the studio automatically keeps steady peak VRAM around ~4.4 GB.</li>
      <li>If no NVIDIA GPU is present, the studio automatically falls back to CPU mode (slower inference, full functionality preserved).</li>
    </ul>

    <h2>3. MP3 / Video Export Requires FFmpeg</h2>
    <p>If FFmpeg is not bundled inside the <code>bin\\</code> folder or system PATH, WAV export works natively while MP3/FLAC/MP4 muxing requires FFmpeg. Install FFmpeg via Windows Terminal: <code>winget install Gyan.FFmpeg</code> and restart the studio.</p>

    <h2>4. Logs &amp; Crash Diagnostics</h2>
    <p>All runtime logs rotate automatically at <code>%LOCALAPPDATA%\\ZACK AI VOICE STUDIO\\logs\\zack_studio.log</code> and native crash traces are written to <code>fault.log</code>. Attach these files when reporting an issue on GitHub.</p>
    """

    files = [
        (
            "ZACK AI VOICE STUDIO — Installation Guide",
            "Version 2.0.0  •  Windows 10 & Windows 11 (64-bit)",
            install_html,
            out_dir / "Installation_Guide.pdf",
        ),
        (
            "ZACK AI VOICE STUDIO — User Guide",
            "Version 2.0.0  •  Khmer & Multilingual AI Voice Production",
            user_html,
            out_dir / "User_Guide.pdf",
        ),
        (
            "ZACK AI VOICE STUDIO — Troubleshooting Guide",
            "Version 2.0.0  •  Diagnostics, GPU/CPU, Models & Audio Exports",
            trouble_html,
            out_dir / "Troubleshooting.pdf",
        ),
    ]
    created: list[Path] = []
    for title, sub, html, target in files:
        _render_html_to_pdf(title, sub, html, target)
        created.append(target)
        print(f"Generated PDF: {target} ({target.stat().st_size} bytes)")
    return created


def generate_complete_guideline_pdf(out_pdf: Path) -> Path:
    _ = QApplication.instance() or QApplication([])
    complete_html = """
    <h2>1. Overview</h2>
    <p><b>ZACK AI VOICE STUDIO v2.0.0</b> is a standalone, local-first Windows desktop studio for Khmer and multilingual AI voice generation, zero-shot voice cloning, multi-character narration, audio editing, speech-to-text, and subtitle production. End users do <b>not</b> need Python, VS Code, or the NVIDIA CUDA Toolkit installed.</p>

    <h2>2. PC System Requirements (Windows 10 / 11 64-bit Only)</h2>
    <table>
      <tr><th>Component</th><th>Profile A: Minimum (CPU)</th><th>Profile B: Recommended (GPU)</th><th>Profile C: High Performance</th></tr>
      <tr><td><b>Windows OS</b></td><td>Win 10 (1809+) / Win 11 64-bit</td><td>Win 10 22H2 / Win 11 64-bit</td><td>Win 11 64-bit</td></tr>
      <tr><td><b>CPU</b></td><td>4-core / 8-thread x64</td><td>6-core / 12-thread+ (i5/i7/Ryzen 5+)</td><td>8–16 core modern CPU</td></tr>
      <tr><td><b>RAM</b></td><td>8 GB min (16 GB rec.)</td><td>16 GB – 32 GB</td><td>32 GB – 64 GB</td></tr>
      <tr><td><b>Storage</b></td><td>12 GB free SSD</td><td>20 GB+ NVMe SSD</td><td>50 GB+ NVMe Gen4 SSD</td></tr>
      <tr><td><b>GPU &amp; VRAM</b></td><td>None required (CPU mode)</td><td>NVIDIA RTX &ge; 6 GB VRAM (Driver &ge; 531.14)</td><td>NVIDIA RTX 12–24 GB VRAM (3060/4070/4080/4090)</td></tr>
      <tr><td><b>Speed</b></td><td>Slower (~4x–12x RTF)</td><td>Near real-time (~1.0x–1.2x RTF; 4.4 GB peak VRAM)</td><td>Sub-real-time (&lt; 0.6x RTF)</td></tr>
    </table>

    <h2>3. How to Install on Another Windows Laptop (Step-by-Step)</h2>
    <ol>
      <li><b>Copy BOTH Installer Files</b> from <code>release\\ZACK_AI_VOICE_STUDIO\\Installer\\</code> onto a USB drive (keep them in the same folder):
        <ul>
          <li><code>ZACK_AI_VOICE_STUDIO_SETUP.exe</code> (~2.7 MB)</li>
          <li><code>ZACK_AI_VOICE_STUDIO_SETUP-1.bin</code> (~2.49 GB — includes latest EXE, bundled FFmpeg, and PC Compatibility Checker)</li>
        </ul>
      </li>
      <li><b>Run the Installer:</b> Copy both files to the other laptop and double-click <code>ZACK_AI_VOICE_STUDIO_SETUP.exe</code>. If Windows SmartScreen displays <i>"Windows protected your PC"</i>, click <b>More info &rarr; Run anyway</b>.</li>
      <li><b>Follow the Wizard:</b> Click <b>Next &rarr; Install</b> (default folder: <code>C:\\Program Files\\ZACK AI VOICE STUDIO\\</code>). All user data (Projects, Voice Profiles, Logs, Settings) is stored safely in <code>%LOCALAPPDATA%\\ZACK AI VOICE STUDIO\\</code>.</li>
      <li><b>Check PC Compatibility:</b> From the Start Menu, open <b>PC Compatibility Checker</b> (<code>AI-Voice-Studio-PC-Checker.exe</code>) to verify GPU, driver, RAM, disk, and DLLs. If VC++ DLLs are missing, install Microsoft's official runtime once: <code>https://aka.ms/vs/17/release/vc_redist.x64.exe</code>.</li>
    </ol>

    <h2>4. Installing AI Models (VoxCPM 2 — Offline or Online)</h2>
    <div class="note">
      <b>External Model Storage:</b> VoxCPM 2 (~4.96 GB, Apache-2.0, 30 languages including <b>Khmer 48 kHz</b>) is kept outside the installer so future app updates are fast and never overwrite your models.
    </div>
    <ul>
      <li><b>Method A — In-App Download (Internet Needed Once):</b> Open ZACK AI VOICE STUDIO &rarr; click <b>12. AI Models Manager</b> &rarr; select <b>VoxCPM 2</b> &rarr; click <b>Download</b>.</li>
      <li><b>Method B — Fast Offline USB Copy (No Re-Download):</b> Copy your existing <code>models\\voxcpm2</code> folder into <code>C:\\Users\\&lt;Name&gt;\\AppData\\Local\\ZACK AI VOICE STUDIO\\Models\\voxcpm2</code> (or any folder, then select it in <b>13. Settings &rarr; AI Models Directory</b>).</li>
    </ul>

    <h2>5. Configuring GPU vs. CPU Mode</h2>
    <ol>
      <li>Open <b>13. Settings</b> (or click the top-right <b>Settings</b> button).</li>
      <li>Set <b>Compute Device</b> to <code>auto</code> (uses NVIDIA CUDA GPU automatically if driver &ge; 531.14 and &ge; 6 GB VRAM; otherwise falls back cleanly to CPU).</li>
      <li>On 6 GB VRAM laptops (e.g., RTX 4050 / RTX 3060), leave <b>Low VRAM Mode</b> on <code>auto</code> to keep steady VRAM around ~4.4 GB with zero out-of-memory errors.</li>
    </ol>

    <h2>6. Five-Step Text-to-Speech Workflow (Khmer &amp; English)</h2>
    <ol>
      <li><b>Step 1 — Write or Import Script:</b> Type, paste, or click <b>Import Script</b> (<code>TXT</code>, <code>DOCX</code>, <code>PDF</code>, <code>SRT</code>, <code>VTT</code>). Use <code>A-</code> / <code>A+</code> zoom for comfortable reading.</li>
      <li><b>Step 2 — Select Voice:</b> Browse 33+ Khmer characters (e.g., <i>Sokha, Dara, Vicheka, Piseth, Sreymom, Sophea</i>) and English voices in the collapsible left Voice Library. Click <b>Preview</b> to audition real AI speech, then <b>Apply Voice</b>.
        <ul>
          <li><b>Single Voice (Default):</b> Uses Voice Identity Anchor Locking so one voice narrates every paragraph consistently with zero voice switching.</li>
          <li><b>Multi-Voice Mode:</b> Tag dialogue with <code>[NARRATOR]</code>, <code>[DARA]</code>, <code>[FATHER]</code>, <code>[MOTHER]</code>, assign each character manually in the table, and optionally export separate per-character WAV tracks.</li>
        </ul>
      </li>
      <li><b>Step 3 — Voice Settings:</b> Use the collapsible right panel to adjust Speed, Pitch, Emotion, Speaking Style, Pronunciation, and Render Mode (<i>Fast / Balanced / High Quality</i>).</li>
      <li><b>Step 4 — Generate Audio:</b> Click <b>Generate Audio</b> (full script) or <b>Generate Part</b> (selected paragraph, sentence, or quick preview). Watch live stage, GPU/VRAM, and ETA telemetry.</li>
      <li><b>Step 5 — Listen &amp; Export:</b> Play, Pause, Resume, Stop, or Replay in the bottom waveform player, then click <b>Export Audio</b> to save <code>MP3</code>, <code>WAV</code>, <code>SRT</code>, <code>VTT</code>, <code>TXT</code>, or a complete project bundle.</li>
    </ol>

    <h2>7. Voice Cloning Guide</h2>
    <p><i>Important: Only clone voices that you own or have explicit permission to use.</i></p>
    <ol>
      <li>Open <b>5. Voice Cloning</b> in the left sidebar.</li>
      <li>Click <b>Upload Reference</b> to load a clean 3–15 second <code>WAV</code>, <code>MP3</code>, or <code>FLAC</code> clip, <b>or</b> click <b>Record Mic</b> (make sure your microphone is enabled in Windows Settings &rarr; Sound &rarr; Input and Privacy &rarr; Microphone).</li>
      <li>Optionally click <b>Clean Noise &amp; Silence</b> and <b>Analyze Quality</b> to check SNR and clipping.</li>
      <li>Enter a Voice Name, select Language (e.g., Khmer or English), check the ownership/consent box, and click <b>Save Voice Profile to Library</b>.</li>
      <li>Your cloned voice immediately appears under <b>Saved / My Profiles</b> in Text to Speech.</li>
    </ol>

    <h2>8. Exporting Audio, Subtitles &amp; Projects</h2>
    <ul>
      <li><b>MP3 / WAV Export:</b> Click <b>Export Audio &rarr; Export MP3</b> (192 kbps via bundled FFmpeg) or <b>Export WAV</b> (48 kHz 16-bit studio).</li>
      <li><b>Subtitles (SRT / VTT / ASS):</b> Export directly from <b>Export Audio</b> or open <b>8. Subtitle Studio</b> to edit timestamps, translate lines, customize Khmer Unicode font/color/outline, and burn into MP4 video.</li>
      <li><b>Projects &amp; Auto-Recovery:</b> Click <b>Save Project</b> in the top bar anytime. All scripts, character voice assignments, settings, and generated audio are restored automatically when reopening.</li>
    </ul>

    <h2>9. Troubleshooting Quick Reference</h2>
    <table>
      <tr><th>Issue</th><th>Solution</th></tr>
      <tr><td><i>"Windows protected your PC"</i> (SmartScreen)</td><td>Click <b>More info &rarr; Run anyway</b> (normal for unsigned local EXEs).</td></tr>
      <tr><td><i>"VoxCPM 2 weights were not found"</i></td><td>Download VoxCPM 2 in <b>AI Models Manager</b> or pick your existing <code>models</code> folder in <b>Settings &rarr; AI Models Directory</b>.</td></tr>
      <tr><td><i>"No Microphone Detected"</i></td><td>Enable your mic in <b>Windows Settings &rarr; System &rarr; Sound &rarr; Input</b> and <b>Privacy &amp; security &rarr; Microphone</b> (<i>Let desktop apps access your microphone</i> = ON), or use <b>Upload Reference</b>.</td></tr>
      <tr><td><i>"VCRUNTIME140.dll not found"</i></td><td>Install Microsoft VC++ 2015–2022 Redistributable (x64): <code>aka.ms/vs/17/release/vc_redist.x64.exe</code>.</td></tr>
      <tr><td>Slow voice generation</td><td>Expected on laptops without an NVIDIA &ge; 6 GB GPU (CPU fallback). On NVIDIA GPUs, update driver to &ge; 531.14 and use <b>Fast</b> or <b>Balanced</b> mode.</td></tr>
      <tr><td>Diagnostic Logs</td><td>Located at <code>%LOCALAPPDATA%\\ZACK AI VOICE STUDIO\\logs\\zack_studio.log</code> (and <code>fault.log</code>).</td></tr>
    </table>

    <h2>10. Updating &amp; Uninstalling Safely</h2>
    <ul>
      <li><b>Updating:</b> Run a newer <code>ZACK_AI_VOICE_STUDIO_SETUP.exe</code> directly over your existing installation. Your Projects, Voice Profiles, Settings, and AI Models in <code>%LOCALAPPDATA%\\ZACK AI VOICE STUDIO\\</code> are never erased.</li>
      <li><b>Uninstalling:</b> Use Start Menu &rarr; <b>Uninstall ZACK AI VOICE STUDIO</b> (or Windows Apps &amp; Features). When asked whether to delete user data, choose <b>NO</b> to keep all projects and downloaded AI models.</li>
    </ul>
    """
    _render_html_to_pdf(
        "ZACK AI VOICE STUDIO — Complete User & Deployment Guideline",
        "Version 2.0.0  •  Windows 10 / 11 (64-bit)  •  Installation, Models, TTS, Voice Cloning & Troubleshooting",
        complete_html,
        out_pdf,
    )
    print(f"Generated Complete Guideline PDF: {out_pdf} ({out_pdf.stat().st_size} bytes)")
    return out_pdf


if __name__ == "__main__":
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "release" / "ZACK_AI_VOICE_STUDIO" / "Documentation")
    generate_all_pdfs(dest)
    generate_complete_guideline_pdf(dest / "ZACK_AI_VOICE_STUDIO_Complete_Guideline.pdf")
