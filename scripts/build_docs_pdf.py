"""Generate crisp PDF documentation (Installation, User, Troubleshooting Guides) via PySide6 QPrinter."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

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


if __name__ == "__main__":
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "release" / "ZACK_AI_VOICE_STUDIO" / "Documentation")
    generate_all_pdfs(dest)
