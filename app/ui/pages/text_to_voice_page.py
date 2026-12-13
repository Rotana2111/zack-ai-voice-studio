"""Redesigned 5-Step Text-to-Speech & Character Narration Studio (Collapsible Panels, Voice Cards, Clean UX)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.core.models import (
    CharacterAssignment,
    DialogueBlock,
    EmotionPreset,
    GenerationRequest,
    GenerationResult,
    NarrationMode,
    RENDER_MODE_PRESETS,
    RenderMode,
    RenderStage,
    SUPPORTED_LANGUAGES,
    SentenceItem,
    SubtitleSegment,
    VoiceCharacterCard,
    VoiceProfile,
    VoiceSettings,
)
from app.services.audio_processor import AudioProcessor
from app.services.character_narration_service import (
    CharacterNarrationService,
    normalize_character_name,
)
from app.services.subtitle_service import SubtitleService
from app.services.text_processor import TextProcessor
from app.ui.app_context import AppContext
from app.ui.pages.voice_design_page import VoiceDesignPage
from app.ui.widgets.render_monitor import LiveRenderMonitor
from app.ui.widgets.waveform import AudioPlayerBar
from app.ui.widgets.workers import TaskWorker


class _CollapsibleSection(QWidget):
    """Clean accordion section for the collapsible Right Voice Settings Panel."""

    def __init__(self, title: str, expanded: bool = False, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._title = title
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        self.btn = QPushButton()
        self.btn.setObjectName("AccordionBtn")
        self.btn.setCheckable(True)
        self.btn.setChecked(expanded)
        self.btn.toggled.connect(self._on_toggled)
        root.addWidget(self.btn)

        self.content = QFrame()
        self.content.setVisible(expanded)
        self.body_layout = QVBoxLayout(self.content)
        self.body_layout.setContentsMargins(6, 4, 6, 6)
        self.body_layout.setSpacing(6)
        root.addWidget(self.content)

        self._update_title(expanded)

    def _update_title(self, expanded: bool) -> None:
        arrow = "▾" if expanded else "▸"
        self.btn.setText(f"{arrow}  {self._title}")

    def _on_toggled(self, checked: bool) -> None:
        self.content.setVisible(checked)
        self._update_title(checked)

    def set_expanded(self, expanded: bool) -> None:
        self.btn.setChecked(expanded)


class PronunciationDialog(QDialog):
    def __init__(self, ctx: AppContext, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.setWindowTitle("Pronunciation Dictionary")
        self.resize(540, 380)
        lay = QVBoxLayout(self)

        form = QHBoxLayout()
        self.cmb_lang = QComboBox()
        self.cmb_lang.addItems(["All"] + SUPPORTED_LANGUAGES)
        self.edt_term = QLineEdit()
        self.edt_term.setPlaceholderText("Word or term (e.g., VoxCPM)")
        self.edt_repl = QLineEdit()
        self.edt_repl.setPlaceholderText("Spoken replacement (e.g., Vox C P M)")
        btn_add = QPushButton("Add")
        btn_add.setObjectName("PrimaryButton")
        btn_add.clicked.connect(self._add)
        form.addWidget(self.cmb_lang)
        form.addWidget(self.edt_term)
        form.addWidget(self.edt_repl)
        form.addWidget(btn_add)
        lay.addLayout(form)

        self.tbl = QTableWidget(0, 3)
        self.tbl.setHorizontalHeaderLabels(["Language", "Term", "Replacement"])
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self.tbl)

        btn_del = QPushButton("Delete Selected")
        btn_del.clicked.connect(self._delete)
        lay.addWidget(btn_del)
        self._refresh()

    def _refresh(self) -> None:
        rows = self.ctx.db.list_pronunciations()
        self.tbl.setRowCount(len(rows))
        for r, item in enumerate(rows):
            it = QTableWidgetItem(item["language"])
            it.setData(Qt.ItemDataRole.UserRole, item["id"])
            self.tbl.setItem(r, 0, it)
            self.tbl.setItem(r, 1, QTableWidgetItem(item["term"]))
            self.tbl.setItem(r, 2, QTableWidgetItem(item["replacement"]))

    def _add(self) -> None:
        term = self.edt_term.text().strip()
        repl = self.edt_repl.text().strip()
        if term and repl:
            self.ctx.db.upsert_pronunciation(self.cmb_lang.currentText(), term, repl)
            self.edt_term.clear()
            self.edt_repl.clear()
            self._refresh()

    def _delete(self) -> None:
        row = self.tbl.currentRow()
        if row >= 0:
            entry_id = self.tbl.item(row, 0).data(Qt.ItemDataRole.UserRole)
            self.ctx.db.delete_pronunciation(int(entry_id))
            self._refresh()


class SpeakerDetectionReviewDialog(QDialog):
    """Explicit confirmation dialog for AI-detected dialogue speakers (NEVER auto-assigns random voices)."""

    def __init__(self, proposed_script: str, detected_chars: List[str], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Confirm Detected Dialogue Speakers")
        self.resize(680, 460)
        lay = QVBoxLayout(self)

        info = QLabel(
            f"<b>Detected {len(detected_chars)} character(s):</b> {', '.join(detected_chars)}<br>"
            "Review or edit the proposed <code>[CHARACTER]</code> tags below. "
            "Confirming switches to <b>Multi-Voice Mode</b> and leaves characters <b>Unassigned</b> "
            "for your manual voice selection (no random voices are assigned)."
        )
        info.setWordWrap(True)
        lay.addWidget(info)

        self.txt_review = QPlainTextEdit(proposed_script)
        lay.addWidget(self.txt_review, 1)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.button(QDialogButtonBox.StandardButton.Ok).setText("Apply to Script & Assign Voices")
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)


class TextToVoicePage(QWidget):
    """Clean, responsive 5-step AI Voice Production workspace (fits 1366x768, 1600x900, and 1920x1080 cleanly)."""

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.setAcceptDrops(True)
        self._stop_requested = False
        self._paused = False
        self._is_generating = False
        self._script_font_px = 14
        self._last_audio_path = ""
        self._last_subtitle_segments: List[SubtitleSegment] = []
        self._last_character_audio_files: Dict[str, str] = {}
        self._sentences: List[SentenceItem] = []
        self._dialogue_blocks: List[DialogueBlock] = []
        self._characters: Dict[str, CharacterAssignment] = {}
        self._narration_mode: str = NarrationMode.SINGLE_VOICE.value
        self._left_filter: str = "all"
        self._active_worker: Optional[TaskWorker] = None
        self._syncing_ui = False
        self._current_step = 1

        self._build_ui()
        self.refresh_voices()
        self._apply_mode_ui()
        self._set_active_step(1)

        self.ctx.voiceLibraryChanged.connect(self.refresh_voices)
        self.ctx.openVoiceInTTS.connect(self._on_external_voice_selected)
        self.ctx.uiLanguageChanged.connect(self._retranslate)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            fp = Path(url.toLocalFile())
            if fp.suffix.lower() in (".txt", ".md", ".docx", ".pdf", ".srt", ".vtt"):
                self._load_script_file(fp)
                break

    # =========================================================================
    # UI Construction (Clean 5-Step Workflow + Collapsible Side Panels)
    # =========================================================================

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # --- TOP 5-STEP WORKFLOW BAR + PANEL COLLAPSE TOGGLES ---
        step_bar = QFrame()
        step_bar.setObjectName("StepBar")
        sb_lay = QHBoxLayout(step_bar)
        sb_lay.setContentsMargins(8, 5, 8, 5)
        sb_lay.setSpacing(4)

        self.btn_toggle_left = QPushButton("◧ Voices")
        self.btn_toggle_left.setObjectName("CompactBtn")
        self.btn_toggle_left.setCheckable(True)
        self.btn_toggle_left.setChecked(True)
        self.btn_toggle_left.setToolTip("Show or hide the Voice Library panel for extra editing space")
        self.btn_toggle_left.toggled.connect(self._toggle_left_panel)
        sb_lay.addWidget(self.btn_toggle_left)

        sb_lay.addSpacing(6)
        self._step_buttons: List[QPushButton] = []
        step_specs = [
            (1, "1. Script", "Step 1 — Write or Import Script"),
            (2, "2. Voice", "Step 2 — Select & Preview Voice"),
            (3, "3. Settings", "Step 3 — Voice Configuration (Speed, Pitch, Emotion)"),
            (4, "4. Generate", "Step 4 — Generate Audio"),
            (5, "5. Export", "Step 5 — Listen & Export (MP3, WAV, SRT, VTT, TXT)"),
        ]
        for idx, label, tip in step_specs:
            btn = QPushButton(label)
            btn.setObjectName("StepPill")
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _=False, s=idx: self._jump_to_step(s))
            self._step_buttons.append(btn)
            sb_lay.addWidget(btn)
            if idx < 5:
                sep = QLabel("›")
                sep.setObjectName("MutedText")
                sb_lay.addWidget(sep)

        sb_lay.addStretch()

        self.lbl_title = QLabel(self.ctx.i18n.t("tts_title"))
        self.lbl_title.setVisible(False)  # Kept for i18n signal compatibility

        self.btn_toggle_right = QPushButton("Settings ◨")
        self.btn_toggle_right.setObjectName("CompactBtn")
        self.btn_toggle_right.setCheckable(True)
        self.btn_toggle_right.setChecked(True)
        self.btn_toggle_right.setToolTip("Show or hide the Voice Settings panel")
        self.btn_toggle_right.toggled.connect(self._toggle_right_panel)
        sb_lay.addWidget(self.btn_toggle_right)

        root.addWidget(step_bar)

        # --- MAIN 3-PANEL RESIZABLE SPLITTER ---
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(True)

        # =====================================================================
        # LEFT PANEL: Collapsible Voice Library (Clean Cards, Filters, Recent)
        # =====================================================================
        self.left_panel = QFrame()
        self.left_panel.setObjectName("Card")
        self.left_panel.setMinimumWidth(220)
        self.left_panel.setMaximumWidth(340)
        l_lay = QVBoxLayout(self.left_panel)
        l_lay.setContentsMargins(8, 8, 8, 8)
        l_lay.setSpacing(6)

        l_hdr = QHBoxLayout()
        lbl_l = QLabel("Voice Library")
        lbl_l.setObjectName("SectionTitle")
        btn_full_lib = QPushButton("Full Gallery ↗")
        btn_full_lib.setObjectName("CompactBtn")
        btn_full_lib.setToolTip("Open the full Voice Character Library & 4-Voice Comparison Studio")
        btn_full_lib.clicked.connect(lambda: self.ctx.navigateToPage.emit(2))
        l_hdr.addWidget(lbl_l)
        l_hdr.addStretch()
        l_hdr.addWidget(btn_full_lib)
        l_lay.addLayout(l_hdr)

        self.edt_voice_search = QLineEdit()
        self.edt_voice_search.setPlaceholderText("Search Khmer / English voices...")
        self.edt_voice_search.textChanged.connect(self._refresh_left_voice_cards)
        l_lay.addWidget(self.edt_voice_search)

        # Quick filter pills: All | Favs | Saved | Recent
        ltabs = QHBoxLayout()
        ltabs.setSpacing(3)
        self.btn_l_all = QPushButton("All")
        self.btn_l_favs = QPushButton("★")
        self.btn_l_favs.setToolTip("Favorite voices")
        self.btn_l_saved = QPushButton("Saved")
        self.btn_l_saved.setToolTip("My saved & cloned voice profiles")
        self.btn_l_recent = QPushButton("Recent")
        self.btn_l_recent.setToolTip("Recently used voices")
        for b, k in (
            (self.btn_l_all, "all"),
            (self.btn_l_favs, "favorites"),
            (self.btn_l_saved, "saved"),
            (self.btn_l_recent, "recent"),
        ):
            b.setObjectName("CompactBtn")
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, key=k: self._set_left_filter(key))
            ltabs.addWidget(b)
        self.btn_l_all.setChecked(True)
        l_lay.addLayout(ltabs)

        # Compact metadata filters: Language | Gender | Voice Type
        lflt = QHBoxLayout()
        lflt.setSpacing(4)
        self.cmb_l_lang = QComboBox()
        self.cmb_l_lang.addItems(["All", "Khmer", "English", "Chinese Mandarin"])
        self.cmb_l_lang.setToolTip("Filter by language")
        self.cmb_l_lang.currentTextChanged.connect(self._refresh_left_voice_cards)

        self.cmb_l_gender = QComboBox()
        self.cmb_l_gender.addItems(["All", "Male", "Female"])
        self.cmb_l_gender.setToolTip("Filter by gender")
        self.cmb_l_gender.currentTextChanged.connect(self._refresh_left_voice_cards)

        self.cmb_l_type = QComboBox()
        self.cmb_l_type.addItems(["All", "Voice Design", "Cloned Profile"])
        self.cmb_l_type.setToolTip("Filter by voice type")
        self.cmb_l_type.currentTextChanged.connect(self._refresh_left_voice_cards)

        for cmb in (self.cmb_l_lang, self.cmb_l_gender, self.cmb_l_type):
            cmb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cmb.setMinimumContentsLength(4)

        lflt.addWidget(self.cmb_l_lang, 1)
        lflt.addWidget(self.cmb_l_gender, 1)
        lflt.addWidget(self.cmb_l_type, 1)
        l_lay.addLayout(lflt)

        # Scrollable Voice Cards area
        self.voice_scroll = QScrollArea()
        self.voice_scroll.setWidgetResizable(True)
        self.voice_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.voice_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.voice_cards_host = QWidget()
        self.voice_cards_layout = QVBoxLayout(self.voice_cards_host)
        self.voice_cards_layout.setContentsMargins(0, 0, 2, 0)
        self.voice_cards_layout.setSpacing(6)
        self.voice_cards_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.voice_scroll.setWidget(self.voice_cards_host)
        l_lay.addWidget(self.voice_scroll, 1)

        self.chk_show_unavail = QCheckBox("Show uninstalled voices")
        self.chk_show_unavail.setChecked(False)
        self.chk_show_unavail.stateChanged.connect(self._refresh_left_voice_cards)
        l_lay.addWidget(self.chk_show_unavail)

        self.splitter.addWidget(self.left_panel)

        # =====================================================================
        # CENTER PANEL: Largest Area — Script Editor, Mode, Generate & Player
        # =====================================================================
        center_panel = QWidget()
        c_lay = QVBoxLayout(center_panel)
        c_lay.setContentsMargins(2, 0, 2, 0)
        c_lay.setSpacing(6)

        # Mode Switcher + Active Locked Voice Badge
        mode_bar = QFrame()
        mode_bar.setObjectName("Card")
        mb_lay = QHBoxLayout(mode_bar)
        mb_lay.setContentsMargins(10, 6, 10, 6)
        mb_lay.setSpacing(8)

        self.rb_single_voice = QRadioButton("Single Voice (Default)")
        self.rb_single_voice.setToolTip("One locked voice narrates every paragraph, sentence, and chunk consistently")
        self.rb_multi_voice = QRadioButton("Multi-Voice")
        self.rb_multi_voice.setToolTip("Assign a specific voice character to each speaker ([NARRATOR], [DARA], [FATHER], [MOTHER])")
        self.rb_single_voice.setChecked(True)
        self.mode_group = QButtonGroup(self)
        self.mode_group.addButton(self.rb_single_voice)
        self.mode_group.addButton(self.rb_multi_voice)
        self.rb_single_voice.toggled.connect(self._on_mode_toggled)

        self.lbl_mode_banner = QLabel("Locked Voice: --")
        self.lbl_mode_banner.setObjectName("Badge")

        mb_lay.addWidget(self.rb_single_voice)
        mb_lay.addWidget(self.rb_multi_voice)
        mb_lay.addStretch()
        mb_lay.addWidget(self.lbl_mode_banner)
        c_lay.addWidget(mode_bar)

        # Main Center Tabs (Script Editor | Segments & Regenerate | Voice Design Studio)
        self.main_tabs = QTabWidget()

        # --- Tab 1: Script Editor (+ Multi-Voice Assignment Table when Multi-Voice is active) ---
        script_tab = QWidget()
        st_lay = QVBoxLayout(script_tab)
        st_lay.setContentsMargins(6, 6, 6, 6)
        st_lay.setSpacing(6)

        # Clean Script Editor Toolbar (Import | Paste | Clear | Undo | Redo | Zoom A- / A+)
        ed_bar = QHBoxLayout()
        ed_bar.setSpacing(4)
        btn_import = QPushButton("Import Script")
        btn_import.setObjectName("CompactBtn")
        btn_import.setToolTip("Import TXT, DOCX, PDF, SRT, or VTT script")
        btn_import.clicked.connect(self._import_file)

        btn_paste = QPushButton("Paste")
        btn_paste.setObjectName("CompactBtn")
        btn_paste.setToolTip("Paste text from clipboard")
        btn_paste.clicked.connect(self._paste_script)

        btn_clear = QPushButton("Clear")
        btn_clear.setObjectName("CompactBtn")
        btn_clear.setToolTip("Clear script editor")
        btn_clear.clicked.connect(self._clear_script)

        btn_undo = QPushButton("↶ Undo")
        btn_undo.setObjectName("CompactBtn")
        btn_redo = QPushButton("↷ Redo")
        btn_redo.setObjectName("CompactBtn")

        btn_zoom_out = QPushButton("A-")
        btn_zoom_out.setObjectName("CompactBtn")
        btn_zoom_out.setFixedWidth(30)
        btn_zoom_out.setToolTip("Decrease editor font size")
        btn_zoom_in = QPushButton("A+")
        btn_zoom_in.setObjectName("CompactBtn")
        btn_zoom_in.setFixedWidth(30)
        btn_zoom_in.setToolTip("Increase editor font size")
        btn_zoom_out.clicked.connect(lambda: self._adjust_editor_zoom(-1))
        btn_zoom_in.clicked.connect(lambda: self._adjust_editor_zoom(1))

        ed_bar.addWidget(btn_import)
        ed_bar.addWidget(btn_paste)
        ed_bar.addWidget(btn_clear)
        ed_bar.addSpacing(4)
        ed_bar.addWidget(btn_undo)
        ed_bar.addWidget(btn_redo)
        ed_bar.addStretch()
        ed_bar.addWidget(btn_zoom_out)
        ed_bar.addWidget(btn_zoom_in)
        st_lay.addLayout(ed_bar)

        # Multi-Voice helper strip (hidden in Single Voice mode!)
        self.multi_toolbar = QWidget()
        mt_lay = QHBoxLayout(self.multi_toolbar)
        mt_lay.setContentsMargins(0, 0, 0, 0)
        mt_lay.setSpacing(4)
        btn_ins_char = QPushButton("+ Character Tag")
        btn_parse_chars = QPushButton("Sync Characters")
        btn_ai_detect = QPushButton("AI Detect Speakers")
        btn_sample_multi = QPushButton("Khmer Example")
        for b in (btn_ins_char, btn_parse_chars, btn_ai_detect, btn_sample_multi):
            b.setObjectName("CompactBtn")
        btn_ins_char.clicked.connect(self._insert_character_tag)
        btn_parse_chars.clicked.connect(self._sync_characters_from_script)
        btn_ai_detect.clicked.connect(self._detect_speakers_with_confirmation)
        btn_sample_multi.clicked.connect(self._load_khmer_dialogue_example)
        mt_lay.addWidget(btn_ins_char)
        mt_lay.addWidget(btn_parse_chars)
        mt_lay.addWidget(btn_ai_detect)
        mt_lay.addWidget(btn_sample_multi)
        mt_lay.addStretch()
        st_lay.addWidget(self.multi_toolbar)

        # Large Comfortable Script Editor
        self.txt_input = QPlainTextEdit()
        self.txt_input.setObjectName("ScriptEditor")
        self.txt_input.setPlaceholderText(
            "Write, paste, or drop your Khmer or English script here...\n\n"
            "• Single Voice Mode (default): Your selected voice narrates every paragraph consistently.\n"
            "• Multi-Voice Mode: Tag dialogue with [NARRATOR], [DARA], [FATHER], [MOTHER]."
        )
        self.txt_input.textChanged.connect(self._on_text_changed)
        btn_undo.clicked.connect(self.txt_input.undo)
        btn_redo.clicked.connect(self.txt_input.redo)
        st_lay.addWidget(self.txt_input, 4)

        # Compact Script Metadata Footer
        meta_row = QHBoxLayout()
        self.lbl_stats = QLabel("0 words · 0 chars · 0 paragraphs")
        self.lbl_stats.setObjectName("MutedText")
        self.chk_auto_lang = QCheckBox("Auto-detect language")
        self.chk_auto_lang.setChecked(True)
        self.lbl_detected = QLabel("Detected: --")
        self.lbl_detected.setObjectName("Badge")
        meta_row.addWidget(self.lbl_stats)
        meta_row.addStretch()
        meta_row.addWidget(self.chk_auto_lang)
        meta_row.addWidget(self.lbl_detected)
        st_lay.addLayout(meta_row)

        # Simple Multi-Voice Character Assignment Table (hidden in Single Voice mode!)
        self.char_panel = QFrame()
        self.char_panel.setObjectName("Card")
        cp_lay = QVBoxLayout(self.char_panel)
        cp_lay.setContentsMargins(8, 6, 8, 6)
        cp_lay.setSpacing(4)

        cp_hdr = QHBoxLayout()
        lbl_ct = QLabel("Character Settings (Multi-Voice Cast)")
        lbl_ct.setObjectName("SectionTitle")
        btn_add_c = QPushButton("+ Add Character")
        btn_add_c.setObjectName("CompactBtn")
        btn_rem_c = QPushButton("Remove")
        btn_rem_c.setObjectName("CompactBtn")
        btn_add_c.clicked.connect(self._add_character_manual)
        btn_rem_c.clicked.connect(self._remove_selected_character)
        cp_hdr.addWidget(lbl_ct)
        cp_hdr.addStretch()
        cp_hdr.addWidget(btn_add_c)
        cp_hdr.addWidget(btn_rem_c)
        cp_lay.addLayout(cp_hdr)

        self.tbl_characters = QTableWidget(0, 4)
        self.tbl_characters.setHorizontalHeaderLabels(["Character", "Assigned Voice", "Preview", "Change Voice"])
        self.tbl_characters.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_characters.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_characters.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_characters.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.tbl_characters.setMinimumHeight(110)
        self.tbl_characters.setMaximumHeight(175)
        cp_lay.addWidget(self.tbl_characters)
        st_lay.addWidget(self.char_panel, 2)

        self.main_tabs.addTab(script_tab, "Script Editor")

        # --- Tab 2: Dialogue Segments & Selective Regeneration ---
        seg_tab = QWidget()
        sg_lay = QVBoxLayout(seg_tab)
        sg_lay.setContentsMargins(6, 6, 6, 6)
        sg_top = QHBoxLayout()
        btn_sync_s = QPushButton("Parse Segments")
        btn_regen_s = QPushButton("Regenerate Selected")
        btn_regen_s.setObjectName("PrimaryButton")
        btn_play_s = QPushButton("Play Selected")
        btn_comb_s = QPushButton("Combine All")
        for b in (btn_sync_s, btn_play_s, btn_comb_s):
            b.setObjectName("CompactBtn")
        btn_sync_s.clicked.connect(self._sync_sentences_from_script)
        btn_regen_s.clicked.connect(self._regenerate_selected_sentence)
        btn_play_s.clicked.connect(self._play_selected_sentence)
        btn_comb_s.clicked.connect(self._combine_sentences)
        sg_top.addWidget(btn_sync_s)
        sg_top.addWidget(btn_regen_s)
        sg_top.addWidget(btn_play_s)
        sg_top.addWidget(btn_comb_s)
        sg_top.addStretch()
        sg_lay.addLayout(sg_top)

        self.tbl_sentences = QTableWidget(0, 6)
        self.tbl_sentences.setHorizontalHeaderLabels(["#", "Speaker", "Assigned Voice", "Text (Editable)", "Duration", "Status"])
        self.tbl_sentences.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_sentences.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_sentences.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_sentences.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.tbl_sentences.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_sentences.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_sentences.itemChanged.connect(self._on_sentence_edited)
        sg_lay.addWidget(self.tbl_sentences, 1)
        self.main_tabs.addTab(seg_tab, "Segments & Regenerate")

        # --- Tab 3: Voice Design Studio (100% preserved, wrapped in scroll area for 1366x768 fit!) ---
        self.voice_design_tab = VoiceDesignPage(self.ctx)
        vd_scroll = QScrollArea()
        vd_scroll.setWidgetResizable(True)
        vd_scroll.setFrameShape(QFrame.Shape.NoFrame)
        vd_scroll.setWidget(self.voice_design_tab)
        self.main_tabs.addTab(vd_scroll, "Voice Design Studio")

        c_lay.addWidget(self.main_tabs, 1)

        # --- CLEAN GENERATION & EXPORT BAR (Zero overcrowding on 1366x768!) ---
        act_bar = QFrame()
        act_bar.setObjectName("Card")
        ab_lay = QHBoxLayout(act_bar)
        ab_lay.setContentsMargins(8, 6, 8, 6)
        ab_lay.setSpacing(6)

        self.btn_gen_all = QPushButton("▶  Generate Audio")
        self.btn_gen_all.setObjectName("PrimaryButton")
        self.btn_gen_all.setToolTip("Generate complete narration audio for the entire script")
        self.btn_gen_all.clicked.connect(lambda: self._start_generation())

        # Partial generation dropdown menu (Paragraph / Sentence / First Sentence Preview)
        self.btn_gen_part = QPushButton("Generate Part ▾")
        self.btn_gen_part.setToolTip("Generate only the selected paragraph, selected sentence, or a quick preview")
        part_menu = QMenu(self)
        part_menu.addAction("Generate Selected Paragraph", lambda: self._start_generation(paragraph_only=True))
        part_menu.addAction("Generate Selected Sentence / Selection", lambda: self._start_generation(selected_only=True))
        part_menu.addAction("Preview First Sentence", lambda: self._start_generation(preview_only=True))
        self.btn_gen_part.setMenu(part_menu)

        self.btn_pause = QPushButton("Pause")
        self.btn_pause.setObjectName("CompactBtn")
        self.btn_pause.clicked.connect(self._toggle_pause)

        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setObjectName("DangerButton")
        self.btn_stop.clicked.connect(self._request_stop)

        # Clean Export Audio dropdown menu (MP3 / WAV / SRT / VTT / TXT / Complete Bundle / Send to Studio)
        self.btn_export = QPushButton("Export Audio ▾")
        self.btn_export.setObjectName("AccentButton")
        self.btn_export.setToolTip("Export narration as MP3, WAV, SRT, VTT, TXT, or complete project bundle")
        exp_menu = QMenu(self)
        exp_menu.addAction("Export MP3 Audio...", lambda: self._quick_export_format("mp3"))
        exp_menu.addAction("Export WAV Audio...", lambda: self._quick_export_format("wav"))
        exp_menu.addSeparator()
        exp_menu.addAction("Export SRT Subtitles...", lambda: self._quick_export_subtitle("srt"))
        exp_menu.addAction("Export VTT Subtitles...", lambda: self._quick_export_subtitle("vtt"))
        exp_menu.addAction("Export TXT Script...", self._quick_export_txt)
        exp_menu.addSeparator()
        exp_menu.addAction("Export Complete Project Bundle...", self._export_narration_bundle)
        exp_menu.addSeparator()
        exp_menu.addAction("Open in Subtitle Studio →", self._send_to_subtitles)
        exp_menu.addAction("Open in Audio Editor →", self._send_to_editor)
        self.btn_export.setMenu(exp_menu)

        ab_lay.addWidget(self.btn_gen_all, 2)
        ab_lay.addWidget(self.btn_gen_part)
        ab_lay.addWidget(self.btn_pause)
        ab_lay.addWidget(self.btn_stop)
        ab_lay.addStretch()
        ab_lay.addWidget(self.btn_export)
        c_lay.addWidget(act_bar)

        # --- COMPACT GENERATION PROGRESS PANEL ---
        self.render_monitor = LiveRenderMonitor(self.ctx, self)
        c_lay.addWidget(self.render_monitor)

        # --- COMPACT AUDIO PLAYER WITH COLLAPSIBLE WAVEFORM ---
        player_card = QFrame()
        player_card.setObjectName("Card")
        p_lay = QVBoxLayout(player_card)
        p_lay.setContentsMargins(8, 5, 8, 5)
        self.player = AudioPlayerBar()
        p_lay.addWidget(self.player)
        c_lay.addWidget(player_card)

        self.splitter.addWidget(center_panel)

        # =====================================================================
        # RIGHT PANEL: Collapsible Accordion Voice Settings (Zero Clipping!)
        # =====================================================================
        self.right_panel = QScrollArea()
        self.right_panel.setWidgetResizable(True)
        self.right_panel.setFrameShape(QFrame.Shape.NoFrame)
        self.right_panel.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.right_panel.setMinimumWidth(240)
        self.right_panel.setMaximumWidth(330)

        right_card = QFrame()
        right_card.setObjectName("Card")
        r_lay = QVBoxLayout(right_card)
        r_lay.setContentsMargins(8, 8, 8, 8)
        r_lay.setSpacing(6)

        lbl_r = QLabel("Voice Settings")
        lbl_r.setObjectName("SectionTitle")
        r_lay.addWidget(lbl_r)

        # Section 1: Selected Voice (OPEN by default)
        self.sec_voice = _CollapsibleSection("Selected Voice", expanded=True)
        self.lbl_sel_voice_info = QLabel("No voice selected")
        self.lbl_sel_voice_info.setWordWrap(True)
        self.lbl_sel_voice_info.setObjectName("MutedText")
        self.cmb_voice = QComboBox()
        self.cmb_voice.setToolTip("Active locked voice character")
        self.cmb_voice.currentIndexChanged.connect(self._on_main_voice_changed)

        self.edt_quick_preview = QLineEdit()
        self.edt_quick_preview.setPlaceholderText("Custom preview text (optional)...")

        prev_row = QHBoxLayout()
        prev_row.setSpacing(4)
        btn_prev_voice = QPushButton("▶ Preview Voice")
        btn_prev_voice.setObjectName("PrimaryButton")
        btn_prev_voice.clicked.connect(lambda: self._audition_current_combo_voice())
        btn_cmp_voices = QPushButton("Compare")
        btn_cmp_voices.setObjectName("CompactBtn")
        btn_cmp_voices.setToolTip("Open 4-Voice Side-by-Side Comparison Studio")
        btn_cmp_voices.clicked.connect(lambda: self.ctx.navigateToPage.emit(2))
        prev_row.addWidget(btn_prev_voice, 1)
        prev_row.addWidget(btn_cmp_voices)

        self.sec_voice.body_layout.addWidget(self.lbl_sel_voice_info)
        self.sec_voice.body_layout.addWidget(self.cmb_voice)
        self.sec_voice.body_layout.addWidget(self.edt_quick_preview)
        self.sec_voice.body_layout.addLayout(prev_row)
        r_lay.addWidget(self.sec_voice)

        # Section 2: Language (OPEN by default)
        self.sec_lang = _CollapsibleSection("Language", expanded=True)
        self.cmb_language = QComboBox()
        self.cmb_language.addItems(SUPPORTED_LANGUAGES)
        self.cmb_language.setCurrentText(self.ctx.settings.default_language)
        self.cmb_language.currentTextChanged.connect(lambda _t: self._set_active_step(3))
        self.sec_lang.body_layout.addWidget(self.cmb_language)
        r_lay.addWidget(self.sec_lang)

        # Section 3: Speed & Pitch (OPEN by default — essential controls)
        self.sec_sp = _CollapsibleSection("Speed & Pitch", expanded=True)
        sp_form = QFormLayout()
        sp_form.setSpacing(5)
        self.spn_speed = QDoubleSpinBox()
        self.spn_speed.setRange(0.50, 1.80)
        self.spn_speed.setSingleStep(0.05)
        self.spn_speed.setValue(1.00)
        self.spn_speed.setSuffix("x")
        self.spn_speed.valueChanged.connect(lambda _v: self._set_active_step(3))

        self.spn_pitch = QDoubleSpinBox()
        self.spn_pitch.setRange(-6.0, 6.0)
        self.spn_pitch.setSingleStep(0.5)
        self.spn_pitch.setValue(0.0)
        self.spn_pitch.setSuffix(" st")
        self.spn_pitch.valueChanged.connect(lambda _v: self._set_active_step(3))

        self.spn_volume = QDoubleSpinBox()
        self.spn_volume.setRange(0.2, 2.0)
        self.spn_volume.setSingleStep(0.1)
        self.spn_volume.setValue(1.0)
        self.spn_volume.setSuffix("x")

        sp_form.addRow("Speed:", self.spn_speed)
        sp_form.addRow("Pitch:", self.spn_pitch)
        sp_form.addRow("Volume:", self.spn_volume)
        self.sec_sp.body_layout.addLayout(sp_form)
        r_lay.addWidget(self.sec_sp)

        # Section 4: Emotion & Voice Style (COLLAPSED by default)
        self.sec_emo = _CollapsibleSection("Emotion & Voice Style", expanded=False)
        emo_form = QFormLayout()
        emo_form.setSpacing(5)
        self.cmb_emotion = QComboBox()
        self.cmb_emotion.addItems([e.value for e in EmotionPreset])
        self.edt_style = QLineEdit("Natural")
        self.edt_accent = QLineEdit()
        self.edt_accent.setPlaceholderText("Optional accent (e.g. Phnom Penh)")
        emo_form.addRow("Emotion:", self.cmb_emotion)
        emo_form.addRow("Style:", self.edt_style)
        emo_form.addRow("Accent:", self.edt_accent)
        self.sec_emo.body_layout.addLayout(emo_form)
        r_lay.addWidget(self.sec_emo)

        # Section 5: Pronunciation (COLLAPSED by default)
        self.sec_pron = _CollapsibleSection("Pronunciation", expanded=False)
        btn_dict = QPushButton("Pronunciation Dictionary...")
        btn_dict.setObjectName("CompactBtn")
        btn_dict.clicked.connect(lambda: PronunciationDialog(self.ctx, self).exec())
        btn_pause_tag = QPushButton("+ Insert Pause Tag [500ms]")
        btn_pause_tag.setObjectName("CompactBtn")
        btn_pause_tag.clicked.connect(lambda: self.txt_input.insertPlainText(" [pause:500ms] "))
        self.sec_pron.body_layout.addWidget(btn_dict)
        self.sec_pron.body_layout.addWidget(btn_pause_tag)
        r_lay.addWidget(self.sec_pron)

        # Section 6: Export Preferences (COLLAPSED by default)
        self.sec_exp = _CollapsibleSection("Export Preferences", expanded=False)
        exp_form = QFormLayout()
        self.cmb_export_fmt = QComboBox()
        self.cmb_export_fmt.addItems(["wav", "mp3", "flac", "ogg", "m4a"])
        self.cmb_export_fmt.setCurrentText(self.ctx.settings.default_audio_format or "wav")
        exp_form.addRow("Format:", self.cmb_export_fmt)
        self.sec_exp.body_layout.addLayout(exp_form)

        self.chk_exp_srt = QCheckBox("Include SRT Subtitles")
        self.chk_exp_srt.setChecked(True)
        self.chk_exp_vtt = QCheckBox("Include VTT Subtitles")
        self.chk_exp_vtt.setChecked(True)
        self.chk_exp_txt = QCheckBox("Include TXT Script")
        self.chk_exp_txt.setChecked(True)
        self.chk_exp_per_char = QCheckBox("Separate Per-Character Audio")
        self.chk_exp_per_char.setChecked(True)
        for ck in (self.chk_exp_srt, self.chk_exp_vtt, self.chk_exp_txt, self.chk_exp_per_char):
            self.sec_exp.body_layout.addWidget(ck)
        btn_bundle = QPushButton("Export Complete Bundle...")
        btn_bundle.setObjectName("CompactBtn")
        btn_bundle.clicked.connect(self._export_narration_bundle)
        self.sec_exp.body_layout.addWidget(btn_bundle)
        r_lay.addWidget(self.sec_exp)

        # Section 7: Advanced Engine Settings (COLLAPSED by default)
        self.sec_adv = _CollapsibleSection("Advanced Settings", expanded=False)
        self.adv_panel = self.sec_adv.content  # Exposed for tests & toggle checks
        adv_form = QFormLayout()
        adv_form.setSpacing(5)

        self.cmb_engine = QComboBox()
        for eng in self.ctx.model_manager.list_engines():
            self.cmb_engine.addItem(eng.capabilities.display_name, eng.engine_id)
        idx_def = self.cmb_engine.findData(self.ctx.settings.default_engine)
        if idx_def >= 0:
            self.cmb_engine.setCurrentIndex(idx_def)
        self.cmb_engine.currentIndexChanged.connect(self.refresh_voices)

        self.cmb_render_mode = QComboBox()
        for mk, mp in RENDER_MODE_PRESETS.items():
            self.cmb_render_mode.addItem(mp["label"], mk)
        idx_rm = self.cmb_render_mode.findData(self.ctx.settings.render_mode)
        if idx_rm >= 0:
            self.cmb_render_mode.setCurrentIndex(idx_rm)
        self.cmb_render_mode.currentIndexChanged.connect(self._on_render_mode_changed)

        self.spn_chunk_chars = QSpinBox()
        self.spn_chunk_chars.setRange(150, 900)
        self.spn_chunk_chars.setSingleStep(20)
        self.spn_chunk_chars.setValue(int(self.ctx.settings.max_chunk_chars))
        self.spn_chunk_chars.setSuffix(" chars")

        self.spn_pause = QSpinBox()
        self.spn_pause.setRange(0, 2000)
        self.spn_pause.setValue(180)
        self.spn_pause.setSuffix(" ms")

        self.spn_crossfade = QSpinBox()
        self.spn_crossfade.setRange(0, 150)
        self.spn_crossfade.setValue(25)
        self.spn_crossfade.setSuffix(" ms")

        adv_form.addRow("AI Engine:", self.cmb_engine)
        adv_form.addRow("Quality Mode:", self.cmb_render_mode)
        adv_form.addRow("Chunk Size:", self.spn_chunk_chars)
        adv_form.addRow("Para. Pause:", self.spn_pause)
        adv_form.addRow("Crossfade:", self.spn_crossfade)
        self.sec_adv.body_layout.addLayout(adv_form)
        r_lay.addWidget(self.sec_adv)

        r_lay.addStretch()
        self.right_panel.setWidget(right_card)
        self.splitter.addWidget(self.right_panel)

        # Give the Center Script Editor generous dominant width across all resolutions!
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        self.splitter.setSizes([255, 680, 265])

        root.addWidget(self.splitter, 1)

    # =========================================================================
    # Step Indicator & Collapsible Panels
    # =========================================================================

    def _set_active_step(self, step: int) -> None:
        self._current_step = max(1, min(5, int(step)))
        for idx, btn in enumerate(self._step_buttons, start=1):
            btn.setProperty("active", idx == self._current_step)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _jump_to_step(self, step: int) -> None:
        self._set_active_step(step)
        if step == 1:
            self.main_tabs.setCurrentIndex(0)
            self.txt_input.setFocus()
        elif step == 2:
            if not self.btn_toggle_left.isChecked():
                self.btn_toggle_left.setChecked(True)
            self.edt_voice_search.setFocus()
        elif step == 3:
            if not self.btn_toggle_right.isChecked():
                self.btn_toggle_right.setChecked(True)
            self.sec_sp.set_expanded(True)
            self.sec_emo.set_expanded(True)
        elif step == 4:
            self.btn_gen_all.setFocus()
        elif step == 5:
            self.player.btn_play.setFocus()

    def _toggle_left_panel(self, visible: bool) -> None:
        self.left_panel.setVisible(visible)

    def _toggle_right_panel(self, visible: bool) -> None:
        self.right_panel.setVisible(visible)

    def _retranslate(self, _lang: str) -> None:
        self.lbl_title.setText(self.ctx.i18n.t("tts_title"))

    # =========================================================================
    # Script Editor Helpers (Paste, Clear, Zoom)
    # =========================================================================

    def _paste_script(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            txt = cb.text()
            if txt:
                self.txt_input.insertPlainText(txt)
                self._set_active_step(1)

    def _clear_script(self) -> None:
        if not self.txt_input.toPlainText().strip():
            return
        if QMessageBox.question(self, "Clear Script", "Clear all text in the script editor?") == QMessageBox.StandardButton.Yes:
            self.txt_input.clear()

    def _adjust_editor_zoom(self, delta: int) -> None:
        self._script_font_px = max(11, min(24, self._script_font_px + delta))
        self.txt_input.setStyleSheet(f"font-size: {self._script_font_px}px;")

    # =========================================================================
    # Project Persistence (Section 9)
    # =========================================================================

    def get_project_state(self) -> dict:
        vdata = self.cmb_voice.currentData()
        src_type = vdata[0] if isinstance(vdata, tuple) and len(vdata) >= 2 else "preset"
        vid = vdata[1] if isinstance(vdata, tuple) and len(vdata) >= 2 else ""
        eid = self.cmb_engine.currentData() or ""
        try:
            model_ver = self.ctx.model_manager.get_engine(eid).capabilities.version
        except Exception:
            model_ver = ""
        return {
            "narration_mode": self._narration_mode,
            "script": self.txt_input.toPlainText(),
            "engine_id": eid,
            "model_version": model_ver,
            "selected_voice_id": vid,
            "selected_voice_source": src_type,
            "selected_voice_name": self.cmb_voice.currentText(),
            "language": self.cmb_language.currentText(),
            "emotion": self.cmb_emotion.currentText(),
            "speaking_style": self.edt_style.text().strip(),
            "accent": self.edt_accent.text().strip(),
            "speed": self.spn_speed.value(),
            "pitch": self.spn_pitch.value(),
            "volume": self.spn_volume.value(),
            "pause_ms": self.spn_pause.value(),
            "crossfade_ms": self.spn_crossfade.value(),
            "render_mode": self.cmb_render_mode.currentData(),
            "max_chunk_chars": self.spn_chunk_chars.value(),
            "export_format": self.cmb_export_fmt.currentText(),
            "last_audio_path": self._last_audio_path,
            "characters": [c.to_dict() for c in self._characters.values()],
            "dialogue_blocks": [b.to_dict() for b in self._dialogue_blocks],
            "sentences": [s.to_dict() for s in self._sentences],
            "character_audio_files": dict(self._last_character_audio_files),
        }

    def restore_project_state(self, state: dict) -> None:
        if not state:
            return
        self._syncing_ui = True
        try:
            if state.get("engine_id"):
                idx = self.cmb_engine.findData(state["engine_id"])
                if idx >= 0:
                    self.cmb_engine.setCurrentIndex(idx)
            self.refresh_voices()

            if state.get("selected_voice_id"):
                target_id = state["selected_voice_id"]
                target_src = state.get("selected_voice_source", "")
                for i in range(self.cmb_voice.count()):
                    d = self.cmb_voice.itemData(i)
                    if isinstance(d, tuple) and d[1] == target_id and (not target_src or d[0] == target_src):
                        self.cmb_voice.setCurrentIndex(i)
                        break

            if state.get("language"):
                idx = self.cmb_language.findText(state["language"])
                if idx >= 0:
                    self.cmb_language.setCurrentIndex(idx)
            if state.get("emotion"):
                idx = self.cmb_emotion.findText(state["emotion"])
                if idx >= 0:
                    self.cmb_emotion.setCurrentIndex(idx)
            if "speaking_style" in state:
                self.edt_style.setText(str(state["speaking_style"] or "Natural"))
            if "accent" in state:
                self.edt_accent.setText(str(state["accent"] or ""))
            if "speed" in state:
                self.spn_speed.setValue(float(state["speed"]))
            if "pitch" in state:
                self.spn_pitch.setValue(float(state["pitch"]))
            if "volume" in state:
                self.spn_volume.setValue(float(state["volume"]))
            if "pause_ms" in state:
                self.spn_pause.setValue(int(state["pause_ms"]))
            if "crossfade_ms" in state:
                self.spn_crossfade.setValue(int(state["crossfade_ms"]))
            if state.get("render_mode"):
                idx = self.cmb_render_mode.findData(state["render_mode"])
                if idx >= 0:
                    self.cmb_render_mode.setCurrentIndex(idx)
            if "max_chunk_chars" in state:
                self.spn_chunk_chars.setValue(int(state["max_chunk_chars"]))
            if state.get("export_format"):
                idx = self.cmb_export_fmt.findText(str(state["export_format"]))
                if idx >= 0:
                    self.cmb_export_fmt.setCurrentIndex(idx)

            mode = state.get("narration_mode") or NarrationMode.SINGLE_VOICE.value
            self._narration_mode = mode
            self.rb_multi_voice.setChecked(mode == NarrationMode.MULTI_VOICE.value)
            self.rb_single_voice.setChecked(mode != NarrationMode.MULTI_VOICE.value)

            self._characters.clear()
            if isinstance(state.get("characters"), list):
                for item in state["characters"]:
                    if isinstance(item, dict):
                        ca = CharacterAssignment.from_dict(item)
                        self._characters[normalize_character_name(ca.character_name)] = ca

            if "script" in state:
                self.txt_input.setPlainText(str(state["script"]))

            if isinstance(state.get("dialogue_blocks"), list):
                self._dialogue_blocks = [DialogueBlock.from_dict(b) for b in state["dialogue_blocks"] if isinstance(b, dict)]
            if isinstance(state.get("sentences"), list):
                self._sentences = [SentenceItem.from_dict(s) for s in state["sentences"] if isinstance(s, dict)]
            if isinstance(state.get("character_audio_files"), dict):
                self._last_character_audio_files = dict(state["character_audio_files"])

            if state.get("last_audio_path") and Path(state["last_audio_path"]).exists():
                self._last_audio_path = state["last_audio_path"]
                self.player.load(self._last_audio_path)
        finally:
            self._syncing_ui = False

        self._apply_mode_ui()
        self._refresh_left_voice_cards()
        self._refresh_character_table()
        self._refresh_sentence_table()

    # =========================================================================
    # Single Voice & Multi-Voice Mode Management
    # =========================================================================

    def set_narration_mode(self, mode: str) -> None:
        self._narration_mode = (
            NarrationMode.MULTI_VOICE.value
            if mode == NarrationMode.MULTI_VOICE.value
            else NarrationMode.SINGLE_VOICE.value
        )
        self.rb_multi_voice.setChecked(self._narration_mode == NarrationMode.MULTI_VOICE.value)
        self.rb_single_voice.setChecked(self._narration_mode == NarrationMode.SINGLE_VOICE.value)
        self._apply_mode_ui()

    def _on_mode_toggled(self) -> None:
        if self._syncing_ui:
            return
        self._narration_mode = (
            NarrationMode.MULTI_VOICE.value if self.rb_multi_voice.isChecked() else NarrationMode.SINGLE_VOICE.value
        )
        self._apply_mode_ui()
        if self._narration_mode == NarrationMode.MULTI_VOICE.value:
            self._sync_characters_from_script(silent=True)

    def _apply_mode_ui(self) -> None:
        is_multi = self._narration_mode == NarrationMode.MULTI_VOICE.value
        self.multi_toolbar.setVisible(is_multi)
        self.char_panel.setVisible(is_multi)
        _, vid, stype, vname = self._resolve_single_voice()
        clean_vname = vname.replace("★ ", "").replace("[Character] ", "").replace("[My Profile] ", "")
        if is_multi:
            unassigned = [c.character_name for c in self._characters.values() if not c.is_assigned]
            if unassigned:
                self.lbl_mode_banner.setText(f"Multi-Voice · ⚠ {len(unassigned)} unassigned")
            else:
                self.lbl_mode_banner.setText(f"Multi-Voice · {len(self._characters)} character(s)")
        else:
            self.lbl_mode_banner.setText(f"Locked Voice: {clean_vname}")
        self.lbl_sel_voice_info.setText(f"<b>{clean_vname}</b><br>ID: <code>{vid or '--'}</code> ({stype})")

    # =========================================================================
    # Left Panel Voice Cards + Filters + Recent
    # =========================================================================

    def _set_left_filter(self, key: str) -> None:
        self._left_filter = key
        for b, k in (
            (self.btn_l_all, "all"),
            (self.btn_l_favs, "favorites"),
            (self.btn_l_saved, "saved"),
            (self.btn_l_recent, "recent"),
        ):
            b.setChecked(k == key)
        self._refresh_left_voice_cards()

    def refresh_voices(self) -> None:
        prev_data = self.cmb_voice.currentData()
        self.cmb_voice.blockSignals(True)
        self.cmb_voice.clear()
        engine_id = self.cmb_engine.currentData()
        eng = self.ctx.model_manager.get_engine(engine_id)

        saved = self.ctx.voice_library.list_voices(engine_id=engine_id)
        for v in saved:
            fav = "★ " if v.is_favorite else ""
            self.cmb_voice.addItem(f"{fav}[My Profile] {v.name} ({v.language})", ("saved", v.voice_id))

        for pv in eng.get_preset_voices():
            fav = "★ " if self.ctx.voice_preview.is_preset_favorite(engine_id, pv["id"]) else ""
            self.cmb_voice.addItem(f"{fav}{pv['name']}", ("preset", pv["id"]))

        if self.cmb_voice.count() == 0:
            self.cmb_voice.addItem("Default Engine Voice", ("preset", "default"))

        if prev_data is not None:
            for i in range(self.cmb_voice.count()):
                if self.cmb_voice.itemData(i) == prev_data:
                    self.cmb_voice.setCurrentIndex(i)
                    break

        self.cmb_voice.blockSignals(False)
        self._refresh_left_voice_cards()
        self._refresh_character_table()
        self._apply_mode_ui()

    def _refresh_left_voice_cards(self) -> None:
        if self._left_filter == "recent":
            cards = self.ctx.voice_preview.list_recent_voices()
        else:
            cards = self.ctx.voice_preview.list_catalog_voices(
                search=self.edt_voice_search.text().strip(),
                language=self.cmb_l_lang.currentText(),
                gender=self.cmb_l_gender.currentText(),
                voice_type=self.cmb_l_type.currentText(),
                favorites_only=(self._left_filter == "favorites"),
                source_filter="saved" if self._left_filter == "saved" else "all",
                available_only=not self.chk_show_unavail.isChecked(),
            )

        _, active_vid, _, _ = self._resolve_single_voice()

        while self.voice_cards_layout.count():
            it = self.voice_cards_layout.takeAt(0)
            if it.widget() is not None:
                it.widget().deleteLater()

        if not cards:
            empty = QLabel("No matching voices.\nTry clearing filters or install a model.")
            empty.setObjectName("MutedText")
            empty.setWordWrap(True)
            self.voice_cards_layout.addWidget(empty)
            return

        for card in cards[:40]:
            w = self._build_compact_voice_card(card, is_selected=(card.voice_id == active_vid))
            self.voice_cards_layout.addWidget(w)

    def _build_compact_voice_card(self, card: VoiceCharacterCard, is_selected: bool) -> QFrame:
        frame = QFrame()
        frame.setObjectName("VoiceCardSelected" if is_selected else "VoiceCard")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(3)

        top = QHBoxLayout()
        top.setSpacing(4)
        lbl_name = QLabel(card.name)
        lbl_name.setObjectName("SectionTitle")
        lbl_name.setWordWrap(True)
        btn_fav = QPushButton("★" if card.is_favorite else "☆")
        btn_fav.setObjectName("CompactBtn")
        btn_fav.setFixedSize(26, 24)
        btn_fav.setToolTip("Toggle Favorite")
        btn_fav.clicked.connect(lambda _=False, c=card: self._toggle_card_fav(c))
        top.addWidget(lbl_name, 1)
        top.addWidget(btn_fav)
        lay.addLayout(top)

        meta = QLabel(f"{card.language} · {card.gender} · {card.engine_name}")
        meta.setObjectName("MutedText")
        lay.addWidget(meta)

        short_desc = card.description[:76] + ("..." if len(card.description) > 76 else "")
        desc = QLabel(short_desc)
        desc.setWordWrap(True)
        desc.setStyleSheet("font-size: 11px; color: #CBD5E1;")
        lay.addWidget(desc)

        acts = QHBoxLayout()
        acts.setSpacing(4)
        btn_prev = QPushButton("▶ Preview")
        btn_prev.setObjectName("CompactBtn")
        btn_prev.setEnabled(card.is_available)
        btn_prev.clicked.connect(lambda _=False, c=card: self._run_voice_card_preview(c))

        btn_sel = QPushButton("✓ Selected" if is_selected else "Apply Voice")
        btn_sel.setObjectName("PrimaryButton" if not is_selected else "CompactBtn")
        btn_sel.clicked.connect(lambda _=False, c=card: self._apply_card_from_left(c))

        acts.addWidget(btn_prev)
        acts.addWidget(btn_sel, 1)
        lay.addLayout(acts)
        return frame

    def _toggle_card_fav(self, card: VoiceCharacterCard) -> None:
        self.ctx.voice_preview.toggle_favorite(card)
        self.ctx.voiceLibraryChanged.emit()

    def _apply_card_from_left(self, card: VoiceCharacterCard) -> None:
        self._set_active_step(2)
        if self._narration_mode == NarrationMode.MULTI_VOICE.value and self.tbl_characters.currentRow() >= 0:
            r = self.tbl_characters.currentRow()
            it = self.tbl_characters.item(r, 0)
            if it:
                cname = normalize_character_name(it.text())
                self._characters[cname] = CharacterAssignment(
                    character_name=cname,
                    voice_id=card.voice_id,
                    voice_name=card.name,
                    engine_id=card.engine_id,
                    source_type=card.source_type,
                    reference_audio_path=card.reference_audio_path,
                )
                self.ctx.voice_preview.record_recent_voice(card.voice_id)
                self._refresh_character_table()
                self._propagate_character_assignments_to_segments()
                self.ctx.statusMessage.emit(f"Assigned '{card.name}' to [{cname}].")
                return
        self.select_voice_card(card)

    def _audition_current_combo_voice(self, sample_key: str = "") -> None:
        self._set_active_step(2)
        vdata = self.cmb_voice.currentData()
        eid = self.cmb_engine.currentData() or ""
        if not isinstance(vdata, tuple) or len(vdata) < 2:
            return
        card = self.ctx.voice_preview.get_card(vdata[1], engine_id=eid, source_type=vdata[0])
        if card is None:
            QMessageBox.information(self, "Voice Preview", "Selected voice is not available in catalog.")
            return
        self._run_voice_card_preview(card, sample_key=sample_key)

    def _run_voice_card_preview(self, card: VoiceCharacterCard, sample_key: str = "") -> None:
        self._set_active_step(2)
        custom_txt = self.edt_quick_preview.text().strip()
        lang = sample_key if sample_key in ("Khmer", "English") else (self.cmb_language.currentText() or card.language)
        if sample_key in ("Khmer", "English"):
            txt = self.ctx.voice_preview.get_sample_text(sample_key)
        else:
            txt = custom_txt or self.ctx.voice_preview.get_sample_text(lang, fallback_language=card.language)
        speed = float(self.spn_speed.value())
        self.ctx.statusMessage.emit(f"Previewing '{card.name}' ({card.engine_name})...")

        def _job(report_cb=None, cancel_check=None):
            return self.ctx.voice_preview.generate_preview(card, text=txt, speed=speed, language=lang, use_cache=True)

        target_id = [""]

        def _done(jid: str, res) -> None:
            if not target_id[0] or jid != target_id[0]:
                return
            try:
                self.ctx.render_queue.jobCompleted.disconnect(_done)
                self.ctx.render_queue.jobFailed.disconnect(_fail)
            except Exception:
                pass
            if not res.success:
                QMessageBox.warning(self, "Voice Preview", res.error_message)
                return
            self.player.load(res.audio_path)
            self.player.play()
            hit = "cached" if res.metadata.get("cache_hit") else "live AI"
            self.ctx.statusMessage.emit(f"Previewing '{card.name}' ({res.duration_sec:.2f}s · {hit})")

        def _fail(jid: str, err: str) -> None:
            if not target_id[0] or jid != target_id[0]:
                return
            try:
                self.ctx.render_queue.jobCompleted.disconnect(_done)
                self.ctx.render_queue.jobFailed.disconnect(_fail)
            except Exception:
                pass
            QMessageBox.critical(self, "Preview Error", err)

        self.ctx.render_queue.jobCompleted.connect(_done)
        self.ctx.render_queue.jobFailed.connect(_fail)
        target_id[0] = self.ctx.render_queue.enqueue(name=f"Preview: {card.name}", fn=_job)

    def _on_main_voice_changed(self) -> None:
        _, vid, _, _ = self._resolve_single_voice()
        if vid and not self._syncing_ui:
            self.ctx.voice_preview.record_recent_voice(vid)
        self._apply_mode_ui()
        self._refresh_left_voice_cards()

    def select_voice(self, voice_id: str) -> None:
        v = self.ctx.voice_library.get_voice(voice_id)
        if v is not None:
            self._select_voice_profile(v)
            return
        card = self.ctx.voice_preview.get_card(voice_id)
        if card is not None:
            self.select_voice_card(card)

    def select_voice_card(self, card: VoiceCharacterCard) -> None:
        self.main_tabs.setCurrentIndex(0)
        idx = self.cmb_engine.findData(card.engine_id)
        if idx >= 0:
            self.cmb_engine.setCurrentIndex(idx)
        self.refresh_voices()
        for i in range(self.cmb_voice.count()):
            data = self.cmb_voice.itemData(i)
            if data == (card.source_type, card.voice_id):
                self.cmb_voice.setCurrentIndex(i)
                break
        lang_idx = self.cmb_language.findText(card.language)
        if lang_idx >= 0:
            self.cmb_language.setCurrentIndex(lang_idx)
        self.ctx.voice_preview.record_recent_voice(card.voice_id)
        self._apply_mode_ui()
        self._refresh_left_voice_cards()
        self._set_active_step(2)
        self.ctx.statusMessage.emit(f"Applied voice: {card.name} ({card.voice_id})")

    def _on_external_voice_selected(self, obj) -> None:
        if isinstance(obj, VoiceCharacterCard):
            self.select_voice_card(obj)
        elif isinstance(obj, VoiceProfile):
            self._select_voice_profile(obj)

    def _select_voice_profile(self, voice: VoiceProfile) -> None:
        self.main_tabs.setCurrentIndex(0)
        idx = self.cmb_engine.findData(voice.engine_id)
        if idx >= 0:
            self.cmb_engine.setCurrentIndex(idx)
        self.refresh_voices()
        for i in range(self.cmb_voice.count()):
            data = self.cmb_voice.itemData(i)
            if data == ("saved", voice.voice_id):
                self.cmb_voice.setCurrentIndex(i)
                break
        lang_idx = self.cmb_language.findText(voice.language)
        if lang_idx >= 0:
            self.cmb_language.setCurrentIndex(lang_idx)
        self.ctx.voice_preview.record_recent_voice(voice.voice_id)
        self._apply_mode_ui()
        self._refresh_left_voice_cards()

    # =========================================================================
    # Multi-Voice Character Assignment Table (Section 5)
    # =========================================================================

    def _insert_character_tag(self) -> None:
        name, ok = QInputDialog.getText(self, "Insert Character Tag", "Character name (e.g., NARRATOR, DARA, FATHER, MOTHER):")
        if ok and name.strip():
            tag = name.strip().upper() if name.strip().isascii() else name.strip()
            self.txt_input.insertPlainText(f"\n[{tag}]\n")
            cname = normalize_character_name(name)
            if cname not in self._characters:
                self._characters[cname] = CharacterAssignment(character_name=cname, voice_id="", voice_name="")
                self._refresh_character_table()

    def _load_khmer_dialogue_example(self) -> None:
        sample = (
            "[NARRATOR]\n"
            "នៅក្នុងភូមិតូចមួយ មានក្មេងប្រុសម្នាក់ឈ្មោះ ដារ៉ា។\n\n"
            "[FATHER]\n"
            "កូនអើយ! ជីវិតមិនមែនវាស់តម្លៃមនុស្សតាមភាពមានបាននោះទេ តែវាស់តាមការខិតខំប្រឹងប្រែង។\n\n"
            "[DARA]\n"
            "ថ្ងៃនេះ ក្តីសុបិនរបស់ខ្ញុំចាប់ផ្តើមក្លាយជាការពិតហើយ!\n\n"
            "[MOTHER]\n"
            "ម៉ាក់ពិតជាមានមោទនភាពចំពោះកូនណាស់!"
        )
        self.txt_input.setPlainText(sample)
        self.set_narration_mode(NarrationMode.MULTI_VOICE.value)
        self._sync_characters_from_script(silent=True)

    def _detect_speakers_with_confirmation(self) -> None:
        raw = self.txt_input.toPlainText().strip()
        if not raw:
            QMessageBox.information(self, "Empty Script", "Enter a story first to detect dialogue speakers.")
            return
        proposed, chars = CharacterNarrationService.detect_speakers_for_review(raw)
        dlg = SpeakerDetectionReviewDialog(proposed, chars, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.txt_input.setPlainText(dlg.txt_review.toPlainText())
            self.set_narration_mode(NarrationMode.MULTI_VOICE.value)
            self._sync_characters_from_script(silent=True)
            self.ctx.statusMessage.emit(
                f"Detected {len(self._characters)} character(s). Assign each character's voice in the table below."
            )

    def _add_character_manual(self) -> None:
        name, ok = QInputDialog.getText(self, "Add Character", "Character name (e.g., Narrator, Dara, Father, Mother):")
        if ok and name.strip():
            cname = normalize_character_name(name)
            if cname not in self._characters:
                self._characters[cname] = CharacterAssignment(character_name=cname, voice_id="", voice_name="")
            self._refresh_character_table()

    def _remove_selected_character(self) -> None:
        r = self.tbl_characters.currentRow()
        if r >= 0:
            it = self.tbl_characters.item(r, 0)
            if it:
                self._characters.pop(normalize_character_name(it.text()), None)
                self._refresh_character_table()

    def _sync_characters_from_script(self, silent: bool = False) -> None:
        blocks = CharacterNarrationService.parse_script(
            self.txt_input.toPlainText(), NarrationMode.MULTI_VOICE.value
        )
        chars = CharacterNarrationService.extract_characters(blocks)
        for cname in chars:
            if cname not in self._characters:
                self._characters[cname] = CharacterAssignment(character_name=cname, voice_id="", voice_name="")
        self._refresh_character_table()
        if not silent:
            self.ctx.statusMessage.emit(f"Synced {len(chars)} character(s) from script.")

    def _refresh_character_table(self) -> None:
        catalog = self.ctx.voice_preview.list_catalog_voices(available_only=False)
        self.tbl_characters.blockSignals(True)
        self.tbl_characters.setRowCount(len(self._characters))
        for r, (cname, assign) in enumerate(self._characters.items()):
            it_name = QTableWidgetItem(cname)
            it_name.setFlags(it_name.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl_characters.setItem(r, 0, it_name)

            assigned_txt = assign.voice_name if assign.is_assigned else "⚠ Unassigned"
            it_assigned = QTableWidgetItem(assigned_txt)
            it_assigned.setFlags(it_assigned.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl_characters.setItem(r, 1, it_assigned)

            btn_play = QPushButton("▶ Preview")
            btn_play.setObjectName("CompactBtn")
            btn_play.setEnabled(assign.is_assigned)
            btn_play.clicked.connect(lambda _=False, ch=cname: self._preview_character_voice(ch))
            self.tbl_characters.setCellWidget(r, 2, btn_play)

            cmb = QComboBox()
            cmb.addItem("— Select Voice (Unassigned) —", ("", "", "", ""))
            sel_idx = 0
            for c_idx, card in enumerate(catalog, start=1):
                label = f"{card.name} ({card.language})"
                cmb.addItem(label, (card.voice_id, card.name, card.engine_id, card.source_type))
                if assign.voice_id and card.voice_id == assign.voice_id and (not assign.engine_id or card.engine_id == assign.engine_id):
                    sel_idx = c_idx
            cmb.setCurrentIndex(sel_idx)
            cmb.currentIndexChanged.connect(lambda _idx, ch=cname, box=cmb: self._on_character_voice_changed(ch, box))
            self.tbl_characters.setCellWidget(r, 3, cmb)
        self.tbl_characters.blockSignals(False)
        self._apply_mode_ui()

    def _on_character_voice_changed(self, cname: str, box: QComboBox) -> None:
        data = box.currentData()
        if not isinstance(data, tuple) or len(data) < 4:
            return
        vid, vname, eid, stype = data
        card = self.ctx.voice_preview.get_card(vid, engine_id=eid, source_type=stype) if vid else None
        self._characters[cname] = CharacterAssignment(
            character_name=cname,
            voice_id=vid,
            voice_name=vname,
            engine_id=eid,
            source_type=stype,
            reference_audio_path=card.reference_audio_path if card else "",
        )
        if vid:
            self.ctx.voice_preview.record_recent_voice(vid)
        self._propagate_character_assignments_to_segments()
        self._refresh_character_table()

    def _preview_character_voice(self, cname: str) -> None:
        assign = self._characters.get(cname)
        if not assign or not assign.is_assigned:
            QMessageBox.information(self, "Unassigned Character", f"Assign a voice to '{cname}' first.")
            return
        card = self.ctx.voice_preview.get_card(assign.voice_id, engine_id=assign.engine_id, source_type=assign.source_type)
        if card:
            self._run_voice_card_preview(card)

    def _propagate_character_assignments_to_segments(self) -> None:
        for s in self._sentences:
            cname = normalize_character_name(s.character_name)
            assign = self._characters.get(cname)
            if assign and assign.is_assigned:
                s.voice_id = assign.voice_id
                s.voice_name = assign.voice_name
                s.engine_id = assign.engine_id
        for b in self._dialogue_blocks:
            cname = normalize_character_name(b.character_name)
            assign = self._characters.get(cname)
            if assign and assign.is_assigned:
                b.voice_id = assign.voice_id
                b.voice_name = assign.voice_name
                b.engine_id = assign.engine_id
                b.source_type = assign.source_type
        self._refresh_sentence_table()

    # =========================================================================
    # Text Stats, Import & Settings Helpers
    # =========================================================================

    def _on_text_changed(self) -> None:
        txt = self.txt_input.toPlainText()
        c, w, p = TextProcessor.count_stats(txt)
        self.lbl_stats.setText(f"{w:,} words · {c:,} chars · {p} paragraphs")
        if not self._syncing_ui:
            self._set_active_step(1)
            if self.chk_auto_lang.isChecked() and len(txt.strip()) >= 6:
                lang = TextProcessor.detect_language(txt)
                self.lbl_detected.setText(f"Detected: {lang}")
                idx = self.cmb_language.findText(lang)
                if idx >= 0:
                    self.cmb_language.setCurrentIndex(idx)

    def _import_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Script", "", "Documents (*.txt *.md *.docx *.pdf *.srt *.vtt)"
        )
        if path:
            self._load_script_file(Path(path))

    def _load_script_file(self, fp: Path) -> None:
        try:
            text = TextProcessor.import_file(fp)
            self.txt_input.setPlainText(text)
            self._set_active_step(1)
            self.ctx.statusMessage.emit(f"Imported {fp.name}")
        except Exception as exc:
            QMessageBox.critical(self, "Import Error", str(exc))

    def _on_render_mode_changed(self) -> None:
        mode = str(self.cmb_render_mode.currentData() or RenderMode.BALANCED.value)
        preset = RENDER_MODE_PRESETS.get(mode)
        if preset:
            self.spn_chunk_chars.setValue(int(preset["max_chunk_chars"]))
            self.spn_crossfade.setValue(int(preset["crossfade_ms"]))
            self.ctx.settings.render_mode = mode
            self.ctx.settings.max_chunk_chars = int(preset["max_chunk_chars"])

    def _collect_settings(self) -> VoiceSettings:
        return VoiceSettings(
            speed=self.spn_speed.value(),
            pitch=self.spn_pitch.value(),
            volume=self.spn_volume.value(),
            emotion=self.cmb_emotion.currentText(),
            speaking_style=self.edt_style.text().strip() or "Natural",
            accent=self.edt_accent.text().strip(),
            pause_ms=self.spn_pause.value(),
            crossfade_ms=self.spn_crossfade.value(),
            sample_rate=self.ctx.settings.default_sample_rate,
            render_mode=str(self.cmb_render_mode.currentData() or RenderMode.BALANCED.value),
            max_chunk_chars=int(self.spn_chunk_chars.value()),
        )

    def _resolve_single_voice(self):
        voice_data = self.cmb_voice.currentData()
        voice_profile = None
        voice_id = ""
        source_type = "preset"
        voice_name = self.cmb_voice.currentText()
        if isinstance(voice_data, tuple) and len(voice_data) >= 2:
            source_type, voice_id = voice_data[0], voice_data[1]
            if source_type == "saved":
                voice_profile = self.ctx.voice_library.get_voice(voice_id)
        return voice_profile, voice_id, source_type, voice_name

    # =========================================================================
    # Segments & Selective Regeneration
    # =========================================================================

    def _sync_sentences_from_script(self) -> None:
        raw = self.txt_input.toPlainText().strip()
        if not raw:
            return
        blocks = CharacterNarrationService.parse_script(raw, self._narration_mode)
        _, vid, stype, vname = self._resolve_single_voice()
        eid = self.cmb_engine.currentData() or ""

        old_by_text = {s.text: s for s in self._sentences if s.audio_path and Path(s.audio_path).exists()}
        new_items: List[SentenceItem] = []
        for idx, b in enumerate(blocks, start=1):
            if self._narration_mode == NarrationMode.MULTI_VOICE.value:
                assign = self._characters.get(normalize_character_name(b.character_name))
                seg_vid = assign.voice_id if assign else ""
                seg_vname = assign.voice_name if assign else "⚠ Unassigned"
                seg_eid = assign.engine_id if assign and assign.engine_id else eid
            else:
                seg_vid, seg_vname, seg_eid = vid, vname, eid

            prev = old_by_text.get(b.text)
            new_items.append(
                SentenceItem(
                    index=idx,
                    text=b.text,
                    audio_path=prev.audio_path if prev else "",
                    duration_sec=prev.duration_sec if prev else 0.0,
                    status="Generated" if prev else ("Pending" if seg_vid else "Unassigned"),
                    engine_id=seg_eid,
                    voice_name=seg_vname,
                    voice_id=seg_vid,
                    character_name=b.character_name,
                )
            )
        self._sentences = new_items
        self._refresh_sentence_table()

    def _refresh_sentence_table(self) -> None:
        self.tbl_sentences.blockSignals(True)
        self.tbl_sentences.setRowCount(len(self._sentences))
        for r, item in enumerate(self._sentences):
            it_idx = QTableWidgetItem(str(item.index))
            it_idx.setFlags(it_idx.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl_sentences.setItem(r, 0, it_idx)

            it_spk = QTableWidgetItem(item.character_name or "Narrator")
            it_spk.setFlags(it_spk.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl_sentences.setItem(r, 1, it_spk)

            it_vn = QTableWidgetItem(item.voice_name or (item.voice_id or "⚠ Unassigned"))
            it_vn.setFlags(it_vn.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl_sentences.setItem(r, 2, it_vn)

            self.tbl_sentences.setItem(r, 3, QTableWidgetItem(item.text))

            it_dur = QTableWidgetItem(f"{item.duration_sec:.2f}s" if item.duration_sec > 0 else "-")
            it_dur.setFlags(it_dur.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl_sentences.setItem(r, 4, it_dur)

            it_st = QTableWidgetItem(item.status)
            it_st.setFlags(it_st.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl_sentences.setItem(r, 5, it_st)
        self.tbl_sentences.blockSignals(False)

    def _on_sentence_edited(self, item: QTableWidgetItem) -> None:
        if item.column() != 3:
            return
        r = item.row()
        if 0 <= r < len(self._sentences):
            new_txt = item.text().strip()
            if new_txt != self._sentences[r].text:
                self._sentences[r].text = new_txt
                self._sentences[r].status = "Modified"
                self.tbl_sentences.blockSignals(True)
                self.tbl_sentences.setItem(r, 5, QTableWidgetItem("Modified"))
                self.tbl_sentences.blockSignals(False)

    def _play_selected_sentence(self) -> None:
        r = self.tbl_sentences.currentRow()
        if 0 <= r < len(self._sentences):
            ap = self._sentences[r].audio_path
            if ap and Path(ap).exists():
                self.player.load(ap)
                self.player.play()
            else:
                QMessageBox.information(self, "Not Generated", "Generate this segment first.")

    def _regenerate_selected_sentence(self) -> None:
        r = self.tbl_sentences.currentRow()
        if r < 0 or r >= len(self._sentences):
            QMessageBox.information(self, "Select Segment", "Select a segment row first.")
            return
        item = self._sentences[r]
        language = self.cmb_language.currentText()
        settings = self._collect_settings()
        entries = self.ctx.db.list_pronunciations(language)

        if self._narration_mode == NarrationMode.MULTI_VOICE.value:
            assign = self._characters.get(normalize_character_name(item.character_name))
            if not assign or not assign.is_assigned:
                QMessageBox.warning(
                    self,
                    "Voice Not Assigned",
                    f"Character '{item.character_name}' has no assigned voice. Assign a voice first.",
                )
                return
            engine_id = assign.engine_id or self.cmb_engine.currentData()
            voice_id = assign.voice_id
            voice_name = assign.voice_name
            voice_profile = self.ctx.voice_library.get_voice(voice_id) if assign.source_type == "saved" else None
        else:
            engine_id = self.cmb_engine.currentData()
            voice_profile, voice_id, _stype, voice_name = self._resolve_single_voice()

        clean = TextProcessor.normalize_punctuation_and_numbers(
            TextProcessor.apply_pronunciation_dictionary(item.text, entries), language
        )
        out_dir = Path(self.ctx.current_project.root_path) / "generated_audio" / "sentences"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"sent_{item.index:04d}_{uuid.uuid4().hex[:6]}.wav"

        def _job(report_cb=None, cancel_check=None):
            if report_cb:
                report_cb(
                    15,
                    f"Regenerating [{item.character_name}] segment #{item.index}...",
                    stage=RenderStage.AI_GENERATION.value,
                    current_speaker=f"{item.character_name} ({voice_name})",
                )
            req = GenerationRequest(
                text=clean,
                engine_id=engine_id,
                language=language,
                voice_id=voice_id,
                voice_profile=voice_profile,
                settings=settings,
                output_path=str(out_path),
                project_id=self.ctx.current_project.project_id,
            )
            res = self.ctx.model_manager.synthesize_with_fallback(req, allow_fallback=False)
            if res.success and abs(settings.volume - 1.0) > 0.01:
                AudioProcessor.apply_effects(res.audio_path, res.audio_path, volume_gain=settings.volume)
            return res

        target_id = [""]

        def _on_sent_done(jid: str, res) -> None:
            if not target_id[0] or jid != target_id[0]:
                return
            try:
                self.ctx.render_queue.jobCompleted.disconnect(_on_sent_done)
                self.ctx.render_queue.jobFailed.disconnect(_on_sent_fail)
            except Exception:
                pass
            self._on_sentence_done(r, res, voice_name, voice_id)

        def _on_sent_fail(jid: str, err: str) -> None:
            if not target_id[0] or jid != target_id[0]:
                return
            try:
                self.ctx.render_queue.jobCompleted.disconnect(_on_sent_done)
                self.ctx.render_queue.jobFailed.disconnect(_on_sent_fail)
            except Exception:
                pass
            QMessageBox.critical(self, "Segment Generation Error", err)

        self.ctx.render_queue.jobCompleted.connect(_on_sent_done)
        self.ctx.render_queue.jobFailed.connect(_on_sent_fail)
        target_id[0] = self.ctx.render_queue.enqueue(name=f"Segment #{item.index} ({item.character_name})", fn=_job)

    def _on_sentence_done(self, row: int, res: GenerationResult, voice_name: str, voice_id: str) -> None:
        self.render_monitor.progress.setValue(100)
        if not res.success:
            self._sentences[row].status = "Error"
            self._refresh_sentence_table()
            QMessageBox.warning(self, "Generation Failed", res.error_message)
            return
        s = self._sentences[row]
        s.audio_path = res.audio_path
        s.duration_sec = res.duration_sec
        s.status = "Generated"
        s.engine_id = res.engine_id
        s.voice_name = voice_name
        s.voice_id = voice_id
        self._refresh_sentence_table()
        self.player.load(res.audio_path)
        self._set_active_step(5)
        self.ctx.statusMessage.emit(f"Regenerated [{s.character_name}] segment #{s.index} ({s.duration_sec:.2f}s).")

    def _combine_sentences(self) -> None:
        ready = [s.audio_path for s in self._sentences if s.audio_path and Path(s.audio_path).exists()]
        if not ready:
            QMessageBox.warning(self, "No Segment Audio", "Generate segments first before combining.")
            return
        out_dir = Path(self.ctx.current_project.root_path) / "generated_audio"
        out_path = out_dir / f"combined_{uuid.uuid4().hex[:8]}.wav"
        AudioProcessor.merge_audio(
            ready,
            out_path,
            pause_ms=self.spn_pause.value(),
            crossfade_ms=self.spn_crossfade.value(),
        )
        self._last_audio_path = str(out_path)
        self.player.load(out_path)
        self._set_active_step(5)
        self.ctx.statusMessage.emit(f"Combined {len(ready)} segment(s) -> {out_path.name}")

    # =========================================================================
    # Audio Generation (STEP 4 — prevents duplicate requests & preserves GPU)
    # =========================================================================

    def _toggle_pause(self) -> None:
        self._paused = not self._paused
        self.btn_pause.setText("Resume" if self._paused else "Pause")

    def _request_stop(self) -> None:
        self._stop_requested = True
        self.ctx.render_queue.cancel_active()
        if self._active_worker is not None:
            self._active_worker.cancel()

    def _extract_selected_paragraph(self) -> str:
        cursor = self.txt_input.textCursor()
        sel = cursor.selectedText().strip()
        if sel:
            return sel.replace("\u2029", "\n")
        return cursor.block().text().strip()

    def _start_generation(
        self,
        preview_only: bool = False,
        selected_only: bool = False,
        paragraph_only: bool = False,
    ) -> None:
        if self._is_generating:
            self.ctx.statusMessage.emit("Generation is already running. Wait for it to finish or click Stop.")
            return

        raw_text = self.txt_input.toPlainText().strip()
        if paragraph_only:
            para = self._extract_selected_paragraph()
            if para:
                raw_text = para
        elif selected_only:
            sel = self.txt_input.textCursor().selectedText().strip().replace("\u2029", "\n")
            if sel:
                raw_text = sel
            else:
                para = self._extract_selected_paragraph()
                sents = TextProcessor.split_sentences(para)
                if sents:
                    raw_text = sents[0]
        if not raw_text:
            QMessageBox.warning(self, "Empty Script", "Please enter or import text before generating audio.")
            return
        if preview_only:
            sents = TextProcessor.split_sentences(raw_text)
            raw_text = (sents[0] if sents else raw_text)[:250]

        mode = self._narration_mode
        engine_id = self.cmb_engine.currentData()
        language = self.cmb_language.currentText()
        _vp, single_vid, single_stype, single_vname = self._resolve_single_voice()

        parsed_blocks = CharacterNarrationService.parse_script(raw_text, mode)
        if mode == NarrationMode.MULTI_VOICE.value:
            self._sync_characters_from_script(silent=True)

        valid, missing, bound_blocks = CharacterNarrationService.validate_assignments(
            parsed_blocks,
            self._characters,
            mode=mode,
            single_voice_id=single_vid,
            single_voice_name=single_vname,
            single_engine_id=engine_id,
            single_source_type=single_stype,
            voice_validator=self.ctx.voice_preview.is_valid_voice_id,
        )
        if not valid:
            QMessageBox.warning(
                self,
                "Voice Assignment Required",
                "Cannot generate audio because the following character(s) have no valid assigned voice:\n\n"
                + "\n".join(f"  • {m}" for m in missing)
                + "\n\nPlease assign a valid voice before generating (no random voices are assigned).",
            )
            return

        for b in bound_blocks:
            eng = self.ctx.model_manager.get_engine(b.engine_id or engine_id)
            if not eng.supports_language(language):
                compat = [c.display_name for c in self.ctx.model_manager.suggest_compatible_engines(language)]
                msg = f"{eng.capabilities.display_name} does not verify support for '{language}' (character '{b.character_name}')."
                if compat:
                    msg += f"\n\nCompatible engines: {', '.join(compat)}"
                QMessageBox.warning(self, "Unsupported Language", msg)
                return

        entries = self.ctx.db.list_pronunciations(language)
        settings = self._collect_settings()
        proj_root = Path(self.ctx.current_project.root_path)
        sub_dir = "previews" if preview_only else "generated_audio"
        out_dir = proj_root / sub_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        final_path = out_dir / f"narration_{uuid.uuid4().hex[:8]}.wav"
        per_char_dir = (
            (out_dir / f"characters_{final_path.stem}")
            if (mode == NarrationMode.MULTI_VOICE.value and self.chk_exp_per_char.isChecked() and not preview_only)
            else None
        )

        self._stop_requested = False
        self._paused = False
        self._is_generating = True
        self.btn_gen_all.setEnabled(False)
        self.btn_gen_part.setEnabled(False)
        self._set_active_step(4)

        def run_job(report_cb=None, cancel_check=None) -> GenerationResult:
            return self.ctx.character_narration.render_narration(
                bound_blocks,
                mode=mode,
                default_engine_id=engine_id,
                language=language,
                settings=settings,
                output_path=final_path,
                project_id=self.ctx.current_project.project_id,
                pronunciations=entries,
                export_per_character_dir=per_char_dir,
                report_cb=report_cb,
                cancel_check=lambda: self._stop_requested or (cancel_check() if cancel_check else False),
            )

        target_id = [""]

        def _on_job_done(jid: str, res: GenerationResult) -> None:
            if not target_id[0] or jid != target_id[0]:
                return
            try:
                self.ctx.render_queue.jobCompleted.disconnect(_on_job_done)
                self.ctx.render_queue.jobFailed.disconnect(_on_job_fail)
            except Exception:
                pass
            self._on_finished(res, single_vname if mode != NarrationMode.MULTI_VOICE.value else "Multi-Voice Cast", language, raw_text, preview_only)

        def _on_job_fail(jid: str, err: str) -> None:
            if not target_id[0] or jid != target_id[0]:
                return
            try:
                self.ctx.render_queue.jobCompleted.disconnect(_on_job_done)
                self.ctx.render_queue.jobFailed.disconnect(_on_job_fail)
            except Exception:
                pass
            self._on_error(err)

        self.ctx.render_queue.jobCompleted.connect(_on_job_done)
        self.ctx.render_queue.jobFailed.connect(_on_job_fail)
        label_mode = "Multi-Voice" if mode == NarrationMode.MULTI_VOICE.value else "Single-Voice"
        target_id[0] = self.ctx.render_queue.enqueue(
            name=f"{label_mode} ({language}, {len(raw_text)} chars)",
            fn=run_job,
        )

    def _on_error(self, err: str) -> None:
        self._is_generating = False
        self.btn_gen_all.setEnabled(True)
        self.btn_gen_part.setEnabled(True)
        QMessageBox.critical(self, "Generation Error", err)

    def _on_finished(self, res: GenerationResult, voice_label: str, language: str, text: str, preview_only: bool) -> None:
        self._is_generating = False
        self.btn_gen_all.setEnabled(True)
        self.btn_gen_part.setEnabled(True)
        if not res.success:
            QMessageBox.warning(self, "Generation Failed", res.error_message)
            return

        self._last_audio_path = res.audio_path
        self._last_character_audio_files = dict(res.metadata.get("character_audio_files") or {})
        raw_subs = res.metadata.get("subtitle_segments") or []
        self._last_subtitle_segments = [
            SubtitleSegment.from_dict(s) if isinstance(s, dict) else s for s in raw_subs
        ]
        raw_blocks = res.metadata.get("dialogue_blocks") or []
        if not preview_only and raw_blocks:
            self._dialogue_blocks = [DialogueBlock.from_dict(b) if isinstance(b, dict) else b for b in raw_blocks]
            self._sentences = [
                SentenceItem(
                    index=b.index,
                    text=b.text,
                    audio_path=b.audio_path,
                    duration_sec=b.duration_sec,
                    status=b.status,
                    engine_id=b.engine_id,
                    voice_name=b.voice_name,
                    voice_id=b.voice_id,
                    character_name=b.character_name,
                )
                for b in self._dialogue_blocks
            ]
            self._refresh_sentence_table()

        self.player.load(res.audio_path)
        self._set_active_step(5)
        self.ctx.db.add_history(
            project_id=self.ctx.current_project.project_id,
            engine_id=res.engine_id,
            model_version=res.model_version,
            voice_id=str(res.metadata.get("voice_id") or ""),
            voice_name=voice_label,
            language=language,
            text_preview=text[:200],
            audio_path=res.audio_path,
            duration_sec=res.duration_sec,
            sample_rate=res.sample_rate,
            status="Completed",
        )
        self.ctx.historyUpdated.emit()
        extra = f" + {len(self._last_character_audio_files)} character track(s)" if self._last_character_audio_files else ""
        self.ctx.statusMessage.emit(f"Generated {res.duration_sec:.2f}s audio{extra} -> {Path(res.audio_path).name}")

    # =========================================================================
    # STEP 5: Quick Export (MP3 / WAV / SRT / VTT / TXT / Complete Bundle)
    # =========================================================================

    def _quick_export_format(self, fmt: str) -> None:
        if not self._last_audio_path or not Path(self._last_audio_path).exists():
            QMessageBox.information(self, "No Audio", "Generate audio first before exporting.")
            return
        ext = fmt.lower()
        out, _ = QFileDialog.getSaveFileName(
            self,
            f"Export {ext.upper()} Audio",
            str(Path(self.ctx.current_project.root_path) / "exports" / f"narration.{ext}"),
            f"{ext.upper()} (*.{ext})",
        )
        if not out:
            return
        try:
            AudioProcessor.export_audio(
                self._last_audio_path,
                out,
                fmt=ext,
                sample_rate=self.ctx.settings.default_sample_rate,
                bitrate=self.ctx.settings.default_bitrate,
            )
            self._set_active_step(5)
            QMessageBox.information(self, "Exported", f"Audio saved to:\n{out}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", str(exc))

    def _quick_export_subtitle(self, fmt: str) -> None:
        segs = self._last_subtitle_segments
        if not segs and self._last_audio_path and Path(self._last_audio_path).exists():
            segs = SubtitleService.align_audio_with_text(self._last_audio_path, self.txt_input.toPlainText())
        if not segs:
            QMessageBox.information(self, "No Subtitles", "Generate audio first to export synchronized subtitles.")
            return
        out, _ = QFileDialog.getSaveFileName(
            self,
            f"Export {fmt.upper()} Subtitles",
            str(Path(self.ctx.current_project.root_path) / "exports" / f"narration.{fmt}"),
            f"{fmt.upper()} (*.{fmt})",
        )
        if not out:
            return
        try:
            SubtitleService.export_subtitles(segs, out, fmt=fmt)
            QMessageBox.information(self, "Exported", f"Subtitles saved to:\n{out}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", str(exc))

    def _quick_export_txt(self) -> None:
        txt = self.txt_input.toPlainText().strip()
        if not txt:
            QMessageBox.information(self, "Empty Script", "Write a script first before exporting TXT.")
            return
        out, _ = QFileDialog.getSaveFileName(
            self,
            "Export TXT Script",
            str(Path(self.ctx.current_project.root_path) / "exports" / "script.txt"),
            "Text (*.txt)",
        )
        if out:
            Path(out).write_text(txt, encoding="utf-8")
            QMessageBox.information(self, "Exported", f"Script saved to:\n{out}")

    def _export_audio(self) -> None:
        self._quick_export_format(self.cmb_export_fmt.currentText() or "wav")

    def _export_narration_bundle(self) -> None:
        if not self._last_audio_path or not Path(self._last_audio_path).exists():
            QMessageBox.information(self, "No Audio", "Generate audio first before exporting a narration bundle.")
            return
        out_dir = QFileDialog.getExistingDirectory(
            self,
            "Select Export Folder",
            str(Path(self.ctx.current_project.root_path) / "exports"),
        )
        if not out_dir:
            return
        try:
            segs = self._last_subtitle_segments
            if not segs:
                segs = SubtitleService.align_audio_with_text(self._last_audio_path, self.txt_input.toPlainText())
            exported = CharacterNarrationService.export_narration_bundle(
                combined_audio_path=self._last_audio_path,
                output_dir=out_dir,
                base_name=self.ctx.current_project.name or "narration",
                audio_format=self.cmb_export_fmt.currentText(),
                sample_rate=self.ctx.settings.default_sample_rate,
                bitrate=self.ctx.settings.default_bitrate,
                script_text=self.txt_input.toPlainText(),
                subtitle_segments=segs,
                character_audio_files=self._last_character_audio_files,
                include_srt=self.chk_exp_srt.isChecked(),
                include_vtt=self.chk_exp_vtt.isChecked(),
                include_txt=self.chk_exp_txt.isChecked(),
                include_character_tracks=self.chk_exp_per_char.isChecked(),
            )
            summary = "\n".join(f"• {k}: {Path(v).name}" for k, v in exported.items())
            QMessageBox.information(self, "Exported", f"Exported {len(exported)} file(s) to {out_dir}:\n\n{summary}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", str(exc))

    def _send_to_subtitles(self) -> None:
        if self._last_audio_path:
            self.ctx.openAudioInSubtitles.emit(self._last_audio_path, self.txt_input.toPlainText())
        else:
            QMessageBox.information(self, "No Audio", "Generate audio first.")

    def _send_to_editor(self) -> None:
        if self._last_audio_path:
            self.ctx.openAudioInEditor.emit(self._last_audio_path)
        else:
            QMessageBox.information(self, "No Audio", "Generate audio first.")
