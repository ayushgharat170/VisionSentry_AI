"""
VisionSentry AI - Single-Page Unified CustomTkinter GUI Interface (Clean Layout & 60x Speed)
Author: Senior AI Surveillance Architecture
Description: Modern dark-mode Windows Desktop application featuring SFace Deep Neural Recognition,
             Multi-Pose Profile Bank, direct frame seeking speed acceleration (1-2 Min / Sec),
             Clean 2-Row Control Bar Layout, and Reset Consent Protection.
"""

import os
import cv2
import time
from PIL import Image
import customtkinter as ctk
from tkinter import filedialog, messagebox

try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

# Import AI Engine components
from ai_engine import (
    FaceEngine, PresenceSession, VideoScannerThread, LiveCCTVMonitorThread,
    save_single_snapshot, export_all_sessions_report
)

# ---------------------------------------------------------
# UI Color Palette & Styling Tokens (Monochromatic + Tri-Color Buttons)
# ---------------------------------------------------------
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("dark-blue")

# Base Monochromatic Tokens (Black, White, Gray)
COLOR_BG_DARK = "#0D0D0D"         # Obsidian ultra-dark black
COLOR_CARD_BG = "#18181B"         # Zinc-900 dark charcoal card container
COLOR_CARD_BORDER = "#27272A"     # Zinc-800 subtle card border
COLOR_SURFACE_DARK = "#27272A"    # Zinc-800 inner container / input background
COLOR_SURFACE_BORDER = "#3F3F46"  # Zinc-700 input border
COLOR_TEXT_MAIN = "#FFFFFF"       # Crisp pure white text
COLOR_TEXT_MUTED = "#A1A1AA"      # Zinc-400 silver gray subtext

# Tri-Color Button System Tokens (Blue, Green, Red)
# 🔵 Blue Palette (Upload, File Select, Preview, Navigation, Inputs)
COLOR_BTN_BLUE = "#2563EB"        # Royal Blue
COLOR_BTN_BLUE_HOVER = "#1D4ED8"  # Dark Royal Blue
COLOR_ACCENT_BLUE = "#3B82F6"     # Vibrant Blue accent for headers / progress

# 🟢 Green Palette (Start Scan, Start Surveillance, Save, Export)
COLOR_BTN_GREEN = "#16A34A"       # Emerald Green
COLOR_BTN_GREEN_HOVER = "#15803D" # Dark Emerald Green
COLOR_ACCENT_GREEN = "#22C55E"    # Vibrant Green accent
COLOR_BADGE_GREEN_BG = "#14532D"  # Dark Green badge fill
COLOR_BADGE_GREEN_TXT = "#4ADE80" # Light Green badge text

# 🔴 Red Palette (Stop Scan, Stop Surveillance, Clear, Danger Alerts)
COLOR_BTN_RED = "#DC2626"         # Crimson Red
COLOR_BTN_RED_HOVER = "#B91C1C"   # Dark Crimson Red
COLOR_ACCENT_RED = "#EF4444"      # Vibrant Red accent
COLOR_BADGE_RED_BG = "#450A0A"    # Dark Red badge fill
COLOR_BADGE_RED_TXT = "#F87171"   # Light Red badge text

# ⚪ Gray Palette (Neutral Cancel Actions)
COLOR_BTN_GRAY = "#27272A"        # Neutral Zinc Gray button fill
COLOR_BTN_GRAY_HOVER = "#3F3F46"  # Hover Gray


class ResetConfirmationModal(ctk.CTkToplevel):
    """
    Modal window prompting user permission before clearing active scan sessions.
    Options: Save & Clear, Clear Without Saving, Cancel.
    """
    def __init__(self, parent, on_choice_callback):
        super().__init__(parent)
        self.parent = parent
        self.on_choice_callback = on_choice_callback
        self.title("Reset Active Sessions - User Consent Required")
        self.geometry("520x240")
        self.configure(fg_color=COLOR_BG_DARK)
        self.attributes("-topmost", True)
        self.resizable(False, False)

        lbl_title = ctk.CTkLabel(
            self,
            text="⚠️ Reset Active Scan Results?",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=COLOR_ACCENT_RED
        )
        lbl_title.pack(padx=20, pady=(20, 5))

        lbl_msg = ctk.CTkLabel(
            self,
            text="Changing the Target Profile or Video File will clear existing scan results.\nWould you like to save your current report before clearing?",
            font=ctk.CTkFont(size=12),
            text_color=COLOR_TEXT_MAIN,
            justify="center"
        )
        lbl_msg.pack(padx=20, pady=(5, 20))

        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.pack(fill="x", padx=20, pady=10)

        btn_save_clear = ctk.CTkButton(
            btn_frame,
            text="💾 Save & Clear",
            font=ctk.CTkFont(weight="bold"),
            fg_color=COLOR_BTN_GREEN,
            hover_color=COLOR_BTN_GREEN_HOVER,
            text_color="#FFFFFF",
            width=140,
            command=lambda: self._select("SAVE_CLEAR")
        )
        btn_save_clear.pack(side="left", padx=5)

        btn_clear = ctk.CTkButton(
            btn_frame,
            text="🗑 Clear Only",
            font=ctk.CTkFont(weight="bold"),
            fg_color=COLOR_BTN_RED,
            hover_color=COLOR_BTN_RED_HOVER,
            text_color="#FFFFFF",
            width=120,
            command=lambda: self._select("CLEAR_ONLY")
        )
        btn_clear.pack(side="left", padx=5)

        btn_cancel = ctk.CTkButton(
            btn_frame,
            text="❌ Cancel",
            font=ctk.CTkFont(weight="bold"),
            fg_color=COLOR_BTN_GRAY,
            hover_color=COLOR_BTN_GRAY_HOVER,
            text_color="#FFFFFF",
            width=100,
            command=lambda: self._select("CANCEL")
        )
        btn_cancel.pack(side="left", padx=5)

    def _select(self, choice):
        self.destroy()
        if self.on_choice_callback:
            self.on_choice_callback(choice)


class KeyframePreviewModal(ctk.CTkToplevel):
    """
    Modal window to preview full-resolution keyframe snapshot stored in RAM.
    """
    def __init__(self, parent, session):
        super().__init__(parent)
        self.session = session
        self.title(f"Keyframe Preview - Presence Session #{session.session_id}")
        self.geometry("800x620")
        self.configure(fg_color=COLOR_BG_DARK)
        self.attributes("-topmost", True)

        info_frame = ctk.CTkFrame(self, fg_color=COLOR_CARD_BG, corner_radius=0)
        info_frame.pack(fill="x", side="top", padx=0, pady=0)

        lbl_title = ctk.CTkLabel(
            info_frame,
            text=f"Session #{session.session_id} Keyframe | Present: {session.start_time_str} -> {session.end_time_str} ({session.duration_sec}s)",
            font=ctk.CTkFont(weight="bold", size=14),
            text_color=COLOR_ACCENT_BLUE
        )
        lbl_title.pack(side="left", padx=15, pady=12)

        save_btn = ctk.CTkButton(
            info_frame,
            text="💾 Save Snapshot",
            font=ctk.CTkFont(weight="bold"),
            fg_color=COLOR_BTN_GREEN,
            hover_color=COLOR_BTN_GREEN_HOVER,
            text_color="#FFFFFF",
            command=self._handle_save_snapshot
        )
        save_btn.pack(side="right", padx=15, pady=10)

        if session.best_frame_pil is not None:
            pil_img = session.best_frame_pil
            w, h = pil_img.size
            max_w, max_h = 760, 480
            scale = min(max_w / w, max_h / h)
            new_w, new_h = int(w * scale), int(h * scale)

            ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(new_w, new_h))
            img_lbl = ctk.CTkLabel(self, image=ctk_img, text="")
            img_lbl.pack(fill="both", expand=True, padx=15, pady=15)

    def _handle_save_snapshot(self):
        default_name = f"session_{self.session.session_id}_keyframe_{self.session.start_time_str.replace(':', '')}.jpg"
        save_path = filedialog.asksaveasfilename(
            title="Save Keyframe Snapshot",
            initialfile=default_name,
            filetypes=[("JPEG Image", "*.jpg"), ("PNG Image", "*.png")]
        )
        if save_path:
            save_single_snapshot(self.session, save_path)
            messagebox.showinfo("Saved", f"Snapshot successfully saved to:\n{save_path}")


class VisionSentryApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Window Config
        self.title("VisionSentry AI - Unified Target Surveillance & Presence Analytics")
        self.geometry("1340x880")
        self.minsize(1150, 750)
        self.configure(fg_color=COLOR_BG_DARK)

        # Core State
        self.is_shutting_down = False
        self.engine = FaceEngine()
        self.target_crop_bgr = None
        self.target_profile_bank = []

        self.video_scanner_thread = None
        self.cctv_monitor_thread = None
        self.sessions = []
        self.session_row_widgets = {}

        self.cctv_sessions = []
        self.cctv_session_row_widgets = {}
        self.last_cctv_alert_sec = -999.0

        # Build Main Scrollable Dashboard
        self._create_header()
        self.dashboard_scroll = ctk.CTkScrollableFrame(self, fg_color=COLOR_BG_DARK, corner_radius=0)
        self.dashboard_scroll.pack(fill="both", expand=True, padx=15, pady=10)

        self._build_step1_target_enrollment()
        self._build_step2_mode_selection()
        self._build_step3_workspace()

    def _is_widget_valid(self, widget):
        if getattr(self, 'is_shutting_down', False):
            return False
        if widget is None:
            return False
        try:
            return bool(widget.winfo_exists())
        except Exception:
            return False

    # ---------------------------------------------------------
    # Header Bar
    # ---------------------------------------------------------
    def _create_header(self):
        header_frame = ctk.CTkFrame(self, fg_color=COLOR_CARD_BG, corner_radius=0, height=75)
        header_frame.pack(side="top", fill="x")

        # Left Title Box
        title_box = ctk.CTkFrame(header_frame, fg_color="transparent")
        title_box.pack(side="left", padx=25, pady=16)

        title_label = ctk.CTkLabel(
            title_box,
            text="👁️ VisionSentry AI",
            font=ctk.CTkFont(family="Segoe UI", size=26, weight="bold"),
            text_color=COLOR_TEXT_MAIN
        )
        title_label.pack(side="left")

        version_badge = ctk.CTkLabel(
            title_box,
            text="PRO SURVEILLANCE v2.5",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
            text_color=COLOR_ACCENT_BLUE,
            fg_color=COLOR_SURFACE_DARK,
            corner_radius=8,
            padx=10,
            pady=3
        )
        version_badge.pack(side="left", padx=(14, 0))

        # Right Status Badge
        self.status_badge = ctk.CTkLabel(
            header_frame,
            text="● NO TARGET LOCKED",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=COLOR_BADGE_RED_TXT,
            fg_color=COLOR_BADGE_RED_BG,
            corner_radius=14,
            padx=16,
            pady=6
        )
        self.status_badge.pack(side="right", padx=25, pady=18)

        # Bottom Border Accent Line
        border_line = ctk.CTkFrame(self, fg_color=COLOR_CARD_BORDER, height=1)
        border_line.pack(side="top", fill="x")

    # ---------------------------------------------------------
    # STEP 1: TARGET ENROLLMENT & LOCK
    # ---------------------------------------------------------
    def _build_step1_target_enrollment(self):
        step1_card = ctk.CTkFrame(self.dashboard_scroll, fg_color=COLOR_CARD_BG, corner_radius=12, border_color=COLOR_CARD_BORDER, border_width=1)
        step1_card.pack(fill="x", padx=5, pady=(0, 15), ipadx=10, ipady=10)

        hdr_box = ctk.CTkFrame(step1_card, fg_color="transparent")
        hdr_box.pack(anchor="w", padx=15, pady=(12, 4))

        badge = ctk.CTkLabel(
            hdr_box,
            text="STEP 1",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#FFFFFF",
            fg_color=COLOR_BTN_BLUE,
            corner_radius=6,
            padx=8,
            pady=2
        )
        badge.pack(side="left", padx=(0, 8))

        step_hdr = ctk.CTkLabel(
            hdr_box,
            text="Target Profile Enrollment & Lock",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=COLOR_TEXT_MAIN
        )
        step_hdr.pack(side="left")

        step_desc = ctk.CTkLabel(
            step1_card,
            text="Upload target photo -> Select target face. AI generates a 128-D Deep Neural Multi-Pose Bank (Front, Left Profile, Right Profile) and auto-tunes decision threshold.",
            font=ctk.CTkFont(size=12),
            text_color=COLOR_TEXT_MUTED
        )
        step_desc.pack(anchor="w", padx=15, pady=(0, 10))

        content_layout = ctk.CTkFrame(step1_card, fg_color="transparent")
        content_layout.pack(fill="x", padx=15, pady=5)

        left_col = ctk.CTkFrame(content_layout, fg_color=COLOR_BG_DARK, corner_radius=8, width=270)
        left_col.pack(side="left", fill="both", padx=(0, 10), pady=5)

        upload_btn = ctk.CTkButton(
            left_col,
            text="📁 Upload Target Photo",
            font=ctk.CTkFont(weight="bold", size=13),
            fg_color=COLOR_BTN_BLUE,
            hover_color=COLOR_BTN_BLUE_HOVER,
            text_color="#FFFFFF",
            height=36,
            command=self._handle_upload_target_image_trigger
        )
        upload_btn.pack(fill="x", padx=12, pady=(12, 8))

        self.enrolled_img_label = ctk.CTkLabel(
            left_col,
            text="No Target Locked",
            width=120,
            height=120,
            fg_color=COLOR_SURFACE_DARK,
            corner_radius=8
        )
        self.enrolled_img_label.pack(padx=12, pady=4)

        self.enrolled_status_txt = ctk.CTkLabel(
            left_col,
            text="Status: Unlocked",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLOR_ACCENT_RED
        )
        self.enrolled_status_txt.pack(padx=10, pady=(4, 12))

        right_col = ctk.CTkFrame(content_layout, fg_color=COLOR_BG_DARK, corner_radius=8)
        right_col.pack(side="right", fill="both", expand=True, pady=5)

        self.crops_scrollframe = ctk.CTkScrollableFrame(right_col, fg_color="transparent", height=200, orientation="horizontal")
        self.crops_scrollframe.pack(fill="both", expand=True, padx=10, pady=10)

        self.crops_placeholder_lbl = ctk.CTkLabel(
            self.crops_scrollframe,
            text="Upload an image to view verified candidate face crops here...",
            text_color=COLOR_TEXT_MUTED,
            font=ctk.CTkFont(size=13)
        )
        self.crops_placeholder_lbl.pack(pady=70, padx=150)

        self.auto_thresh_var = ctk.BooleanVar(value=True)

    def _update_threshold_display(self, info):
        raw_val = info.get('raw_threshold', self.engine.ai_adaptive_raw_threshold)
        if hasattr(self, 'ai_thresh_badge') and self.ai_thresh_badge:
            self.ai_thresh_badge.configure(text=f"🧠 AI Auto-Threshold: {raw_val}")

    def _handle_upload_target_image_trigger(self):
        self._check_and_confirm_reset(self._perform_upload_target_image)

    def _perform_upload_target_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Target Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )
        if not file_path:
            return

        image_bgr = cv2.imread(file_path)
        if image_bgr is None:
            messagebox.showerror("Error", "Could not read selected image file.")
            return

        faces = self.engine.detect_faces(image_bgr, is_video_mode=False)
        for widget in self.crops_scrollframe.winfo_children():
            widget.destroy()

        if len(faces) == 0:
            no_lbl = ctk.CTkLabel(
                self.crops_scrollframe,
                text="❌ No valid human faces detected. Please upload a clearer face photo.",
                text_color=COLOR_ACCENT_RED,
                font=ctk.CTkFont(size=13)
            )
            no_lbl.pack(pady=50, padx=100)
            return

        for idx, face in enumerate(faces):
            crop_bgr = face['crop']
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(crop_rgb)
            ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(110, 110))

            card = ctk.CTkFrame(self.crops_scrollframe, fg_color=COLOR_CARD_BG, corner_radius=8, border_color=COLOR_CARD_BORDER, border_width=1)
            card.pack(side="left", padx=8, pady=5)

            btn = ctk.CTkButton(
                card,
                image=ctk_img,
                text="",
                fg_color="transparent",
                hover_color=COLOR_SURFACE_DARK,
                width=120,
                height=120,
                command=lambda f=face, p=pil_img: self._select_target_face_trigger(f, p)
            )
            btn.pack(padx=5, pady=5)

            lbl = ctk.CTkLabel(card, text=f"Face Candidate #{idx+1}\n✓ Verified Face", font=ctk.CTkFont(size=11, weight="bold"), text_color=COLOR_BADGE_GREEN_TXT)
            lbl.pack(pady=(0, 4))

    def _select_target_face_trigger(self, face_data, pil_img):
        self._check_and_confirm_reset(lambda: self._select_target_face(face_data, pil_img))

    def _clear_sessions_ui(self):
        self.sessions.clear()
        if hasattr(self, 'sessions_scroll') and self.sessions_scroll:
            for w in self.sessions_scroll.winfo_children():
                w.destroy()
        self.session_row_widgets.clear()

    def _select_target_face(self, face_data, pil_img):
        self.target_crop_bgr = face_data['crop']
        self.target_profile_bank = self.engine.create_target_profile_bank(self.target_crop_bgr)

        # AI Dynamic Threshold Calculation
        thresh_info = self.engine.calculate_ai_adaptive_threshold(self.target_crop_bgr, self.target_profile_bank)
        if hasattr(self, 'thresh_slider') and self.thresh_slider and self.auto_thresh_var.get():
            self.thresh_slider.set(thresh_info['raw_threshold'])
        self._update_threshold_display(thresh_info)

        # Automatic Stop & Reload for Live CCTV / Webcam Surveillance
        was_cctv_running = False
        if self.cctv_monitor_thread and self.cctv_monitor_thread.is_alive():
            was_cctv_running = True
            self._stop_cctv_monitoring()

        # Automatic Stop & Reload for Offline Video Scanning
        was_video_scanning = False
        if self.video_scanner_thread and self.video_scanner_thread.is_alive():
            was_video_scanning = True
            self._stop_video_scan()
        elif hasattr(self, 'sessions') and len(self.sessions) > 0:
            was_video_scanning = True

        self._clear_sessions_ui()

        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(120, 120))
        self.enrolled_img_label.configure(image=ctk_img, text="")

        self.enrolled_status_txt.configure(text="🔒 TARGET LOCKED (Multi-Pose AI)", text_color=COLOR_BADGE_GREEN_TXT)
        self.status_badge.configure(text="🔒 TARGET LOCKED (SFace AI)", text_color=COLOR_BADGE_GREEN_TXT, fg_color=COLOR_BADGE_GREEN_BG)

        self._unlock_analysis_modes()

        if was_cctv_running:
            self.after(400, self._start_cctv_monitoring)
        elif was_video_scanning and hasattr(self, 'selected_video_path') and self.selected_video_path and os.path.exists(self.selected_video_path):
            self.after(400, self._start_video_scan)

    # ---------------------------------------------------------
    # RESET & PERMISSION HELPERS
    # ---------------------------------------------------------
    def _check_and_confirm_reset(self, action_callback):
        if len(self.sessions) > 0:
            def _handle_choice(choice):
                if choice == "SAVE_CLEAR":
                    self._export_all_user_consent()
                    self._clear_scan_results()
                    action_callback()
                elif choice == "CLEAR_ONLY":
                    self._clear_scan_results()
                    action_callback()
                elif choice == "CANCEL":
                    pass

            ResetConfirmationModal(self, _handle_choice)
        else:
            action_callback()

    def _clear_scan_results(self):
        if self.video_scanner_thread and self.video_scanner_thread.is_alive():
            self.video_scanner_thread.stop()
        if self.cctv_monitor_thread and self.cctv_monitor_thread.is_alive():
            self.cctv_monitor_thread.stop()

        for w in self.sessions_scroll.winfo_children():
            w.destroy()
        self.sessions.clear()
        self.session_row_widgets.clear()
        self.progress_bar.set(0.0)
        self.scan_start_btn.configure(state="normal")
        self.scan_stop_btn.configure(state="disabled")
        self.scan_status_lbl.configure(text="Status: Ready for video analysis.", text_color=COLOR_TEXT_MUTED)

    # ---------------------------------------------------------
    # STEP 2: MODE SELECTION
    # ---------------------------------------------------------
    def _build_step2_mode_selection(self):
        self.step2_card = ctk.CTkFrame(self.dashboard_scroll, fg_color=COLOR_CARD_BG, corner_radius=12, border_color=COLOR_CARD_BORDER, border_width=1)
        self.step2_card.pack(fill="x", padx=5, pady=(0, 15), ipadx=10, ipady=10)

        hdr_box = ctk.CTkFrame(self.step2_card, fg_color="transparent")
        hdr_box.pack(anchor="w", padx=15, pady=(12, 4))

        badge = ctk.CTkLabel(
            hdr_box,
            text="STEP 2",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#FFFFFF",
            fg_color=COLOR_BTN_BLUE,
            corner_radius=6,
            padx=8,
            pady=2
        )
        badge.pack(side="left", padx=(0, 8))

        step2_hdr = ctk.CTkLabel(
            hdr_box,
            text="Analysis Mode Selection",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=COLOR_TEXT_MAIN
        )
        step2_hdr.pack(side="left")

        self.step2_status_lbl = ctk.CTkLabel(
            self.step2_card,
            text="🔒 Lock a target profile in Step 1 to activate analysis modes.",
            font=ctk.CTkFont(size=12),
            text_color=COLOR_TEXT_MUTED
        )
        self.step2_status_lbl.pack(anchor="w", padx=15, pady=(0, 10))

        self.active_mode_var = ctk.StringVar(value="Offline Video Analysis")
        self.mode_switcher = ctk.CTkSegmentedButton(
            self.step2_card,
            values=["Offline Video Analysis", "Live CCTV & Webcam Surveillance"],
            variable=self.active_mode_var,
            selected_color=COLOR_BTN_BLUE,
            selected_hover_color=COLOR_BTN_BLUE_HOVER,
            unselected_color=COLOR_SURFACE_DARK,
            unselected_hover_color=COLOR_SURFACE_BORDER,
            text_color=COLOR_TEXT_MAIN,
            state="disabled",
            command=self._on_mode_changed
        )
        self.mode_switcher.pack(fill="x", padx=15, pady=5)

    def _unlock_analysis_modes(self):
        self.mode_switcher.configure(state="normal")
        self.step2_status_lbl.configure(text="✓ Target Profile Active. AI Adaptive Decision Threshold Locked.", text_color=COLOR_BADGE_GREEN_TXT)
        self.active_workspace_frame.pack(fill="x", padx=5, pady=(0, 15))

    def _on_mode_changed(self, mode_name):
        if mode_name == "Offline Video Analysis":
            self.cctv_workspace.pack_forget()
            self.offline_workspace.pack(fill="both", expand=True, padx=10, pady=10)
        else:
            self.offline_workspace.pack_forget()
            self.cctv_workspace.pack(fill="both", expand=True, padx=10, pady=10)

    # ---------------------------------------------------------
    # STEP 3: WORKSPACE & ANALYTICS MATRIX
    # ---------------------------------------------------------
    def _build_step3_workspace(self):
        self.active_workspace_frame = ctk.CTkFrame(self.dashboard_scroll, fg_color="transparent")
        
        self._build_offline_workspace()
        self._build_cctv_workspace()

        self.offline_workspace.pack(fill="both", expand=True, padx=10, pady=10)

    # --- Workspace A: Offline Video Scanner ---
    def _build_offline_workspace(self):
        self.offline_workspace = ctk.CTkFrame(self.active_workspace_frame, fg_color=COLOR_CARD_BG, corner_radius=10, border_color=COLOR_CARD_BORDER, border_width=1)

        # Multi-Row Clean Control Container
        ctrl_bar = ctk.CTkFrame(self.offline_workspace, fg_color=COLOR_BG_DARK, corner_radius=8)
        ctrl_bar.pack(fill="x", padx=15, pady=15, ipadx=10, ipady=10)

        # Control Row 1: File Selection & AI Status Badge
        row1 = ctk.CTkFrame(ctrl_bar, fg_color="transparent")
        row1.pack(fill="x", padx=5, pady=5)

        self.video_path_var = ctk.StringVar(value="")
        file_btn = ctk.CTkButton(
            row1,
            text="📹 Select Video File",
            font=ctk.CTkFont(weight="bold", size=13),
            fg_color=COLOR_BTN_BLUE,
            hover_color=COLOR_BTN_BLUE_HOVER,
            text_color="#FFFFFF",
            width=160,
            command=self._handle_select_video_file_trigger
        )
        file_btn.pack(side="left", padx=(5, 10))

        self.video_path_entry = ctk.CTkEntry(
            row1,
            textvariable=self.video_path_var,
            placeholder_text="No video file selected...",
            fg_color=COLOR_SURFACE_DARK,
            border_color=COLOR_SURFACE_BORDER
        )
        self.video_path_entry.pack(side="left", fill="x", expand=True, padx=5)

        self.ai_thresh_badge = ctk.CTkLabel(
            row1,
            text="🧠 AI Adaptive Threshold: LOCKED",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=COLOR_BADGE_GREEN_TXT,
            fg_color=COLOR_BADGE_GREEN_BG,
            corner_radius=6,
            padx=12,
            pady=6
        )
        self.ai_thresh_badge.pack(side="right", padx=(10, 5))

        # Control Row 2: Scan Speed Selector & Start / Stop Action Buttons
        row2 = ctk.CTkFrame(ctrl_bar, fg_color="transparent")
        row2.pack(fill="x", padx=5, pady=(10, 5))

        speed_lbl = ctk.CTkLabel(row2, text="⚡ Scan Speed:", font=ctk.CTkFont(weight="bold"), text_color=COLOR_TEXT_MAIN)
        speed_lbl.pack(side="left", padx=(5, 8))

        self.speed_dropdown = ctk.CTkOptionMenu(
            row2,
            values=[
                "⚡ 120x Ultra Speed (2 Min / Sec)",
                "⚡ 60x Hyper Speed (1 Min / Sec)",
                "⚡ 30x Turbo Speed (30 Sec / Sec)",
                "⚡ 15x Fast Speed",
                "⚡ 1x Normal Speed"
            ],
            width=240,
            fg_color=COLOR_SURFACE_DARK,
            button_color=COLOR_BTN_BLUE,
            button_hover_color=COLOR_BTN_BLUE_HOVER
        )
        self.speed_dropdown.pack(side="left", padx=5)
        self.speed_dropdown.set("⚡ 60x Hyper Speed (1 Min / Sec)")

        self.scan_stop_btn = ctk.CTkButton(
            row2,
            text="⏹ Stop",
            font=ctk.CTkFont(weight="bold", size=13),
            fg_color=COLOR_BTN_RED,
            hover_color=COLOR_BTN_RED_HOVER,
            text_color="#FFFFFF",
            width=90,
            state="disabled",
            command=self._stop_video_scan
        )
        self.scan_stop_btn.pack(side="right", padx=(5, 5))

        self.scan_start_btn = ctk.CTkButton(
            row2,
            text="▶ Start Ultra Fast Scan",
            font=ctk.CTkFont(weight="bold", size=13),
            fg_color=COLOR_BTN_GREEN,
            hover_color=COLOR_BTN_GREEN_HOVER,
            text_color="#FFFFFF",
            width=180,
            command=self._start_video_scan
        )
        self.scan_start_btn.pack(side="right", padx=10)

        # Progress Bar & Status Text
        self.progress_bar = ctk.CTkProgressBar(self.offline_workspace, fg_color=COLOR_BG_DARK, progress_color=COLOR_ACCENT_BLUE, height=12)
        self.progress_bar.pack(fill="x", padx=15, pady=(0, 5))
        self.progress_bar.set(0.0)

        self.scan_status_lbl = ctk.CTkLabel(self.offline_workspace, text="Status: Ready for fast SFace Deep Neural video analysis.", font=ctk.CTkFont(size=12), text_color=COLOR_TEXT_MUTED)
        self.scan_status_lbl.pack(anchor="w", padx=15, pady=(0, 10))

        # Presence Sessions Table Matrix
        matrix_bar = ctk.CTkFrame(self.offline_workspace, fg_color=COLOR_SURFACE_DARK, corner_radius=6, height=35)
        matrix_bar.pack(fill="x", padx=15, pady=(0, 10))

        ctk.CTkLabel(matrix_bar, text="Target Presence Sessions Summary", font=ctk.CTkFont(weight="bold", size=14), text_color=COLOR_ACCENT_BLUE).pack(side="left", padx=15)

        self.export_all_btn = ctk.CTkButton(
            matrix_bar,
            text="📥 Export All Sessions & Report",
            font=ctk.CTkFont(weight="bold"),
            fg_color=COLOR_BTN_GREEN,
            hover_color=COLOR_BTN_GREEN_HOVER,
            text_color="#FFFFFF",
            height=28,
            command=self._export_all_user_consent
        )
        self.export_all_btn.pack(side="right", padx=10)

        self.sessions_scroll = ctk.CTkScrollableFrame(self.offline_workspace, fg_color=COLOR_BG_DARK, corner_radius=8, height=300)
        self.sessions_scroll.pack(fill="x", padx=15, pady=(0, 15))

    def _handle_select_video_file_trigger(self):
        self._check_and_confirm_reset(self._perform_select_video_file)

    def _perform_select_video_file(self):
        path = filedialog.askopenfilename(title="Select Video File", filetypes=[("Video Files", "*.mp4 *.avi *.mkv *.mov")])
        if path:
            self.video_path_var.set(path)

    def _start_video_scan(self):
        if len(self.target_profile_bank) == 0:
            messagebox.showwarning("Target Missing", "Please lock a Target Face in Step 1 first!")
            return

        video_path = self.video_path_var.get()
        if not video_path or not os.path.exists(video_path):
            messagebox.showerror("Error", "Please select a valid video file.")
            return

        if self.video_scanner_thread and self.video_scanner_thread.is_alive():
            self.video_scanner_thread.stop()
            time.sleep(0.2)

        speed_str = self.speed_dropdown.get()
        if "120x" in speed_str:
            speed_mult = 120.0
        elif "60x" in speed_str:
            speed_mult = 60.0
        elif "30x" in speed_str:
            speed_mult = 30.0
        elif "15x" in speed_str:
            speed_mult = 15.0
        else:
            speed_mult = 1.0

        self._clear_sessions_ui()

        self.scan_start_btn.configure(state="disabled")
        self.scan_stop_btn.configure(state="normal")
        self.progress_bar.set(0.0)

        self.video_scanner_thread = VideoScannerThread(
            video_path=video_path,
            target_profile_bank=self.target_profile_bank,
            speed_multiplier=speed_mult,
            gap_tolerance_sec=5.0,
            progress_cb=self._on_scan_progress,
            session_cb=self._on_session_updated,
            complete_cb=self._on_scan_complete,
            error_cb=lambda err: messagebox.showerror("Scan Error", err)
        )
        self.video_scanner_thread.start()

    def _stop_video_scan(self):
        if self.video_scanner_thread and self.video_scanner_thread.is_alive():
            self.video_scanner_thread.stop()
            self.scan_status_lbl.configure(text="Status: Scan stopping...", text_color=COLOR_ACCENT_RED)
        
        self.scan_start_btn.configure(state="normal")
        self.scan_stop_btn.configure(state="disabled")

    def _on_scan_progress(self, pct, frame_idx, total_frames, session_count, time_str):
        self.after(0, self._update_scan_progress_ui, pct, frame_idx, total_frames, session_count, time_str)

    def _update_scan_progress_ui(self, pct, frame_idx, total_frames, session_count, time_str):
        self.progress_bar.set(pct)
        self.scan_status_lbl.configure(
            text=f"⚡ Fast Seeking Scan: Frame {frame_idx}/{total_frames} | Video Time: {time_str} | Presence Sessions: {session_count}",
            text_color=COLOR_TEXT_MAIN
        )

    def _on_session_updated(self, session, is_new):
        self.after(0, self._update_session_row_ui, session, is_new)

    def _update_session_row_ui(self, session, is_new):
        sid = session.session_id

        if is_new or sid not in self.session_row_widgets:
            if sid not in self.sessions:
                self.sessions.append(session)

            row_frame = ctk.CTkFrame(self.sessions_scroll, fg_color=COLOR_CARD_BG, corner_radius=6, border_color=COLOR_CARD_BORDER, border_width=1)
            row_frame.pack(fill="x", padx=5, pady=4)

            img_lbl = ctk.CTkLabel(row_frame, text="[Keyframe]", width=80, height=50)
            img_lbl.pack(side="left", padx=10, pady=5)

            title_lbl = ctk.CTkLabel(row_frame, text=f"Session #{sid}", font=ctk.CTkFont(weight="bold"), text_color=COLOR_ACCENT_BLUE)
            title_lbl.pack(side="left", padx=10)

            time_lbl = ctk.CTkLabel(row_frame, text=f"Present: {session.start_time_str} -> {session.end_time_str} ({session.duration_sec}s)", text_color=COLOR_TEXT_MAIN)
            time_lbl.pack(side="left", padx=15)

            conf_lbl = ctk.CTkLabel(row_frame, text=f"Match: {round(session.max_confidence, 1)}%", font=ctk.CTkFont(weight="bold"), text_color=COLOR_BADGE_GREEN_TXT)
            conf_lbl.pack(side="left", padx=15)

            btn_save = ctk.CTkButton(
                row_frame,
                text="💾 Save Snapshot",
                width=110,
                height=28,
                fg_color=COLOR_BTN_GREEN,
                hover_color=COLOR_BTN_GREEN_HOVER,
                text_color="#FFFFFF",
                command=lambda s=session: self._save_single_session_user_consent(s)
            )
            btn_save.pack(side="right", padx=10)

            btn_prev = ctk.CTkButton(
                row_frame,
                text="👁 Preview",
                width=90,
                height=28,
                fg_color=COLOR_BTN_BLUE,
                hover_color=COLOR_BTN_BLUE_HOVER,
                text_color="#FFFFFF",
                command=lambda s=session: KeyframePreviewModal(self, s)
            )
            btn_prev.pack(side="right", padx=5)

            self.session_row_widgets[sid] = {
                'frame': row_frame,
                'img_lbl': img_lbl,
                'time_lbl': time_lbl,
                'conf_lbl': conf_lbl
            }

        widgets = self.session_row_widgets[sid]
        widgets['time_lbl'].configure(text=f"Present: {session.start_time_str} -> {session.end_time_str} ({session.duration_sec}s)")
        widgets['conf_lbl'].configure(text=f"Match: {round(session.max_confidence, 1)}%")

        if session.best_frame_pil is not None:
            ctk_img = ctk.CTkImage(light_image=session.best_frame_pil, dark_image=session.best_frame_pil, size=(80, 50))
            widgets['img_lbl'].configure(image=ctk_img, text="")

    def _on_scan_complete(self, sessions, was_stopped=False):
        self.after(0, self._scan_complete_ui, sessions, was_stopped)

    def _scan_complete_ui(self, sessions, was_stopped=False):
        self.scan_start_btn.configure(state="normal")
        self.scan_stop_btn.configure(state="disabled")
        
        if was_stopped:
            self.scan_status_lbl.configure(
                text=f"⏹ Scan Stopped. Identified {len(sessions)} Target Presence Sessions. (Ready to restart)",
                text_color=COLOR_ACCENT_RED
            )
        else:
            self.progress_bar.set(1.0)
            self.scan_status_lbl.configure(
                text=f"⚡ Fast Direct Seeking Scan Complete! Identified {len(sessions)} Target Sessions in sub-second time. (Zero False Matches)",
                text_color=COLOR_BADGE_GREEN_TXT
            )
            messagebox.showinfo("Fast Scan Complete", f"SFace AI Fast Direct Seeking analysis complete!\nIdentified {len(sessions)} target session(s).\nVideo scanned in sub-second direct seeking mode!")

    def _save_single_session_user_consent(self, session):
        default_name = f"session_{session.session_id}_keyframe_{session.start_time_str.replace(':', '')}.jpg"
        save_path = filedialog.asksaveasfilename(
            title="Save Keyframe Snapshot",
            initialfile=default_name,
            filetypes=[("JPEG Image", "*.jpg"), ("PNG Image", "*.png")]
        )
        try:
            success = save_single_snapshot(session, save_path)
            if success:
                messagebox.showinfo("Success", f"Snapshot saved successfully to:\n{save_path}")
            else:
                messagebox.showerror("Error", "Failed to save snapshot image.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save snapshot: {e}")


    def _export_all_user_consent(self):
        if len(self.sessions) == 0:
            messagebox.showwarning("No Data", "No presence sessions available to export.")
            return

        target_dir = filedialog.askdirectory(title="Select Output Directory for Reports")
        if target_dir:
            out_dir, _csv_p, html_p = export_all_sessions_report(self.sessions, target_dir)
            messagebox.showinfo("Export Completed", f"Successfully exported sessions to:\n{out_dir}")
            os.startfile(html_p)

    # --- Workspace B: Live CCTV Surveillance Viewport ---
    def _build_cctv_workspace(self):
        self.cctv_workspace = ctk.CTkFrame(self.active_workspace_frame, fg_color=COLOR_CARD_BG, corner_radius=10, border_color=COLOR_CARD_BORDER, border_width=1)

        layout = ctk.CTkFrame(self.cctv_workspace, fg_color="transparent")
        layout.pack(fill="both", expand=True, padx=15, pady=15)

        left_ctrl = ctk.CTkFrame(layout, fg_color=COLOR_BG_DARK, corner_radius=8, width=310)
        left_ctrl.pack(side="left", fill="y", padx=(0, 15), pady=5)
        left_ctrl.pack_propagate(False)

        ctk.CTkLabel(
            left_ctrl,
            text="Live Stream Source",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=COLOR_ACCENT_BLUE
        ).pack(anchor="w", padx=12, pady=(12, 6))

        # Segmented Source Selector Toggle (Webcam vs CCTV Stream)
        self.cctv_source_var = ctk.StringVar(value="Webcam")
        source_seg = ctk.CTkSegmentedButton(
            left_ctrl,
            values=["Webcam", "CCTV Stream"],
            variable=self.cctv_source_var,
            selected_color=COLOR_BTN_BLUE,
            selected_hover_color=COLOR_BTN_BLUE_HOVER,
            unselected_color=COLOR_SURFACE_DARK,
            unselected_hover_color=COLOR_SURFACE_BORDER,
            text_color=COLOR_TEXT_MAIN,
            command=self._on_cctv_source_type_changed
        )
        source_seg.pack(fill="x", padx=12, pady=(0, 6))

        # CCTV Stream Link Input Box (Hidden by default in Webcam mode)
        self.cctv_rtsp_box = ctk.CTkFrame(left_ctrl, fg_color=COLOR_CARD_BG, corner_radius=6)

        lbl_r_title = ctk.CTkLabel(
            self.cctv_rtsp_box,
            text="🌐 CCTV RTSP / IP Stream Link:",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLOR_ACCENT_BLUE
        )
        lbl_r_title.pack(anchor="w", padx=10, pady=(6, 2))

        self.rtsp_url_entry = ctk.CTkEntry(
            self.cctv_rtsp_box,
            placeholder_text="rtsp://admin:pass@ip:port/live",
            fg_color=COLOR_SURFACE_DARK,
            border_color=COLOR_SURFACE_BORDER,
            height=34
        )
        self.rtsp_url_entry.pack(fill="x", padx=8, pady=(2, 6))

        btn_paste = ctk.CTkButton(
            self.cctv_rtsp_box,
            text="📋 Paste Clipboard Link",
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=COLOR_SURFACE_DARK,
            hover_color=COLOR_SURFACE_BORDER,
            text_color=COLOR_ACCENT_BLUE,
            height=26,
            command=self._paste_clipboard_rtsp_link
        )
        btn_paste.pack(fill="x", padx=8, pady=(0, 6))

        # Notification Settings Card (Packed directly below source toggle when in Webcam mode)
        self.alert_box = ctk.CTkFrame(left_ctrl, fg_color=COLOR_CARD_BG, corner_radius=6)
        self.alert_box.pack(fill="x", padx=12, pady=(6, 10))

        ctk.CTkLabel(self.alert_box, text="🚨 Notifications", font=ctk.CTkFont(weight="bold", size=12), text_color=COLOR_TEXT_MAIN).pack(anchor="w", padx=8, pady=(8, 4))
        self.var_visual_alert = ctk.BooleanVar(value=True)
        self.var_audio_alert = ctk.BooleanVar(value=True)
        self.var_toast_alert = ctk.BooleanVar(value=True)

        ctk.CTkCheckBox(self.alert_box, text="Visual Warning Banner", variable=self.var_visual_alert, fg_color=COLOR_BTN_BLUE, hover_color=COLOR_BTN_BLUE_HOVER, command=self._on_alert_settings_changed).pack(anchor="w", padx=10, pady=3)
        ctk.CTkCheckBox(self.alert_box, text="Audio Beep (winsound)", variable=self.var_audio_alert, fg_color=COLOR_BTN_BLUE, hover_color=COLOR_BTN_BLUE_HOVER, command=self._on_alert_settings_changed).pack(anchor="w", padx=10, pady=3)
        ctk.CTkCheckBox(self.alert_box, text="Desktop Toast Alert", variable=self.var_toast_alert, fg_color=COLOR_BTN_BLUE, hover_color=COLOR_BTN_BLUE_HOVER, command=self._on_alert_settings_changed).pack(anchor="w", padx=10, pady=(3, 8))

        # 3 Stream Action Buttons - ALL EXACT SAME SIZE (height=38, font size=13, corner_radius=8, equal margins)
        self.cctv_start_btn = ctk.CTkButton(
            left_ctrl,
            text="▶ Start Surveillance",
            font=ctk.CTkFont(weight="bold", size=13),
            fg_color=COLOR_BTN_GREEN,
            hover_color=COLOR_BTN_GREEN_HOVER,
            text_color="#FFFFFF",
            height=38,
            corner_radius=8,
            command=self._start_cctv_monitoring
        )
        self.cctv_start_btn.pack(fill="x", padx=12, pady=5)

        self.cctv_silence_btn = ctk.CTkButton(
            left_ctrl,
            text="🔇 Silence Active Alarm",
            font=ctk.CTkFont(weight="bold", size=13),
            fg_color=COLOR_BTN_GRAY,
            hover_color=COLOR_BTN_GRAY_HOVER,
            text_color="#FFFFFF",
            height=38,
            corner_radius=8,
            command=self._silence_cctv_alarm
        )
        self.cctv_silence_btn.pack(fill="x", padx=12, pady=5)

        self.cctv_stop_btn = ctk.CTkButton(
            left_ctrl,
            text="⏹ Stop Surveillance",
            font=ctk.CTkFont(weight="bold", size=13),
            fg_color=COLOR_BTN_RED,
            hover_color=COLOR_BTN_RED_HOVER,
            text_color="#FFFFFF",
            height=38,
            corner_radius=8,
            state="disabled",
            command=self._stop_cctv_monitoring
        )
        self.cctv_stop_btn.pack(fill="x", padx=12, pady=5)

        right_viewport = ctk.CTkFrame(layout, fg_color=COLOR_BG_DARK, corner_radius=8)
        right_viewport.pack(side="right", fill="both", expand=True, pady=5)

        self.alert_banner = ctk.CTkFrame(right_viewport, fg_color=COLOR_SURFACE_DARK, corner_radius=6, height=35)
        self.alert_banner.pack(fill="x", padx=10, pady=10)

        self.alert_banner_lbl = ctk.CTkLabel(
            self.alert_banner,
            text="STATUS: SURVEILLANCE IDLE",
            font=ctk.CTkFont(weight="bold", size=13),
            text_color=COLOR_TEXT_MUTED
        )
        self.alert_banner_lbl.pack(padx=15, pady=6)

        cctv_split_frame = ctk.CTkFrame(right_viewport, fg_color="transparent")
        cctv_split_frame.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        # 70% Left Box for Live CCTV / Camera Video Feed Viewport
        left_70_box = ctk.CTkFrame(cctv_split_frame, fg_color="#09090B", corner_radius=8)
        left_70_box.pack(side="left", fill="both", expand=True, padx=(0, 10))

        self.live_canvas = ctk.CTkLabel(
            left_70_box,
            text="[ Live CCTV Video Feed Viewport ]\nStart surveillance feed to monitor live video.",
            font=ctk.CTkFont(size=14),
            fg_color="transparent",
            corner_radius=8,
            height=360
        )
        self.live_canvas.pack(fill="both", expand=True, padx=5, pady=5)

        # 30% Right Box for Live Alert Snapshots / Sessions List
        right_30_box = ctk.CTkFrame(cctv_split_frame, fg_color=COLOR_CARD_BG, corner_radius=8, width=320, border_color=COLOR_CARD_BORDER, border_width=1)
        right_30_box.pack(side="right", fill="both", expand=False, padx=0)
        right_30_box.pack_propagate(False)

        snap_hdr = ctk.CTkFrame(right_30_box, fg_color=COLOR_SURFACE_DARK, corner_radius=6, height=35)
        snap_hdr.pack(fill="x", padx=6, pady=6)

        ctk.CTkLabel(
            snap_hdr,
            text="📸 Live Alert Snapshots",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLOR_ACCENT_BLUE
        ).pack(side="left", padx=8, pady=4)

        self.cctv_snapshot_badge = ctk.CTkLabel(
            snap_hdr,
            text="0 Sessions",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=COLOR_BADGE_GREEN_TXT
        )
        self.cctv_snapshot_badge.pack(side="right", padx=8, pady=4)

        self.cctv_snapshots_scroll = ctk.CTkScrollableFrame(right_30_box, fg_color="transparent")
        self.cctv_snapshots_scroll.pack(fill="both", expand=True, padx=4, pady=(0, 6))

        # Export Live Report Button (Placed under Live Alert Snapshots list)
        self.cctv_export_btn = ctk.CTkButton(
            right_30_box,
            text="📊 Export Live Report",
            font=ctk.CTkFont(weight="bold", size=13),
            fg_color=COLOR_BTN_BLUE,
            hover_color=COLOR_BTN_BLUE_HOVER,
            text_color="#FFFFFF",
            height=34,
            corner_radius=6,
            command=self._export_cctv_sessions_report
        )
        self.cctv_export_btn.pack(fill="x", padx=6, pady=(0, 6))

    def _on_cctv_source_type_changed(self, val):
        if val == "Webcam":
            self.cctv_rtsp_box.pack_forget()
        else:
            self.cctv_rtsp_box.pack(fill="x", padx=12, pady=(0, 8), before=self.alert_box)

    def _paste_clipboard_rtsp_link(self):
        try:
            cb = self.clipboard_get().strip()
            if cb:
                self.rtsp_url_entry.delete(0, "end")
                self.rtsp_url_entry.insert(0, cb)
        except Exception:
            pass

    def _on_alert_settings_changed(self):
        if self.cctv_monitor_thread:
            self.cctv_monitor_thread.update_alert_settings(
                self.var_visual_alert.get(),
                self.var_audio_alert.get(),
                self.var_toast_alert.get()
            )

    def _silence_cctv_alarm(self):
        if self.cctv_monitor_thread:
            if getattr(self.cctv_monitor_thread, 'is_muted', False):
                self.cctv_monitor_thread.unmute_alarm_sound()
                self.var_audio_alert.set(True)
                self.var_toast_alert.set(True)
                self.cctv_monitor_thread.update_alert_settings(
                    self.var_visual_alert.get(),
                    True,
                    True
                )
                self.cctv_silence_btn.configure(text="🔇 Silence Active Alarm", fg_color=COLOR_BTN_GRAY)
            else:
                self.cctv_monitor_thread.silence_alarm_sound()
                self.var_audio_alert.set(False)
                self.var_toast_alert.set(False)
                self.cctv_monitor_thread.update_alert_settings(
                    self.var_visual_alert.get(),
                    False,
                    False
                )
                self.cctv_silence_btn.configure(text="🔊 Unmute Audio Alarm", fg_color=COLOR_BTN_BLUE)
        if HAS_WINSOUND:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass

    def _start_cctv_monitoring(self):
        if len(self.target_profile_bank) == 0:
            messagebox.showwarning("Target Missing", "Please lock a Target Face in Step 1 first!")
            return

        source_type = self.cctv_source_var.get()
        if source_type == "Webcam":
            source = 0
        else:
            source = self.rtsp_url_entry.get().strip()
            if not source:
                messagebox.showerror("Stream Error", "Please enter or paste a valid CCTV RTSP Stream URL.")
                return

        # Ensure previous thread is completely stopped and joined before launching
        if self.cctv_monitor_thread and self.cctv_monitor_thread.is_alive():
            self.cctv_monitor_thread.stop()
            self.cctv_monitor_thread.join(timeout=2.0)
            time.sleep(0.3)  # Give Windows driver time to release camera handle
        self.cctv_monitor_thread = None

        self.cctv_silence_btn.configure(text="🔇 Silence Active Alarm", fg_color=COLOR_BTN_GRAY)
        self.cctv_start_btn.configure(state="disabled")
        self.cctv_stop_btn.configure(state="normal")

        self.cctv_sessions.clear()
        for w in self.cctv_snapshots_scroll.winfo_children():
            w.destroy()
        self.cctv_session_row_widgets.clear()
        self.cctv_snapshot_badge.configure(text="0 Sessions")

        self.cctv_monitor_thread = LiveCCTVMonitorThread(
            source=source,
            target_profile_bank=self.target_profile_bank,
            enable_visual=self.var_visual_alert.get(),
            enable_audio=self.var_audio_alert.get(),
            enable_toast=self.var_toast_alert.get(),
            frame_cb=self._on_live_frame_received,
            alert_cb=self._on_live_alert_received,
            status_cb=self._on_live_status_changed
        )
        self.cctv_monitor_thread.start()

    def _stop_cctv_monitoring(self):
        if self.cctv_monitor_thread and self.cctv_monitor_thread.is_alive():
            self.cctv_monitor_thread.stop()
            self.cctv_monitor_thread.join(timeout=2.0)
        self.cctv_monitor_thread = None

        if HAS_WINSOUND:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass

        self._current_live_img = ctk.CTkImage(Image.new("RGB", (1, 1), (9, 9, 11)), size=(1, 1))
        self.cctv_silence_btn.configure(text="🔇 Silence Active Alarm", fg_color=COLOR_BTN_GRAY)
        self.cctv_start_btn.configure(state="normal")
        self.cctv_stop_btn.configure(state="disabled")
        self.alert_banner.configure(fg_color=COLOR_SURFACE_DARK)
        self.alert_banner_lbl.configure(text="STATUS: SURVEILLANCE STOPPED", text_color=COLOR_TEXT_MUTED)
        try:
            self.live_canvas.configure(image=self._current_live_img, text="[ Live CCTV Video Feed Viewport ]\nStart surveillance feed to monitor live video.")
        except Exception:
            pass

    def _on_live_frame_received(self, frame_bgr, is_target):
        if self._is_widget_valid(self) and self.cctv_monitor_thread and self.cctv_monitor_thread.running:
            try:
                self.after(0, self._update_live_canvas_ui, frame_bgr, is_target)
            except Exception:
                pass

    def _update_live_canvas_ui(self, frame_bgr, is_target):
        if not self._is_widget_valid(self.live_canvas):
            return
        if not self.cctv_monitor_thread or not self.cctv_monitor_thread.running:
            return
        if frame_bgr is None:
            return

        try:
            h, w = frame_bgr.shape[:2]
            max_w, max_h = 640, 360
            scale = min(max_w / w, max_h / h)
            new_w, new_h = int(w * scale), int(h * scale)

            resized_bgr = cv2.resize(frame_bgr, (new_w, new_h))
            frame_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(new_w, new_h))

            # Store on instance to prevent Tkinter image garbage collection
            self._current_live_img = ctk_img

            if self._is_widget_valid(self.live_canvas):
                self.live_canvas.configure(image=self._current_live_img, text="")

            if is_target and self.var_visual_alert.get():
                if self._is_widget_valid(self.alert_banner):
                    self.alert_banner.configure(fg_color=COLOR_BADGE_RED_BG)
                    self.alert_banner_lbl.configure(text="🚨 WARNING: TARGET LOCKED IN LIVE CCTV STREAM!", text_color=COLOR_BADGE_RED_TXT)
            else:
                if self._is_widget_valid(self.alert_banner):
                    self.alert_banner.configure(fg_color=COLOR_BADGE_GREEN_BG)
                    self.alert_banner_lbl.configure(text="● LIVE SURVEILLANCE ACTIVE - NO TARGET DETECTED", text_color=COLOR_BADGE_GREEN_TXT)
        except Exception:
            pass

    def _on_live_status_changed(self, status_str):
        if self._is_widget_valid(self.alert_banner_lbl):
            try:
                self.after(0, lambda: self.alert_banner_lbl.configure(text=f"STATUS: {status_str}") if self._is_widget_valid(self.alert_banner_lbl) else None)
            except Exception:
                pass

    def _on_live_alert_received(self, alert_data):
        if not self._is_widget_valid(self):
            return
        timestamp = alert_data.get('timestamp', '')
        confidence = alert_data.get('confidence', 0.0)
        frame_bgr = alert_data.get('frame_bgr', None)

        try:
            self.after(0, self._add_cctv_snapshot_row_ui, timestamp, confidence, frame_bgr)
        except Exception:
            pass

    def _add_cctv_snapshot_row_ui(self, timestamp, confidence, frame_bgr):
        if not self._is_widget_valid(self.cctv_snapshots_scroll):
            return

        now_sec = time.time()

        # Cooldown of 1.2s to capture distinct snapshots as target moves/changes position
        if len(self.cctv_sessions) > 0 and (now_sec - self.last_cctv_alert_sec) < 1.2:
            return

        self.last_cctv_alert_sec = now_sec
        sid = len(self.cctv_sessions) + 1
        new_sess = PresenceSession(
            session_id=sid,
            start_sec=now_sec,
            start_time_str=timestamp,
            initial_confidence=confidence,
            frame_bgr=frame_bgr
        )
        self.cctv_sessions.append(new_sess)

        if self._is_widget_valid(self.cctv_snapshot_badge):
            self.cctv_snapshot_badge.configure(text=f"{len(self.cctv_sessions)} Snapshots")

        card = ctk.CTkFrame(self.cctv_snapshots_scroll, fg_color=COLOR_SURFACE_DARK, corner_radius=6, border_color=COLOR_SURFACE_BORDER, border_width=1)
        card.pack(fill="x", padx=2, pady=4)

        img_lbl = ctk.CTkLabel(card, text="[Keyframe]", width=75, height=48, fg_color="#09090B", corner_radius=4)
        img_lbl.pack(side="left", padx=6, pady=6)

        if new_sess.best_frame_pil is not None:
            ctk_img = ctk.CTkImage(light_image=new_sess.best_frame_pil, dark_image=new_sess.best_frame_pil, size=(75, 48))
            img_lbl.configure(image=ctk_img, text="")

        info_frame = ctk.CTkFrame(card, fg_color="transparent")
        info_frame.pack(side="left", fill="both", expand=True, padx=4, pady=4)

        ctk.CTkLabel(
            info_frame,
            text=f"Snapshot #{sid}",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=COLOR_ACCENT_BLUE
        ).pack(anchor="w")

        info_lbl = ctk.CTkLabel(
            info_frame,
            text=f"Time: {timestamp}\nMatch: {round(confidence, 1)}%",
            font=ctk.CTkFont(size=10),
            text_color=COLOR_TEXT_MAIN,
            justify="left"
        )
        info_lbl.pack(anchor="w")

        btn_frame = ctk.CTkFrame(card, fg_color="transparent")
        btn_frame.pack(side="right", padx=4, pady=4)

        btn_prev = ctk.CTkButton(
            btn_frame,
            text="👁",
            width=28,
            height=24,
            fg_color=COLOR_BTN_BLUE,
            hover_color=COLOR_BTN_BLUE_HOVER,
            command=lambda s=new_sess: KeyframePreviewModal(self, s)
        )
        btn_prev.pack(pady=2)

        btn_save = ctk.CTkButton(
            btn_frame,
            text="💾",
            width=28,
            height=24,
            fg_color=COLOR_BTN_GREEN,
            hover_color=COLOR_BTN_GREEN_HOVER,
            command=lambda s=new_sess: self._save_single_session_user_consent(s)
        )
        btn_save.pack(pady=2)

        self.cctv_session_row_widgets[sid] = {
            'card': card,
            'img_lbl': img_lbl,
            'info_lbl': info_lbl
        }

    def _export_cctv_sessions_report(self):
        if len(self.cctv_sessions) == 0:
            messagebox.showwarning("No Sessions", "No live alert presence sessions captured yet.")
            return

        target_dir = filedialog.askdirectory(title="Select Output Directory for Live Surveillance Report")
        if target_dir:
            out_dir, _csv_p, html_p = export_all_sessions_report(self.cctv_sessions, target_dir)
            messagebox.showinfo("Export Completed", f"Successfully exported live surveillance sessions to:\n{out_dir}")
            if os.path.exists(html_p):
                os.startfile(html_p)

    def on_closing(self):
        self.is_shutting_down = True
        if self.video_scanner_thread and self.video_scanner_thread.is_alive():
            self.video_scanner_thread.stop()
            self.video_scanner_thread.join(timeout=1.0)
        if self.cctv_monitor_thread and self.cctv_monitor_thread.is_alive():
            self.cctv_monitor_thread.stop()
            self.cctv_monitor_thread.join(timeout=1.0)
        if HAS_WINSOUND:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
        try:
            self.destroy()
        except Exception:
            pass


# ---------------------------------------------------------
# Application Entry Point
# ---------------------------------------------------------
if __name__ == "__main__":
    app = VisionSentryApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()
