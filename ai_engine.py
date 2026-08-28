"""
VisionSentry AI - Deep Neural AI Engine (Direct Frame Seeking Speed Acceleration)
Author: Senior AI Surveillance Architecture
Description: SFace 128-D Deep Neural Recognition, Multi-Pose Profile Bank, AI adaptive thresholding,
             and direct frame seeking acceleration for true sub-second 1 Min/Sec scanning.
"""

import os
import sys
import site
import shutil
import urllib.request

os.environ["OPENCV_LOG_LEVEL"] = "OFF"
import cv2
if hasattr(cv2, 'utils') and hasattr(cv2.utils, 'logging'):
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except Exception:
        pass

import time
import csv
import threading
from datetime import datetime
import numpy as np
from PIL import Image

# Audio alert for Windows
try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

# Desktop Toast Notifications
try:
    from plyer import notification
    HAS_PLYER = True
except ImportError:
    HAS_PLYER = False

import json
import hashlib

# Workspace Directories
EXPORTS_DIR = os.path.join(os.getcwd(), "exports")
MODELS_DIR = os.path.join(os.getcwd(), "models")
SECURITY_CONFIG_PATH = os.path.join(MODELS_DIR, "security_config.json")
os.makedirs(EXPORTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def get_security_config():
    if os.path.exists(SECURITY_CONFIG_PATH):
        try:
            with open(SECURITY_CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    default_cfg = {
        "pin_hash": hashlib.sha256("1234".encode()).hexdigest(),
        "pin_enabled": True
    }
    save_security_config("1234", True)
    return default_cfg


def save_security_config(pin_str, pin_enabled=True):
    os.makedirs(MODELS_DIR, exist_ok=True)
    cfg = {
        "pin_hash": hashlib.sha256(pin_str.encode()).hexdigest(),
        "pin_enabled": pin_enabled
    }
    with open(SECURITY_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def verify_security_pin(input_pin):
    cfg = get_security_config()
    input_hash = hashlib.sha256(input_pin.encode()).hexdigest()
    return input_hash == cfg.get("pin_hash", "")


def get_model_path(model_filename, download_url):
    local_path = os.path.join(MODELS_DIR, model_filename)
    if os.path.exists(local_path) and os.path.getsize(local_path) > 10000:
        return local_path

    try:
        urllib.request.urlretrieve(download_url, local_path)
        if os.path.exists(local_path) and os.path.getsize(local_path) > 10000:
            return local_path
    except Exception:
        pass

    return local_path


def get_cascade_path(xml_filename="haarcascade_frontalface_default.xml"):
    local_path = os.path.join(MODELS_DIR, xml_filename)
    if os.path.exists(local_path) and os.path.getsize(local_path) > 1000:
        return local_path

    search_dirs = []
    if hasattr(cv2, 'data') and hasattr(cv2.data, 'haarcascades'):
        search_dirs.append(cv2.data.haarcascades)

    search_dirs.append(r"C:\Users\Ayush\AppData\Local\Programs\Python\Python313\Lib\site-packages\cv2\data")
    search_dirs.append(os.path.join(sys.prefix, "Lib", "site-packages", "cv2", "data"))

    try:
        for sp in site.getsitepackages() + [site.getusersitepackages()]:
            search_dirs.append(os.path.join(sp, "cv2", "data"))
    except Exception:
        pass

    for s_dir in search_dirs:
        if s_dir and os.path.exists(s_dir):
            candidate = os.path.join(s_dir, xml_filename)
            if os.path.exists(candidate) and os.path.getsize(candidate) > 1000:
                try:
                    shutil.copy(candidate, local_path)
                    return local_path
                except Exception:
                    return candidate

    url = f"https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/{xml_filename}"
    try:
        urllib.request.urlretrieve(url, local_path)
        if os.path.exists(local_path) and os.path.getsize(local_path) > 1000:
            return local_path
    except Exception:
        pass

    return local_path


def is_valid_face_candidate(crop_bgr, is_video_mode=False, is_cctv_mode=False):
    if crop_bgr is None or crop_bgr.size == 0:
        return False

    h, w = crop_bgr.shape[:2]

    aspect_ratio = h / float(w)
    if aspect_ratio < 0.50 or aspect_ratio > 2.00:
        return False

    min_dim = 10 if is_cctv_mode else 14
    if w < min_dim or h < min_dim:
        return False

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    min_var = 1.5 if is_cctv_mode else 3.0
    if variance < min_var:
        return False

    ycrcb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2YCrCb)
    skin_mask = cv2.inRange(ycrcb, np.array([0, 120, 60]), np.array([255, 185, 140]))
    skin_ratio = np.count_nonzero(skin_mask) / float(w * h)

    min_skin = 0.02 if is_cctv_mode else 0.03
    if skin_ratio < min_skin:
        return False

    return True


class PresenceSession:
    def __init__(self, session_id, start_sec, start_time_str, initial_confidence, frame_bgr):
        self.session_id = session_id
        self.start_sec = start_sec
        self.end_sec = start_sec
        self.start_time_str = start_time_str
        self.end_time_str = start_time_str
        
        self.max_confidence = initial_confidence
        self.matched_frames_count = 1
        
        self.best_frame_bgr = frame_bgr.copy() if frame_bgr is None or isinstance(frame_bgr, np.ndarray) else frame_bgr
        self.best_frame_pil = None
        self._update_pil_image()

    def _update_pil_image(self):
        if self.best_frame_bgr is not None and isinstance(self.best_frame_bgr, np.ndarray):
            rgb = cv2.cvtColor(self.best_frame_bgr, cv2.COLOR_BGR2RGB)
            self.best_frame_pil = Image.fromarray(rgb)

    def update(self, current_sec, current_time_str, confidence, frame_bgr):
        self.end_sec = current_sec
        self.end_time_str = current_time_str
        self.matched_frames_count += 1

        if confidence > self.max_confidence:
            self.max_confidence = confidence
            if frame_bgr is not None and isinstance(frame_bgr, np.ndarray):
                self.best_frame_bgr = frame_bgr.copy()
                self._update_pil_image()

    @property
    def duration_sec(self):
        return round(max(0.0, self.end_sec - self.start_sec), 1)

    def to_dict(self):
        return {
            'session_id': self.session_id,
            'start_time': self.start_time_str,
            'end_time': self.end_time_str,
            'duration_sec': f"{self.duration_sec}s",
            'max_confidence': f"{round(self.max_confidence, 1)}%",
            'matched_frames': self.matched_frames_count
        }


class FaceEngine:
    def __init__(self):
        default_xml = get_cascade_path("haarcascade_frontalface_default.xml")
        alt2_xml = get_cascade_path("haarcascade_frontalface_alt2.xml")
        profile_xml = get_cascade_path("haarcascade_profileface.xml")
        eye_xml = get_cascade_path("haarcascade_eye.xml")

        self.face_cascade = cv2.CascadeClassifier(default_xml)
        self.face_cascade_alt = cv2.CascadeClassifier(alt2_xml)
        self.profile_cascade = cv2.CascadeClassifier(profile_xml)
        self.eye_cascade = cv2.CascadeClassifier(eye_xml)

        # 1. SFace Recognizer Model
        sface_url = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
        sface_path = get_model_path("face_recognition_sface.onnx", sface_url)

        self.sface_recognizer = None
        if hasattr(cv2, 'FaceRecognizerSF') and os.path.exists(sface_path):
            try:
                self.sface_recognizer = cv2.FaceRecognizerSF.create(sface_path, "")
            except Exception:
                self.sface_recognizer = None

        # 2. ONNX Deep Neural RFB-320 Face Detector
        rfb_url = "https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/raw/master/models/onnx/version-RFB-320.onnx"
        rfb_path = get_model_path("version-RFB-320.onnx", rfb_url)
        self.rfb_net = None
        if os.path.exists(rfb_path) and hasattr(cv2, 'dnn'):
            try:
                self.rfb_net = cv2.dnn.readNetFromONNX(rfb_path)
            except Exception:
                self.rfb_net = None

        self.ai_adaptive_raw_threshold = 0.42
        self.ai_threshold_info = {
            'raw_threshold': 0.42,
            'quality_score': 80.0,
            'quality_label': 'Default AI Threshold',
            'details': 'Standard threshold'
        }

    def verify_face_structure(self, crop_bgr, is_video_mode=False, is_cctv_mode=False):
        if not is_valid_face_candidate(crop_bgr, is_video_mode=is_video_mode, is_cctv_mode=is_cctv_mode):
            return False

        if not is_video_mode and not is_cctv_mode:
            h, w = crop_bgr.shape[:2]
            gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

            has_eyes = False
            if not self.eye_cascade.empty():
                eyes = self.eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=2, minSize=(6, 6))
                if len(eyes) > 0:
                    has_eyes = True

            if not has_eyes:
                if self.sface_recognizer is not None:
                    feat = self.extract_embedding(crop_bgr)
                    if feat is None or float(np.std(feat)) < 0.005:
                        return False
                else:
                    upper_region = gray[0:int(h * 0.65), :]
                    if upper_region.size == 0 or cv2.Laplacian(upper_region, cv2.CV_64F).var() < 10.0:
                        return False

        return True

    def detect_faces(self, image_bgr, is_video_mode=False, is_cctv_mode=False):
        if image_bgr is None or image_bgr.size == 0:
            return []

        h_img, w_img = image_bgr.shape[:2]
        detected = []

        # 1. Primary ONNX Deep Neural Detector (version-RFB-320) for Ultra-Sensitive Multi-Angle & Small Face Detection
        if self.rfb_net is not None:
            try:
                blob = cv2.dnn.blobFromImage(cv2.resize(image_bgr, (320, 240)), 1.0 / 127.5, (320, 240), (127.5, 127.5, 127.5))
                self.rfb_net.setInput(blob)
                scores, boxes = self.rfb_net.forward(self.rfb_net.getUnconnectedOutLayersNames())
                face_scores = scores[0, :, 1]
                conf_t = 0.18 if is_cctv_mode else (0.28 if is_video_mode else 0.45)
                valid_idx = np.where(face_scores > conf_t)[0]

                boxes_list = []
                conf_list = []
                for idx in valid_idx:
                    box = boxes[0, idx]
                    x1 = max(0, int(box[0] * w_img))
                    y1 = max(0, int(box[1] * h_img))
                    x2 = min(w_img, int(box[2] * w_img))
                    y2 = min(h_img, int(box[3] * h_img))
                    w = max(1, x2 - x1)
                    h = max(1, y2 - y1)
                    boxes_list.append([x1, y1, w, h])
                    conf_list.append(float(face_scores[idx]))

                indices = cv2.dnn.NMSBoxes(boxes_list, conf_list, conf_t, 0.3)
                if len(indices) > 0:
                    for i in indices:
                        idx = i[0] if isinstance(i, (list, tuple, np.ndarray)) else i
                        x, y, w, h = boxes_list[idx]
                        pad_x = int(w * 0.1)
                        pad_y = int(h * 0.1)
                        x1 = max(0, x - pad_x)
                        y1 = max(0, y - pad_y)
                        x2 = min(w_img, x + w + pad_x)
                        y2 = min(h_img, y + h + pad_y)
                        crop = image_bgr[y1:y2, x1:x2]

                        if self.verify_face_structure(crop, is_video_mode=(is_video_mode or is_cctv_mode), is_cctv_mode=is_cctv_mode):
                            detected.append({
                                'box': (x, y, w, h),
                                'padded_box': (x1, y1, x2 - x1, y2 - y1),
                                'crop': crop
                            })
                    if len(detected) > 0:
                        return detected
            except Exception:
                detected = []

        # 2. Fallback Multi-Scale Face Detection Pipeline (Small & Profile Invariant)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray_eq = cv2.equalizeHist(gray)

        min_sz = (10, 10) if is_cctv_mode else ((16, 16) if is_video_mode else (22, 22))
        min_n = 2 if is_cctv_mode else (3 if is_video_mode else 6)
        scale = 1.04 if (is_cctv_mode or is_video_mode) else 1.05

        faces = ()
        if not self.face_cascade.empty():
            faces = self.face_cascade.detectMultiScale(
                gray_eq, scaleFactor=scale, minNeighbors=min_n, minSize=min_sz
            )

        if len(faces) == 0 and not self.face_cascade_alt.empty():
            faces = self.face_cascade_alt.detectMultiScale(
                gray_eq, scaleFactor=scale, minNeighbors=max(2, min_n - 1), minSize=min_sz
            )

        if len(faces) == 0 and not self.profile_cascade.empty():
            faces = self.profile_cascade.detectMultiScale(
                gray_eq, scaleFactor=scale, minNeighbors=max(2, min_n - 1), minSize=min_sz
            )

        for (x, y, w, h) in faces:
            pad_x = int(w * 0.1)
            pad_y = int(h * 0.1)

            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(w_img, x + w + pad_x)
            y2 = min(h_img, y + h + pad_y)

            crop = image_bgr[y1:y2, x1:x2]

            if not self.verify_face_structure(crop, is_video_mode=(is_video_mode or is_cctv_mode), is_cctv_mode=is_cctv_mode):
                continue

            detected.append({
                'box': (x, y, w, h),
                'padded_box': (x1, y1, x2 - x1, y2 - y1),
                'crop': crop
            })

        return detected

    def extract_embedding(self, face_crop):
        if face_crop is None or face_crop.size == 0:
            return None

        if self.sface_recognizer is not None:
            try:
                resized_112 = cv2.resize(face_crop, (112, 112))
                h, w = face_crop.shape[:2]
                if h < 55 or w < 55:
                    gaussian = cv2.GaussianBlur(resized_112, (0, 0), 1.5)
                    resized_112 = cv2.addWeighted(resized_112, 1.4, gaussian, -0.4, 0)

                feat = self.sface_recognizer.feature(resized_112)
                return feat
            except Exception:
                pass

        resized = cv2.resize(face_crop, (128, 128))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        spatial_grid = cv2.resize(gray, (32, 32)).flatten().astype(np.float32)

        sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(sobelx, sobely)
        grad_grid = cv2.resize(magnitude, (16, 16)).flatten().astype(np.float32)

        raw_vector = np.hstack([spatial_grid, grad_grid])
        norm = np.linalg.norm(raw_vector)
        return (raw_vector / norm) if norm > 0 else raw_vector

    def create_target_profile_bank(self, target_crop):
        if target_crop is None or target_crop.size == 0:
            return []

        h, w = target_crop.shape[:2]
        profile_bank = []

        # 1. Base Frontal Embedding
        emb_front = self.extract_embedding(target_crop)
        if emb_front is not None:
            profile_bank.append(emb_front)

        # 2. Mirror Symmetrical Flip (Left <-> Right Profile Inversion)
        flipped_crop = cv2.flip(target_crop, 1)
        emb_flip = self.extract_embedding(flipped_crop)
        if emb_flip is not None:
            profile_bank.append(emb_flip)

        # 3. Rotation Left (-12° Tilt Invariance)
        M_left = cv2.getRotationMatrix2D((w // 2, h // 2), 12, 1.0)
        crop_left = cv2.warpAffine(target_crop, M_left, (w, h))
        emb_left = self.extract_embedding(crop_left)
        if emb_left is not None:
            profile_bank.append(emb_left)

        # 4. Rotation Right (+12° Tilt Invariance)
        M_right = cv2.getRotationMatrix2D((w // 2, h // 2), -12, 1.0)
        crop_right = cv2.warpAffine(target_crop, M_right, (w, h))
        emb_right = self.extract_embedding(crop_right)
        if emb_right is not None:
            profile_bank.append(emb_right)

        # 5. CLAHE Adaptive Contrast (For Low-Light CCTV / Night Vision Invariance)
        lab = cv2.cvtColor(target_crop, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl_chan = clahe.apply(l_chan)
        crop_clahe = cv2.cvtColor(cv2.merge((cl_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
        emb_clahe = self.extract_embedding(crop_clahe)
        if emb_clahe is not None:
            profile_bank.append(emb_clahe)

        return profile_bank

    def calculate_ai_adaptive_threshold(self, target_crop, profile_bank):
        """
        Analyzes target photo quality & multi-pose embedding variance to calculate
        the optimal dynamic raw cosine decision threshold.
        """
        if target_crop is None or len(profile_bank) == 0:
            return {
                'raw_threshold': 0.42,
                'quality_score': 80.0,
                'quality_label': 'Standard Quality',
                'details': 'Default threshold applied'
            }

        h, w = target_crop.shape[:2]
        gray = cv2.cvtColor(target_crop, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        sharpness_score = float(np.clip(laplacian_var / 150.0, 0.2, 1.0))
        res_score = float(np.clip(min(w, h) / 120.0, 0.3, 1.0))
        contrast_std = float(np.std(gray))
        contrast_score = float(np.clip(contrast_std / 50.0, 0.4, 1.0))

        base_emb = profile_bank[0]
        similarities = []
        for other_emb in profile_bank[1:]:
            sim = self.compute_similarity(base_emb, other_emb)
            similarities.append(sim)
        mean_profile_sim = float(np.mean(similarities)) if len(similarities) > 0 else 0.85

        quality_index = 0.35 * res_score + 0.30 * sharpness_score + 0.15 * contrast_score + 0.20 * mean_profile_sim
        quality_pct = round(float(np.clip(quality_index * 100.0, 50.0, 99.0)), 1)

        adaptive_threshold = 0.36 + (quality_index * 0.12)
        adaptive_threshold = round(float(np.clip(adaptive_threshold, 0.36, 0.50)), 3)

        if quality_pct >= 85:
            label = "HD Crisp Profile (Strict AI Threshold)"
        elif quality_pct >= 70:
            label = "Standard Profile (Balanced AI Threshold)"
        else:
            label = "Low-Res / Angled (High Recall AI Threshold)"

        self.ai_adaptive_raw_threshold = adaptive_threshold
        self.ai_threshold_info = {
            'raw_threshold': adaptive_threshold,
            'quality_score': quality_pct,
            'quality_label': label,
            'details': f"Res: {w}x{h} | Blur: {int(laplacian_var)} | Profile Variance: {round(mean_profile_sim, 2)}"
        }

        return self.ai_threshold_info

    def compute_similarity(self, emb1, emb2):
        if emb1 is None or emb2 is None:
            return 0.0

        if self.sface_recognizer is not None and isinstance(emb1, np.ndarray) and emb1.shape == (1, 128):
            try:
                raw_score = float(self.sface_recognizer.match(emb1, emb2, cv2.FaceRecognizerSF_FR_COSINE))
                return raw_score
            except Exception:
                pass

        dot_prod = np.dot(emb1.flatten(), emb2.flatten())
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(dot_prod / (norm1 * norm2))

    def evaluate_target_match(self, candidate_crop, target_profile_bank, is_video_mode=False, is_cctv_mode=False):
        if candidate_crop is None or len(target_profile_bank) == 0:
            return False, 0.0

        candidate_emb = self.extract_embedding(candidate_crop)
        if candidate_emb is None:
            return False, 0.0

        best_raw_score = -1.0
        for target_emb in target_profile_bank:
            score = self.compute_similarity(candidate_emb, target_emb)
            if score > best_raw_score:
                best_raw_score = score

        # Target matching threshold:
        # Live CCTV & Webcam feeds use ultra-minimum AI threshold (0.34 or AI adaptive - 0.06) to catch very small & distant target faces
        if is_cctv_mode:
            threshold = max(0.32, float(self.ai_adaptive_raw_threshold) - 0.06)
        else:
            threshold = self.ai_adaptive_raw_threshold

        if best_raw_score < threshold:
            return False, 0.0

        normalized_pct = 80.0 + ((best_raw_score - threshold) / (1.0 - threshold)) * 19.9
        formatted_pct = round(float(np.clip(normalized_pct, 80.0, 99.9)), 1)

        return True, formatted_pct


class VideoScannerThread(threading.Thread):
    """
    Analyzes video with direct frame seeking acceleration for true 1 Min/Sec scanning speed.
    """
    def __init__(self, video_path, target_profile_bank, speed_multiplier=60.0,
                 gap_tolerance_sec=5.0, progress_cb=None, session_cb=None,
                 complete_cb=None, error_cb=None):
        super().__init__(daemon=True)
        self.video_path = video_path
        self.target_profile_bank = target_profile_bank
        self.speed_multiplier = max(1.0, float(speed_multiplier))
        self.gap_tolerance_sec = float(gap_tolerance_sec)

        self.progress_cb = progress_cb
        self.session_cb = session_cb
        self.complete_cb = complete_cb
        self.error_cb = error_cb

        self.engine = FaceEngine()
        self.stop_requested = False
        
        self.sessions = []
        self.active_session = None
        self.last_match_sec = -999.0

    def stop(self):
        self.stop_requested = True

    def run(self):
        try:
            if not os.path.exists(self.video_path):
                if self.error_cb:
                    self.error_cb(f"Video file not found: {self.video_path}")
                return

            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                if self.error_cb:
                    self.error_cb("Failed to open video file.")
                return

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                fps = 25.0

            # Calculate Direct Seeking Stride:
            # For 60x Hyper Speed (1 Min / Sec), jump by 2 seconds of video per sample (frame_skip = int(fps * 2.0))
            # For 120x Ultra Speed (2 Min / Sec), jump by 4 seconds of video per sample
            if self.speed_multiplier >= 120.0:
                frame_skip = max(1, int(round(fps * 4.0)))
            elif self.speed_multiplier >= 60.0:
                frame_skip = max(1, int(round(fps * 2.0)))
            elif self.speed_multiplier >= 30.0:
                frame_skip = max(1, int(round(fps * 1.0)))
            elif self.speed_multiplier >= 15.0:
                frame_skip = max(1, int(round(fps * 0.5)))
            else:
                frame_skip = max(1, int(round(fps * 0.2)))

            frame_idx = 0
            session_counter = 0

            while frame_idx < total_frames and not self.stop_requested:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                current_sec = frame_idx / fps
                time_str = str(datetime.utcfromtimestamp(current_sec).strftime('%H:%M:%S'))

                detected_faces = self.engine.detect_faces(frame, is_video_mode=True)

                for face_data in detected_faces:
                    crop = face_data['crop']
                    box = face_data['box']

                    is_target, similarity_pct = self.engine.evaluate_target_match(crop, self.target_profile_bank, is_video_mode=True)

                    if is_target:
                        annotated = frame.copy()
                        x, y, w, h = box
                        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        label_str = f"TARGET LOCKED: {similarity_pct}% | {time_str}"
                        (tw, th), _ = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                        cv2.rectangle(annotated, (x, max(0, y - th - 10)), (x + tw + 10, max(0, y)), (0, 180, 0), -1)
                        cv2.putText(annotated, label_str, (x + 5, max(0, y - 5)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

                        if self.active_session is None:
                            session_counter += 1
                            self.active_session = PresenceSession(
                                session_id=session_counter,
                                start_sec=current_sec,
                                start_time_str=time_str,
                                initial_confidence=similarity_pct,
                                frame_bgr=annotated
                            )
                            self.sessions.append(self.active_session)
                            if self.session_cb:
                                self.session_cb(self.active_session, is_new=True)
                        else:
                            gap = current_sec - self.last_match_sec
                            if gap <= self.gap_tolerance_sec:
                                self.active_session.update(current_sec, time_str, similarity_pct, annotated)
                                if self.session_cb:
                                    self.session_cb(self.active_session, is_new=False)
                            else:
                                session_counter += 1
                                self.active_session = PresenceSession(
                                    session_id=session_counter,
                                    start_sec=current_sec,
                                    start_time_str=time_str,
                                    initial_confidence=similarity_pct,
                                    frame_bgr=annotated
                                )
                                self.sessions.append(self.active_session)
                                if self.session_cb:
                                    self.session_cb(self.active_session, is_new=True)

                        self.last_match_sec = current_sec

                if self.active_session is not None and (current_sec - self.last_match_sec > self.gap_tolerance_sec):
                    self.active_session = None

                progress_pct = (frame_idx / total_frames) if total_frames > 0 else 0.0
                if self.progress_cb:
                    self.progress_cb(progress_pct, frame_idx, total_frames, len(self.sessions), time_str)

                # Direct Seek Step
                frame_idx += frame_skip

            cap.release()
        finally:
            if self.complete_cb:
                self.complete_cb(self.sessions, was_stopped=self.stop_requested)


def ensure_alert_wav_exists():
    wav_path = os.path.join(MODELS_DIR, "alert.wav")
    if not os.path.exists(wav_path):
        try:
            import wave, math, struct
            sample_rate = 44100
            duration = 0.20
            freq = 1200.0
            num_samples = int(sample_rate * duration)
            with wave.open(wav_path, 'w') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                for i in range(num_samples):
                    env = min(1.0, i / (sample_rate * 0.02)) * min(1.0, (num_samples - i) / (sample_rate * 0.02))
                    val = int(32767.0 * env * math.sin(2.0 * math.pi * freq * i / sample_rate))
                    wav_file.writeframes(struct.pack('<h', val))
        except Exception:
            pass
    return wav_path


class AlarmPlayer:
    """
    Thread-safe Alarm Player using native Windows asynchronous sound loop (SND_ASYNC).
    Zero thread flooding and 0-millisecond instant audio purge on stop/silence.
    """
    def __init__(self):
        self.is_playing = False
        self._lock = threading.Lock()
        self.wav_path = ensure_alert_wav_exists()

    def start_alarm(self):
        with self._lock:
            if self.is_playing:
                return
            self.is_playing = True
            if HAS_WINSOUND:
                try:
                    if os.path.exists(self.wav_path):
                        winsound.PlaySound(self.wav_path, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP)
                    else:
                        winsound.PlaySound("SystemExclamation", winsound.SND_ALIAS | winsound.SND_ASYNC | winsound.SND_LOOP)
                except Exception:
                    pass

    def stop_alarm(self):
        with self._lock:
            if not self.is_playing:
                if HAS_WINSOUND:
                    try:
                        winsound.PlaySound(None, winsound.SND_PURGE)
                    except Exception:
                        pass
                return
            self.is_playing = False
            if HAS_WINSOUND:
                try:
                    winsound.PlaySound(None, winsound.SND_PURGE)
                except Exception:
                    pass


class LiveCCTVMonitorThread(threading.Thread):
    def __init__(self, source, target_profile_bank,
                 enable_visual=True, enable_audio=True, enable_toast=True,
                 frame_cb=None, alert_cb=None, status_cb=None):
        super().__init__(daemon=True)
        self.source = source
        self.bank_lock = threading.Lock()
        with self.bank_lock:
            self.target_profile_bank = list(target_profile_bank)

        self.enable_visual = enable_visual
        self.enable_audio = enable_audio
        self.enable_toast = enable_toast

        self.frame_cb = frame_cb
        self.alert_cb = alert_cb
        self.status_cb = status_cb

        self.engine = FaceEngine()
        self.running = True
        self.is_muted = False
        self.audio_stop_event = threading.Event()
        self.last_toast_time = 0.0
        self.cap = None
        self.alarm_player = AlarmPlayer()

    def update_target_bank(self, new_bank):
        with self.bank_lock:
            self.target_profile_bank = list(new_bank)

    def update_alert_settings(self, visual, audio, toast):
        self.enable_visual = visual
        self.enable_audio = audio
        self.enable_toast = toast
        if not audio:
            self.silence_alarm_sound()

    def stop(self):
        self.running = False
        self.audio_stop_event.set()
        self.silence_alarm_sound()
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass

    def trigger_alarm_sound(self):
        if self.running and self.enable_audio and not self.is_muted and not self.audio_stop_event.is_set():
            self.alarm_player.start_alarm()

    def stop_alarm_sound(self):
        self.alarm_player.stop_alarm()

    def silence_alarm_sound(self):
        self.is_muted = True
        self.alarm_player.stop_alarm()

    def unmute_alarm_sound(self):
        self.is_muted = False

    def _trigger_toast_alert(self, message):
        if not self.running or self.is_muted or self.audio_stop_event.is_set():
            return
        now = time.time()
        if HAS_PLYER and self.enable_toast and (now - self.last_toast_time > 10.0):
            self.last_toast_time = now
            try:
                notification.notify(
                    title="VisionSentry AI - TARGET LOCKED!",
                    message=message,
                    app_name="VisionSentry AI",
                    timeout=3
                )
            except Exception:
                pass

    def run(self):
        reconnect_attempts = 0

        try:
            while self.running and not self.audio_stop_event.is_set():
                if self.status_cb:
                    self.status_cb(f"Connecting to feed: {self.source}...")

                source_val = self.source
                if isinstance(source_val, str) and source_val.isdigit():
                    source_val = int(source_val)

                if isinstance(source_val, int):
                    self.cap = cv2.VideoCapture(source_val, cv2.CAP_DSHOW)
                    if not self.cap.isOpened():
                        self.cap = cv2.VideoCapture(source_val, cv2.CAP_MSMF)
                    if not self.cap.isOpened():
                        self.cap = cv2.VideoCapture(source_val)
                else:
                    self.cap = cv2.VideoCapture(source_val)
                    if not self.cap.isOpened():
                        time.sleep(0.3)
                        self.cap = cv2.VideoCapture(source_val)

                if not self.cap.isOpened():
                    reconnect_attempts += 1
                    if self.status_cb:
                        self.status_cb(f"Connection lost. Reconnecting ({reconnect_attempts})...")
                    time.sleep(1.2)
                    continue

                if self.status_cb:
                    self.status_cb("CONNECTED & MONITORING")

                reconnect_attempts = 0

                while self.running and not self.audio_stop_event.is_set() and self.cap.isOpened():
                    ret, frame = self.cap.read()
                    if not ret or frame is None:
                        if self.status_cb and self.running:
                            self.status_cb("Feed dropped. Reconnecting...")
                        break

                    now_str = datetime.now().strftime("%H:%M:%S")
                    detected_faces = self.engine.detect_faces(frame, is_cctv_mode=True)
                    is_target_detected = False

                    with self.bank_lock:
                        current_bank = list(self.target_profile_bank)

                    for face_data in detected_faces:
                        box = face_data['box']
                        crop = face_data['crop']

                        is_target, similarity_pct = self.engine.evaluate_target_match(crop, current_bank, is_cctv_mode=True)
                        x, y, w, h = box

                        if is_target:
                            is_target_detected = True
                            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
                            label_str = f"TARGET LOCKED: {similarity_pct}%"
                            cv2.rectangle(frame, (x, max(0, y - 25)), (x + w + 20, max(0, y)), (0, 200, 0), -1)
                            cv2.putText(frame, label_str, (x + 5, max(0, y - 5)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                            if self.running and not self.audio_stop_event.is_set():
                                self.trigger_alarm_sound()
                                self._trigger_toast_alert(f"Target locked in stream ({similarity_pct}%) at {now_str}")

                            if self.alert_cb and self.running:
                                self.alert_cb({
                                    'timestamp': now_str,
                                    'confidence': similarity_pct,
                                    'frame_bgr': frame.copy()
                                })

                    if not is_target_detected:
                        self.stop_alarm_sound()

                    if self.frame_cb and self.running and not self.audio_stop_event.is_set():
                        self.frame_cb(frame, is_target_detected)

                    time.sleep(0.03)

                if self.cap is not None:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                if self.running:
                    time.sleep(0.5)
        finally:
            self.silence_alarm_sound()
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass


def save_single_snapshot(session, target_filepath):
    if session is None or session.best_frame_bgr is None:
        return False
    cv2.imwrite(target_filepath, session.best_frame_bgr)
    return True


def export_all_sessions_report(sessions, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    snapshots_dir = os.path.join(output_dir, "snapshots")
    os.makedirs(snapshots_dir, exist_ok=True)

    saved_paths = {}
    for s in sessions:
        snap_filename = f"session_{s.session_id}_keyframe.jpg"
        snap_path = os.path.join(snapshots_dir, snap_filename)
        if s.best_frame_bgr is not None:
            cv2.imwrite(snap_path, s.best_frame_bgr)
        saved_paths[s.session_id] = snap_path

    csv_path = os.path.join(output_dir, "presence_sessions_summary.csv")
    fieldnames = ['session_id', 'start_time', 'end_time', 'duration_sec', 'max_confidence', 'matched_frames', 'snapshot_path']
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in sessions:
            row = s.to_dict()
            row['snapshot_path'] = saved_paths.get(s.session_id, "")
            writer.writerow(row)

    html_path = os.path.join(output_dir, "presence_sessions_report.html")
    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <title>VisionSentry AI - Presence Session Report</title>
    <style>
        body {{ font-family: 'Segoe UI', Arial, sans-serif; background-color: #0f172a; color: #f8fafc; padding: 20px; }}
        h1 {{ color: #00f0ff; border-bottom: 2px solid #00f0ff; padding-bottom: 10px; }}
        .meta {{ font-size: 14px; color: #94a3b8; margin-bottom: 20px; }}
        table {{ width: 100%; border-collapse: collapse; background-color: #1e293b; border-radius: 8px; overflow: hidden; }}
        th, td {{ padding: 12px 15px; text-align: left; border-bottom: 1px solid #334155; }}
        th {{ background-color: #0f172a; color: #00ff66; }}
        tr:hover {{ background-color: #334155; }}
        .badge {{ background-color: #16a34a; color: white; padding: 4px 8px; border-radius: 4px; font-weight: bold; }}
        img {{ border-radius: 4px; border: 1px solid #00f0ff; max-width: 140px; }}
    </style>
</head>
<body>
    <h1>VisionSentry AI - Target Presence Session Summary</h1>
    <div class="meta">
        <p><strong>Report Generated:</strong> {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
        <p><strong>Total Target Sessions Detected:</strong> {len(sessions)}</p>
    </div>
    <table>
        <thead>
            <tr>
                <th>Session #</th>
                <th>Start Time</th>
                <th>End Time</th>
                <th>Duration</th>
                <th>Max Confidence</th>
                <th>Matched Frames</th>
                <th>Keyframe Preview</th>
            </tr>
        </thead>
        <tbody>
    """
    for s in sessions:
        snap_path = saved_paths.get(s.session_id, "")
        rel_snap = os.path.relpath(snap_path, output_dir).replace('\\', '/')
        html_content += f"""
            <tr>
                <td><strong>Session #{s.session_id}</strong></td>
                <td>{s.start_time_str}</td>
                <td>{s.end_time_str}</td>
                <td>{s.duration_sec}s</td>
                <td><span class="badge">{round(s.max_confidence, 1)}%</span></td>
                <td>{s.matched_frames_count}</td>
                <td><a href="{rel_snap}" target="_blank"><img src="{rel_snap}" alt="Keyframe"/></a></td>
            </tr>
        """

    html_content += """
        </tbody>
    </table>
</body>
</html>
    """

    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    return output_dir, csv_path, html_path
