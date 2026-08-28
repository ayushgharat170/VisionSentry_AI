# 🛡️ VisionSentry AI — Deep Neural Surveillance & Target Tracking System

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![GUI](https://img.shields.io/badge/GUI-CustomTkinter-darkgreen.svg)](https://github.com/TomSchimansky/CustomTkinter)
[![Computer Vision](https://img.shields.io/badge/Computer%20Vision-OpenCV%20%7C%20DNN-orange.svg)](https://opencv.org/)
[![Model](https://img.shields.io/badge/Deep%20Learning-SFace%20128--D%20%7C%20RFB--320-purple.svg)](https://github.com/opencv/opencv_zoo)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

**VisionSentry AI** is a state-of-the-art AI-powered facial surveillance, target identification, and presence auditing platform. Engineered for law enforcement, physical security, and automated video intelligence, VisionSentry AI combines **128-Dimensional Deep Neural Face Embeddings (SFace)** with ultra-fast frame-seeking acceleration to analyze offline video feeds and live CCTV / RTSP camera streams in sub-second execution times.

---

## 🌟 Key Highlights

- 🎯 **Deep Neural SFace Recognition (128-D Vector Embeddings)**  
  Utilizes OpenCV DNN's SFace model to compute pose-invariant 128-dimensional facial feature vectors for high-precision target matching.
- ⚡ **Direct Frame Seeking Speed Acceleration**  
  Scans multi-hour offline video footage at blazing fast speeds (~1 min of video scanned per real second) using direct keyframe seeking and dynamic stride processing.
- 📹 **Live CCTV & RTSP Stream Monitoring**  
  Supports webcams, IP cameras, local streams, and custom RTSP links (`rtsp://...`) with instant target detection, live canvas overlay, and automated alarm triggers.
- 🚨 **Multi-Tiered Security & Audio Alerts**  
  Features customizable audio siren alerts, desktop toast notifications (`plyer`), and SHA-256 PIN authorization (`Default: 1234`) to prevent unauthorized access or tampering.
- 📊 **Presence Session Aggregation & Auditing**  
  Groups consecutive target detections into structured time-stamped presence intervals (Start Time, End Time, Duration, Max Confidence %) with keyframe snapshot previews.
- 📄 **Multi-Format Intelligence Reporting**  
  Generates automated forensic summary reports in **PDF**, **CSV**, and **HTML** formats with inline evidence thumbnails.
- 🎨 **Modern Dark-Mode CustomTkinter GUI**  
  Intuitive 3-step workflow interface with responsive layout scaling, dynamic target quality scoring, keyframe modal preview, and one-click data purge.

---

## 🏗️ Architecture & Technology Stack

```
                       +-----------------------------------+
                       |         VisionSentry AI           |
                       |       (CustomTkinter GUI)         |
                       +-----------------------------------+
                                         |
                +------------------------+------------------------+
                |                                                 |
  +---------------------------+                     +---------------------------+
  |    Offline Video Scan     |                     |    Live CCTV / RTSP Stream|
  |  (Accelerated Frame Seek) |                     |   (Real-Time Motion Scan) |
  +---------------------------+                     +---------------------------+
                |                                                 |
                +------------------------+------------------------+
                                         |
                         +-------------------------------+
                         |      AI Engine Pipeline       |
                         |  - RFB-320 Face Detection    |
                         |  - SFace 128-D Recognition    |
                         |  - Cascade Fallbacks & Filters|
                         +-------------------------------+
                                         |
         +-------------------------------+-------------------------------+
         |                               |                               |
+-------------------+           +-------------------+           +-------------------+
| Audio / Toast     |           | Presence Session  |           | PDF / CSV / HTML  |
| Alert Subsystem   |           | Tracking Engine   |           | Export Engine     |
+-------------------+           +-------------------+           +-------------------+
```

| Component | Technology / Library | Purpose |
| :--- | :--- | :--- |
| **GUI Framework** | `CustomTkinter` | Modern dark-theme desktop interface with responsive controls |
| **Deep Learning Inference**| `OpenCV DNN`, `SFace ONNX`, `RFB-320 ONNX` | 128-D facial feature embedding extraction & face detection |
| **Fallback Detection** | OpenCV Haar Cascades (`frontalface`, `profileface`, `alt2`) | Multi-angle & profile face candidate verification |
| **Image Processing** | `NumPy`, `Pillow (PIL)`, `OpenCV` | Color conversion, skin-ratio filtering, quality variance computation |
| **Report Generation** | `fpdf2`, `pandas`, `csv` | Professional PDF, CSV, and interactive HTML report exports |
| **Desktop Notifications** | `plyer`, `winsound` | Windows audio sirens & OS-native desktop toast alerts |
| **Security Encryption** | `hashlib` (SHA-256) | Security PIN authentication for reset & clearance actions |

---

## 📂 Project Structure

```
VisionSentry AI/
├── app_gui.py             # Main GUI application powered by CustomTkinter
├── ai_engine.py           # Deep neural engine, SFace recognition, tracking & exports
├── test_app_suite.py      # Automated unit testing suite
├── requirements.txt       # Core Python dependencies
├── models/                # Deep learning ONNX models & Haar Cascade XMLs
│   ├── face_recognition_sface.onnx
│   ├── version-RFB-320.onnx
│   ├── face_detection_yunet.onnx
│   ├── res10_300x300_ssd_iter_140000.caffemodel
│   ├── haarcascade_*.xml
│   ├── alert.wav
│   └── security_config.json
├── exports/               # Exported reports (PDF, CSV, HTML)
└── snapshots/             # Audit keyframe images and snapshots
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites
Ensure you have Python **3.10** or newer installed.

```bash
python --version
```

### 2. Installation
Clone or download the repository into your workspace and install the required Python packages:

```bash
# Clone repository or navigate to directory
cd "VisionSentry AI"

# Install dependencies
pip install -r requirements.txt
```

### 3. Launch the Application
Start the main GUI desktop interface:

```bash
python app_gui.py
```

---

## 📖 How to Use VisionSentry AI

### Step 1: Target Enrollment
1. Click **"Upload Target Image"** or drag-and-drop a photo containing the suspect/target face.
2. Select the target face from the detected candidate box.
3. The system computes the target's **128-D SFace feature vector**, builds a multi-pose profile bank, and automatically calculates the optimal **AI Adaptive Confidence Threshold** (e.g., `80.0%`).

### Step 2: Select Analysis Mode
Choose between two operation modes:
- 📹 **Offline Video Analysis Mode**: For scanning recorded video files (MP4, AVI, MOV, MKV) at sub-second speeds.
- 🔴 **Live CCTV Surveillance Mode**: For real-time monitoring of USB Webcams, RTSP IP Cameras, or live video feeds.

### Step 3: Workspace Execution

#### A. Offline Video Analysis
1. Load a video file.
2. Adjust scan accuracy/speed sliders if desired.
3. Click **"Start Video Analysis"**.
4. View real-time progress, target presence sessions, timestamped intervals, and confidence scores.
5. Double-click any session row to preview the high-resolution evidence keyframe.
6. Click **"Export All Intelligence Reports"** to save PDF, CSV, and HTML reports in the `exports/` directory.

#### B. Live CCTV Surveillance
1. Select source type (Webcam Index `0`, RTSP Link, or Video File Stream).
2. Configure **Audio Alarm** and **Desktop Toast Notification** toggles.
3. Click **"Start CCTV Monitoring"**.
4. When the target enters the frame, an audible siren sounds, desktop notifications trigger, and timestamped match snapshots log automatically into the session panel.

---

## 🔒 Security Configuration

To prevent unauthorized tampering, sensitive actions (e.g., clearing sessions or resetting target enrollment) are secured via a PIN dialog:

- **Default PIN:** `1234`
- Security PIN hash is stored securely using SHA-256 encryption in `models/security_config.json`.

---

## 🧪 Automated Testing

VisionSentry AI includes a comprehensive test suite (`test_app_suite.py`) covering:
- PIN security authentication & hashing
- Face candidate validation & non-face rejection
- Target profile bank creation & 128-D dual-mode matching
- Presence session tracking & multi-format report exports
- Audio alarm playback initialization

Run the tests using standard `unittest`:

```bash
python -m unittest test_app_suite.py
```

*Sample Test Output:*
```text
[PASS] Security PIN Authentication Test Passed!
[PASS] Face Candidate Validation Test Passed!
[PASS] Non-Face Selection Rejection Test Passed!
[PASS] AI Adaptive Threshold Test Passed! Computed: 0.42 (Quality: 92%)
[PASS] Target Profile Bank & Dual-Mode Matching Test Passed!
[PASS] Presence Session Tracking & Report Export Test Passed!
[PASS] Alarm Sound Player Test Passed!
----------------------------------------------------------------------
Ran 6 tests in 1.450s

OK
```

---

## 🛠️ Troubleshooting & Tips

- **Models Not Downloading?**  
  The system automatically fetches required ONNX models on first launch. If network restrictions prevent automatic download, verify files exist in the `models/` directory.
- **RTSP Latency / Dropped Frames:**  
  For high-definition RTSP streams, ensure your network bandwidth supports H.264/H.265 decoding.
- **Low Confidence Scores:**  
  Provide a target photo with good lighting and clear frontal orientation for optimal 128-D embedding quality.

---

## ⚖️ License & Ethical Usage

This software is released under the **MIT License**.

> ⚠️ **Ethical Surveillance Disclaimer:** VisionSentry AI is designed for lawful security monitoring, research, and authorization-compliant tracking. Users are responsible for complying with local privacy laws, surveillance regulations, and data protection statutes (e.g., GDPR, CCPA).

---
*Developed with Advanced Computer Vision & Deep Learning Architecture.*
