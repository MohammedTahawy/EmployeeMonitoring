# Workplace Safety & Hazard Compliance Intelligence Platform

[![Live Demo](https://img.shields.io/badge/Live_Demo-Interactive_Console-2563EB.svg?style=for-the-badge)](https://mohammedtahawy.github.io/EmployeeMonitoring/)
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/Deep_Learning-PyTorch_YOLO11-EE4C2C.svg)
![OpenCV](https://img.shields.io/badge/Vision-OpenCV-5C3EE8.svg)
![FastAPI](https://img.shields.io/badge/API-FastAPI_+_Pydantic-009688.svg)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57.svg)

A real-time **Computer Vision Workplace Safety & Protocol Compliance** system engineered to detect industrial hazards (**fire**, **smoking**, **unauthorized phone usage in restricted zones**) and automate biometric attendance tracking using **YOLO11 (PyTorch)**, **OpenCV**, **Face Recognition**, and a **FastAPI REST API** backed by SQLite.

> **Interactive Console:** Explore the simulated multi-camera detection feed, confidence threshold tuner, SQLite event log, and FastAPI endpoint tester directly at **[mohammedtahawy.github.io/EmployeeMonitoring](https://mohammedtahawy.github.io/EmployeeMonitoring/)**.

---

## Architecture

```mermaid
flowchart LR
    A[Live CCTV / Camera Stream] --> B[OpenCV Frame Pipeline]
    B --> C[YOLO11 PyTorch Detectors: Fire, Smoking, Phone]
    B --> D[Face Recognition Module]
    C --> E[Event Deduplication & SQLite Logger]
    D --> E
    E --> F[FastAPI + Pydantic REST Service]
    F --> G[Safety Audits & Monthly Attendance Reports]
```

## Components
- **`App.py` — Multi-Model Real-Time Detection Pipeline:** Runs specialized YOLO/PyTorch detectors (`FireDetection`, `SmokingDetection`, `CallDetection`) alongside OpenCV face recognition with GPU/MPS hardware acceleration (`torch.backends.mps` / CPU fallback).
- **`api.py` — RESTful Audit & Reporting API:** Exposes documented FastAPI endpoints with Pydantic schemas:
  - `GET /fire/{employee_id}` — Fire hazard incident logs
  - `GET /smoking/{employee_id}` — Restricted-area smoking events
  - `GET /using_phone/{employee_id}` — Restricted-zone mobile phone alerts
  - `GET /attendance_report/{employee_id}` — Monthly attendance & compliance summaries
- **`database.py` — SQLite Event Store:** Initializes the `events` table in `EmployeeMonitoring.db`.
- **`st.py` — Interactive Streamlit Upload Analyzer:** Browser UI for uploading recorded CCTV clips (`.mp4`, `.webm`, `.avi`) and running frame-by-frame hazard & attendance verification.

---

## Model Weights & Dataset (`Release v1.0.0`)

All trained model weights and the fire evaluation dataset are archived in **[GitHub Release `v1.0.0`](https://github.com/MohammedTahawy/EmployeeMonitoring/releases/tag/v1.0.0)**:

| Asset | Purpose | Module |
| --- | --- | --- |
| `fire.pt` | Primary fire detector (also tracked in LFS) | `FireDetection/` |
| `best.pt`, `best1.pt`, `fire_model.pt` | Fine-tuned fire detection checkpoints | `FireDetection/models/` |
| `yolov5s_best.pt`, `yolov8n.pt`, `yolov9-c.pt`, `yolo11n-seg.pt` | Comparative YOLO benchmark & segmentation weights | `FireDetection/models/` |
| `yolo11n.pt` | Mobile phone detection (also tracked in LFS) | `CallDetection/` |
| `cigarette.pt`, `detection_module.pt`, `traced_model.pt` | Smoking detection & traced TorchScript models (also in LFS) | `SmokingDetection/` |
| `shape_predictor_68_face_landmarks.dat` | dlib 68-point facial landmark predictor | `SmokingDetection/` |
| `emp_fire_dataset.zip` | Fire detection images & test split (`dataset/test`) | `FireDetection/dataset/` |

---

## Tech Stack
- **Computer Vision & DL:** Python, PyTorch, Ultralytics YOLO11/YOLOv9, OpenCV, `cvzone`, `dlib`, Face Recognition
- **Backend & Storage:** FastAPI, Pydantic, SQLite, Streamlit

## Quick Start

```bash
git clone https://github.com/MohammedTahawy/EmployeeMonitoring.git
cd EmployeeMonitoring
pip install -r requirements.txt

# Initialize SQLite database
python database.py

# Launch real-time safety detection pipeline
python App.py

# Start the FastAPI incident & attendance reporting service
uvicorn api:app --reload

# Launch Streamlit video upload analyzer
streamlit run st.py
```

---
*Built by [Mohamed Abdulhamid Tahawy](https://mohammedtahawy.github.io) as a Freelance AI & Computer Vision Engineering project.*
