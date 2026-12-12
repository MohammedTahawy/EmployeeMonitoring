# Workplace Safety & Hazard Compliance Intelligence Platform

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/Deep_Learning-PyTorch_YOLO11-EE4C2C.svg)
![OpenCV](https://img.shields.io/badge/Vision-OpenCV-5C3EE8.svg)
![FastAPI](https://img.shields.io/badge/API-FastAPI_+_Pydantic-009688.svg)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57.svg)

A real-time **Computer Vision Workplace Safety & Protocol Compliance** system engineered to detect industrial hazards (**fire**, **smoking**, **unauthorized phone usage in restricted zones**) and automate biometric attendance tracking using **YOLO11 (PyTorch)**, **OpenCV**, **Face Recognition**, and a **FastAPI REST API** backed by SQLite.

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

## Key Features
- **Multi-Model Real-Time Hazard Detection (`App.py`):** Runs specialized YOLO/PyTorch models (`FireDetection`, `SmokingDetection`, `CallDetection`) with GPU/MPS hardware acceleration (`torch.backends.mps` / CPU fallback).
- **Biometric Identification (`FaceRecognition/`):** Matches personnel against encoded embeddings for automated attendance logging and zone-safety attribution.
- **RESTful Audit & Reporting API (`api.py`):** Exposes documented FastAPI endpoints with Pydantic schemas:
  - `GET /fire/{employee_id}` — Fire hazard incident logs
  - `GET /smoking/{employee_id}` — Restricted-area smoking events
  - `GET /using_phone/{employee_id}` — Restricted-zone mobile phone alerts
  - `GET /attendance_report/{employee_id}` — Monthly attendance & compliance summaries
- **Interactive Monitoring UI (`st.py`):** Streamlit dashboard for live stream verification and incident review.

## Tech Stack
- **Computer Vision & DL:** Python, PyTorch, Ultralytics YOLO11, OpenCV, `cvzone`, Face Recognition
- **Backend & Storage:** FastAPI, Pydantic, SQLite, Streamlit

## Quick Start

```bash
git clone https://github.com/MohammedTahawy/EmployeeMonitoring.git
cd EmployeeMonitoring
pip install -r requirements.txt

# Launch real-time safety detection pipeline
python App.py

# Start the FastAPI incident & attendance reporting service
uvicorn api:app --reload
```

---
*Built by [Mohamed Abdulhamid Tahawy](https://mohammedtahawy.github.io) as a Freelance AI & Computer Vision Engineering project.*
