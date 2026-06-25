<div align="center">

<img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/FastAPI-0.100+-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
<img src="https://img.shields.io/badge/YOLOv8-Ultralytics-FF6B35?style=for-the-badge&logo=yolo&logoColor=white" />
<img src="https://img.shields.io/badge/OpenCV-4-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" />
<img src="https://img.shields.io/badge/MongoDB-Atlas-47A248?style=for-the-badge&logo=mongodb&logoColor=white" />
<img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />

<br /><br />

# 🤖 Cam2Drive — AI Backend
### FastAPI + YOLOv8 + OpenCV + MongoDB

> AI processing service for the Cam2Drive intelligent surveillance platform.  
> Real-time object detection · License plate recognition · People counting · Heatmap generation.

<br />

</div>

---

## 📋 Table of Contents

- [About](#-about)
- [Architecture Overview](#-architecture-overview)
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Detected Object Classes](#-detected-object-classes)
- [Getting Started](#-getting-started)
- [Environment Variables](#-environment-variables)
- [API Endpoints](#-api-endpoints)
- [Detection Flow](#-detection-flow)
- [Heatmap Generation](#-heatmap-generation)
- [Related Repositories](#-related-repositories)
- [Team](#-team)

---

## 🧠 About

This is the **AI processing backend** for the Cam2Drive SaaS surveillance platform. It is one of two backend services in a split-backend architecture — responsible exclusively for all computer vision and AI workloads:

- Running **YOLOv8 object detection** on uploaded videos, live webcam, and IP camera streams
- Saving **annotated output videos** and **cropped object images** to disk
- Generating **heatmap videos** from movement zones detected across frames
- Serving all media files (videos, images) as static assets to the frontend
- Storing all detection metadata in **MongoDB Atlas**

All authentication and user management is handled by a separate **Node.js/Express service**.

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────┐
│           React Frontend (Cam2Drive UI)          │
└──────────┬──────────────────┬────────────────────┘
           │                  │
           ▼                  ▼
┌──────────────────┐  ┌─────────────────────────────┐
│  Node.js Backend │  │      THIS SERVICE            │
│  Express + JWT   │  │  FastAPI + Python            │
│  Auth · Users    │  │  YOLOv8 · OpenCV · FFmpeg   │
│  Files · OTP     │  │  Video · Webcam · IP Cam    │
└──────────────────┘  └────────────┬────────────────┘
                                   │
                    ┌──────────────┼──────────────┐
                    ▼              ▼               ▼
             ┌──────────┐  ┌────────────┐  ┌───────────┐
             │ MongoDB  │  │  uploads/  │  │  results/ │
             │  Atlas   │  │ (raw input)│  │ (output)  │
             └──────────┘  └────────────┘  └───────────┘
```

---

## ✨ Features

- **Video Upload Analysis** — Upload any video file, run YOLOv8 frame-by-frame, get annotated output video + cropped object images
- **Live Webcam Detection** — Start/stop recording from webcam with real-time MJPEG stream via `/video_feed`
- **IP Camera Detection** — Start/stop recording from any RTSP/IP camera URL with live detection
- **Object Tracking** — Persistent object IDs across frames using YOLOv8 `.track()` — no duplicate saves per object
- **Heatmap Generation** — Gaussian-kernel heatmaps overlaid on video showing most active movement zones, with decay per frame
- **Detection History** — Full filterable, paginated detection history with date range, object type, and count filters
- **Detection Stats** — Aggregated statistics: total counts, object type breakdown, timeline per day
- **Media Serving** — All output videos and images served as static files via `/results`
- **FFmpeg Optimization** — All output videos re-encoded with `faststart` flag for browser streaming compatibility
- **MongoDB Atlas** — All detection metadata persisted with timestamps (Africa/Tunis timezone)

---

## 🛠️ Tech Stack

| Category | Technology |
|---|---|
| Framework | FastAPI |
| Runtime | Python 3.10+ |
| AI Model | YOLOv8 (Ultralytics) — custom trained `best.pt` |
| Computer Vision | OpenCV (cv2) |
| Image Processing | Pillow (PIL) |
| Video Encoding | FFmpeg (subprocess) |
| Database | MongoDB Atlas (PyMongo) |
| Media Serving | FastAPI StaticFiles |
| Streaming | MJPEG via StreamingResponse |
| Async Server | Uvicorn |
| Environment | python-dotenv |

---

## 📁 Project Structure

```
YOLO_API/
├── yolov8_model/
│   └── best.pt              ← Custom trained YOLOv8 weights
├── uploads/                 ← Raw uploaded videos (temporary)
├── results/                 ← Processed output videos & images
│   └── objects/
│       └── {video_id}/      ← Cropped object images per detection
├── videos/                  ← Additional video storage
├── __pycache__/
├── main.py                  ← FastAPI app — all routes & logic
├── requirements.txt         ← Python dependencies
└── .gitignore
```

> **Note:** `uploads/`, `results/`, and `yolov8_model/best.pt` are not committed to GitHub. You must add your trained model weights and create these directories locally before running.

---

## 🎯 Detected Object Classes

The model detects and tracks the following classes (confidence threshold: **0.6**):

| Class | Description |
|---|---|
| `person` | People / pedestrians |
| `car` | Cars and vehicles |
| `bicycle` | Bicycles |
| `motorbike` | Motorcycles |
| `bus` | Buses |
| `train` | Trains |
| `boat` | Boats |
| `aeroplane` | Aircraft |

---

## 🚀 Getting Started

### Prerequisites

- Python `>= 3.10`
- [FFmpeg](https://ffmpeg.org/download.html) installed and available in PATH
- MongoDB Atlas account (or local MongoDB instance)
- Your trained YOLOv8 weights file (`best.pt`)

### Installation

```bash
# Clone the repository
git clone https://github.com/notAnKy/Cam2Drive-Backend-AI.git
cd Cam2Drive-Backend-AI

# Create and activate a virtual environment
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Create required directories
mkdir uploads results results/objects

# Place your YOLOv8 model weights
mkdir yolov8_model
# Copy your best.pt into yolov8_model/best.pt

# Start the server
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API runs at **http://localhost:8000**  
Interactive docs available at **http://localhost:8000/docs**

---

## 🔑 Environment Variables

Create a `.env` file at the root of the project:

```env
# MongoDB Atlas connection string
MONGO_URI=mongodb+srv://<username>:<password>@cluster0.xxxxx.mongodb.net/?retryWrites=true&w=majority

# Frontend origin for CORS
CLIENT_URL=http://localhost:5173
```

> The current `main.py` uses a hardcoded MongoDB URI — move it to `.env` and load with `python-dotenv` for production.

---

## 📡 API Endpoints

Base URL: `http://localhost:8000`  
Full interactive docs: `http://localhost:8000/docs`

### 🩺 Health & Status

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check — returns `{ status: "ok" }` |
| `GET` | `/status` | Recording state + model load status |
| `GET` | `/model-info` | Model name, version, classes, confidence threshold |

### 🎬 Video Analysis

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict-video` | Upload a video file → returns annotated video URL + detected objects + cropped images |
| `GET` | `/results/{filename}` | Serve a processed video or image file |

### 📷 Webcam Stream

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/start-webcam-stream` | Start recording from webcam with YOLOv8 detection |
| `POST` | `/stop-webcam-stream` | Stop webcam recording → returns results |
| `GET` | `/video_feed` | MJPEG live stream of annotated webcam frames |

### 📡 IP Camera Stream

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/start-camera1-stream` | Start recording from IP camera URL (form field: `ip_camera_url`) |
| `POST` | `/stop-camera1-stream` | Stop IP camera recording → returns results |

### 🗂️ Detection History

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/detections` | List all detections with filters (date, object type, count, type) |
| `GET` | `/detections/{detection_id}` | Get a single detection by video or image ID |
| `DELETE` | `/detections/{detection_id}` | Delete detection + files from disk + MongoDB |
| `GET` | `/detections/stats` | Aggregated stats: totals, object counts, daily timeline |
| `GET` | `/detections/object-types` | List all detected object types present in DB |

### 🌡️ Heatmaps

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/heat-map-video/{video_id}` | Generate (or retrieve) a heatmap video for a detection |
| `GET` | `/heat-map-videos` | List all videos that have heatmaps generated |
| `GET` | `/available-videos` | List all videos available for heatmap generation |

### 🛠️ Utilities

| Method | Endpoint | Description |
|---|---|---|
| `DELETE` | `/cleanup-uploads` | Delete all raw files from the `uploads/` folder |

---

### Request & Response Examples

**POST `/predict-video`**
```bash
curl -X POST "http://localhost:8000/predict-video" \
  -H "accept: application/json" \
  -F "file=@your_video.mp4"
```
```json
{
  "video_result_url": "/results/abc123_processed.mp4",
  "objects_detected": {
    "person": 3,
    "car": 2
  },
  "object_images": [
    "/results/objects/abc123/person_1_abc123.jpg",
    "/results/objects/abc123/car_1_abc123.jpg"
  ]
}
```

**GET `/detections?object_type=person&start_date=2025-01-01&limit=10`**
```json
[
  {
    "_id": "64f1a2b3c4d5e6f7a8b9c0d1",
    "video_id": "abc123",
    "uploaded_filename": "street_camera.mp4",
    "video_result_url": "/results/abc123_processed.mp4",
    "objects_detected": { "person": 3, "car": 2 },
    "object_images": [...],
    "timestamp": "2025-06-13 14:30:00"
  }
]
```

**GET `/detections/stats`**
```json
{
  "total_detections": 42,
  "image_detections": 5,
  "video_detections": 37,
  "object_counts": {
    "person": 120,
    "car": 85,
    "motorbike": 14
  },
  "timeline": [
    { "_id": "2025-06-10", "count": 5 },
    { "_id": "2025-06-11", "count": 8 }
  ]
}
```

---

## 🔄 Detection Flow

```
Client                      FastAPI                    YOLOv8 + OpenCV          MongoDB
  │                             │                             │                     │
  │── POST /predict-video ─────>│                             │                     │
  │   (video file upload)       │── Save to uploads/ ────────│                     │
  │                             │── Open with cv2 ───────────>│                     │
  │                             │                    frame-by-frame tracking        │
  │                             │<── annotated frames ────────│                     │
  │                             │── Write to results/ ────────│                     │
  │                             │── Crop object images ───────│                     │
  │                             │── FFmpeg re-encode ─────────│                     │
  │                             │── Insert detection ─────────────────────────────>│
  │<── { video_url, objects } ──│                             │                     │
```

---

## 🌡️ Heatmap Generation

Heatmaps are generated by accumulating **Gaussian kernels** at each detected object's center across every frame, with a **decay factor** (default `0.95`) applied per frame to simulate cooling of old movement zones.

```
For each frame:
  heat_map = heat_map * decay_factor         ← cool down previous heat
  For each detected object:
    Add Gaussian blob at object center       ← heat up current position
  Normalize → apply COLORMAP_JET → blend with original frame (alpha=0.6)
```

Parameters you can control via query string:

| Parameter | Default | Description |
|---|---|---|
| `decay_factor` | `0.95` | How fast old heat fades (closer to 1 = slower fade) |
| `intensity_scale` | `2.0` | How strong each detection heats the map |
| `force_regenerate` | `false` | Regenerate even if heatmap already exists |

---

## 🔗 Related Repositories

| Repo | Description |
|---|---|
| [cam2drive-frontend](https://github.com/notAnKy/Cam2Drive-Backend-AI) | React + TypeScript — Dashboard UI |
| [cam2drive-backend-node](#) | Node.js + Express — Auth & user management |
| [Cam2Drive-Backend-AI](https://github.com/notAnKy/Cam2Drive-Backend-AI/tree/main) | ← You are here |

---

## 👥 Team

| Name | Role |
|---|---|
| **Ali Ghoul** | Full-stack Developer |
| **Mohamed Ali Jemmali** | Full-stack Developer |

**Academic Supervisor:** Mr. Ramzi Haj Said — ISET Mahdia  
**Company Supervisor:** Mme. Oumayma Ben Amor — ACOBA  
**Institution:** Institut Supérieur des Études Technologiques de Mahdia (ISETMA)  
**Academic Year:** 2024–2025

---

<div align="center">

Made by Mohamed Ali Jemmali · ISETMA 2024–2025

</div>
