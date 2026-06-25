from zoneinfo import ZoneInfo
from bson import ObjectId
from fastapi import Body, FastAPI, File, Form, UploadFile, logger
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from ultralytics import YOLO
import os
import uuid
import cv2
from PIL import Image
from collections import defaultdict
from pymongo import MongoClient
from datetime import datetime
from fastapi.encoders import jsonable_encoder
from fastapi import HTTPException
from typing import Optional

import threading
import time
import subprocess
import shutil

from fastapi import Depends, HTTPException, Header, status
from dotenv import load_dotenv
import os
from fastapi.staticfiles import StaticFiles
from bson import ObjectId
from bson.json_util import dumps
from fastapi.responses import FileResponse


# "timestamp": datetime.utcnow()

# Add these global variables at the top
recording_lock = threading.Lock()
current_video_id = None

recording = False
recording_thread = None
recording_result = None

# Initialize FastAPI app uvicorn main:app http://localhost:8000/docs#
app = FastAPI()


# Make sure this line is added (after defining app = FastAPI())
app.mount("/results", StaticFiles(directory="results"), name="results")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # Explicitly allow your frontend origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"]
)

# Add these global variables for camera 1
recording_camera1 = False
recording_camera1_thread = None
recording_camera1_result = None

# Add these global variables at the top (existing ones)
recording_lock = threading.Lock()
current_video_id = None
recording = False
recording_thread = None
recording_result = None
live_frame = None


live_frame = None  # Add this line





# MongoDB client
client = MongoClient("mongodb://localhost:27017/")  # Update with your MongoDB connection string
db = client["video_detection"]  # Database name
collection = db["detections"]   # Collection name

# Load YOLOv8 model
model = YOLO("yolov8_model/best.pt")

# Directories
os.makedirs("uploads", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("results/objects", exist_ok=True)

# Allowed classes to save
ALLOWED_CLASSES = {
    "person", "car", "bicycle", "aeroplane", "boat", "bus", "motorbike", "train"
}

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/results/{filename}")
def get_result_file(filename: str):
    file_path = os.path.join("results", filename)
    if os.path.exists(file_path):
        headers = {
            "Content-Disposition": f"inline; filename={filename}",
            "Accept-Ranges": "bytes"
        }
        if filename.endswith(".mp4"):
            return FileResponse(
                file_path,
                media_type="video/mp4",
                headers=headers
            )
        elif filename.endswith((".jpg", ".jpeg")):
            return FileResponse(
                file_path,
                media_type="image/jpeg",
                headers=headers
            )
        return FileResponse(file_path, headers=headers)
    return JSONResponse(content={"error": "File not found"}, status_code=404)

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    image_id = str(uuid.uuid4())
    input_path = f"uploads/{image_id}_{file.filename}"
    
    with open(input_path, "wb") as f:
        f.write(await file.read())

    results = model(input_path)

    result_filename = f"{image_id}_result.jpg"
    result_path = os.path.join("results", result_filename)
    results[0].save(filename=result_path)

    detections = []
    class_counts = defaultdict(int)

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        confidence = float(box.conf[0])
        label = model.names[cls_id]

        if label not in ALLOWED_CLASSES or confidence < 0.6:
            continue

        class_counts[label] += 1
        detections.append({
            "class": label,
            "confidence": round(confidence, 3)
        })

    # Save to MongoDB
    collection.insert_one({
        "image_id": image_id,
        "uploaded_filename": file.filename,
        "image_result_url": f"/results/{result_filename}",
        "objects_detected": dict(class_counts),
        "detections": detections,
        "timestamp": datetime.utcnow()
    })

    return JSONResponse(content={
        "image_result_url": f"/results/{result_filename}",
        "objects_detected": dict(class_counts),
        "detections": detections
    })




# Add this helper function
def cleanup_video_resources(cap=None, out=None):
    if cap is not None:
        cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()



@app.post("/predict-video")
async def predict_video(file: UploadFile = File(...)):
    cap = None
    out = None
    video_id = str(uuid.uuid4())
    input_path = f"uploads/{video_id}_{file.filename}"
    output_filename = f"{video_id}_processed.mp4"
    output_path = os.path.join("results", output_filename)
    objects_dir = os.path.join("results", "objects", video_id)
    os.makedirs(objects_dir, exist_ok=True)

    try:
        # Save uploaded video to disk
        with open(input_path, "wb") as f:
            f.write(await file.read())

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError("Could not open video file")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'avc1')  # Use H.264 codec
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        class_counts = defaultdict(int)
        object_images = []
        seen_ids = set()
        object_id_to_label = {}

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model.track(frame, persist=True)
            annotated_frame = results[0].plot()
            out.write(annotated_frame)

            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])
                label = model.names[cls_id]

                if label not in ALLOWED_CLASSES or confidence < 0.6:
                    continue

                obj_id = int(box.id[0]) if box.id is not None else None

                if obj_id is not None:
                    if obj_id in object_id_to_label:
                        label = object_id_to_label[obj_id]
                    else:
                        object_id_to_label[obj_id] = label

                    if (label, obj_id) in seen_ids:
                        continue
                    seen_ids.add((label, obj_id))

                class_counts[label] += 1

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cropped = frame[y1:y2, x1:x2]
                if cropped.size == 0:
                    continue

                obj_filename = f"{label}_{class_counts[label]}_{video_id}.jpg"
                obj_path = os.path.join(objects_dir, obj_filename)
                cv2.imwrite(obj_path, cropped)
                object_images.append(f"/results/objects/{video_id}/{obj_filename}")

    except Exception as e:
        print(f"Error processing video: {str(e)}")
        cleanup_video_resources(cap, out)
        return JSONResponse(content={"error": str(e)}, status_code=500)

    finally:
        cleanup_video_resources(cap, out)

    # Optimize video for web streaming (faststart for browsers)
    try:
        temp_path = f"{output_path}.temp.mp4"
        subprocess.run([
            'ffmpeg', '-y', '-i', output_path,
            '-c:v', 'libx264', '-preset', 'fast',
            '-movflags', '+faststart',
            '-profile:v', 'main', '-pix_fmt', 'yuv420p',
            '-crf', '23',
            temp_path
        ], check=True)
        os.replace(temp_path, output_path)
    except Exception as e:
        print(f"Could not optimize MP4: {str(e)}")


    local_time_str = datetime.now(ZoneInfo("Africa/Tunis")).strftime("%Y-%m-%d %H:%M:%S")
    # Save detection results to MongoDB
    collection.insert_one({
        "video_id": video_id,
        "uploaded_filename": file.filename,
        "video_result_url": f"/results/{output_filename}",
        "objects_detected": dict(class_counts),
        "object_images": object_images,
        "timestamp": local_time_str
    })

    return JSONResponse(content={
        "video_result_url": f"/results/{output_filename}",
        "objects_detected": dict(class_counts),
        "object_images": object_images
    })



def record_webcam(video_id):
    global recording, recording_result, live_frame

    cap = None
    out = None
    try:
        output_filename = f"{video_id}_webcam.mp4"
        output_path = os.path.join("results", output_filename)
        objects_dir = os.path.join("results", "objects", video_id)
        os.makedirs(objects_dir, exist_ok=True)

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            recording = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        fps = 20
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*'avc1')  # H.264
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        class_counts = defaultdict(int)
        object_images = []
        seen_ids = set()
        object_id_to_label = {}
        object_frame_count = defaultdict(int)

        while recording:
            ret, frame = cap.read()
            if not ret:
                break

            results = model.track(frame, persist=True)
            annotated_frame = results[0].plot()
            out.write(annotated_frame)

            # 👇 Update the global live frame for streaming
            live_frame = annotated_frame.copy()

            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])
                label = model.names[cls_id]

                if label not in ALLOWED_CLASSES or confidence < 0.6:
                    continue

                obj_id = int(box.id[0]) if box.id is not None else None
                if obj_id is None:
                    continue

                object_frame_count[(label, obj_id)] += 1

                if object_frame_count[(label, obj_id)] < 3 or (label, obj_id) in seen_ids:
                    continue

                seen_ids.add((label, obj_id))
                object_id_to_label[obj_id] = label
                class_counts[label] += 1

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cropped = frame[y1:y2, x1:x2]
                if cropped.size == 0:
                    continue

                obj_filename = f"{label}_{class_counts[label]}_{video_id}.jpg"
                obj_path = os.path.join(objects_dir, obj_filename)
                cv2.imwrite(obj_path, cropped)
                object_images.append(f"/results/objects/{video_id}/{obj_filename}")

    except Exception as e:
        print(f"Error in record_webcam: {str(e)}")
    finally:
        cleanup_video_resources(cap, out)
        recording = False

    try:
        temp_path = f"{output_path}.temp.mp4"
        subprocess.run([
            'ffmpeg', '-y', '-i', output_path,
            '-c:v', 'libx264',
            '-preset', 'fast',
            '-movflags', '+faststart',
            '-profile:v', 'main',
            '-pix_fmt', 'yuv420p',
            '-crf', '23',
            '-c:a', 'aac',
            '-strict', 'experimental',
            temp_path
        ], check=True)
        os.replace(temp_path, output_path)
    except Exception as e:
        print(f"Could not optimize MP4: {str(e)}")
        if not os.path.exists(output_path):
            recording_result = {"error": "Failed to process video"}
            return

    local_time_str = datetime.now(ZoneInfo("Africa/Tunis")).strftime("%Y-%m-%d %H:%M:%S")
    collection.insert_one({
        "video_id": video_id,
        "uploaded_filename": f"webcam_stream_{video_id}",
        "video_result_url": f"/results/{output_filename}",
        "objects_detected": dict(class_counts),
        "object_images": object_images,
        "timestamp": local_time_str
    })

    recording_result = {
        "video_result_url": f"/results/{output_filename}",
        "objects_detected": dict(class_counts),
        "object_images": object_images
    }



@app.post("/start-webcam-stream")
def start_webcam_stream():
    global recording, recording_thread, recording_result

    if recording:
        return JSONResponse(content={"message": "Recording already in progress"}, status_code=400)

    recording = True
    recording_result = None
    video_id = str(uuid.uuid4())
    recording_thread = threading.Thread(target=record_webcam, args=(video_id,))
    recording_thread.start()

    return {"message": "Webcam recording started", "video_id": video_id}

@app.post("/stop-webcam-stream")
def stop_webcam_stream():
    global recording, recording_thread, recording_result

    if not recording:
        return JSONResponse(content={"message": "No recording in progress"}, status_code=400)

    recording = False
    recording_thread.join()

    if recording_result is None:
        return JSONResponse(content={"message": "No data captured"}, status_code=500)

    return JSONResponse(content=recording_result)


@app.get("/status")
def get_status():
    return {
        "recording": recording,
        "model_loaded": model is not None
    }


@app.delete("/cleanup-uploads")
def cleanup_uploads():
    upload_dir = "uploads"
    try:
        for filename in os.listdir(upload_dir):
            file_path = os.path.join(upload_dir, filename)
            if os.path.isfile(file_path):
                os.remove(file_path)
        return JSONResponse(content={"message": "Uploads folder cleaned up"})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Failed to clean uploads folder: {str(e)}"})
    






from fastapi.responses import StreamingResponse

@app.get("/video_feed")
def video_feed():
    def generate():
        while recording:
            if live_frame is not None:
                _, buffer = cv2.imencode('.jpg', live_frame)
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.03)  # ~30 FPS
    return StreamingResponse(generate(), media_type='multipart/x-mixed-replace; boundary=frame')



def generate_frames():
    cap = cv2.VideoCapture(0)
    while True:
        success, frame = cap.read()
        if not success:
            break

        # Optional: detection, drawing, etc.
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        # Yield frame for MJPEG stream
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    cap.release()


@app.get("/model-info")
def model_info():
    return {
        "model_name": "YOLOv8",
        "version": "custom_v1.0",
        "trained_on": "coco128 + custom",
        "confidence_threshold": 0.6,
        "allowed_classes": list(ALLOWED_CLASSES)
    }



@app.get("/detections")
async def get_detections(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    object_type: Optional[str] = None,
    min_objects: Optional[int] = None,
    max_objects: Optional[int] = None,
    detection_type: Optional[str] = None,
    limit: int = 100,
    skip: int = 0
):
    # Build the query filter
    query_filter = {}
    
    # Date range filter
    if start_date or end_date:
        date_filter = {}
        if start_date:
            date_filter["$gte"] = datetime.fromisoformat(start_date)
        if end_date:
            date_filter["$lte"] = datetime.fromisoformat(end_date)
        query_filter["timestamp"] = date_filter
    
    # Object type filter
    if object_type:
        query_filter[f"objects_detected.{object_type}"] = {"$exists": True}
    
    # Object count filter
    if min_objects is not None or max_objects is not None:
        total_objects_filter = {}
        if min_objects is not None:
            total_objects_filter["$gte"] = min_objects
        if max_objects is not None:
            total_objects_filter["$lte"] = max_objects
        
        pipeline = [
            {"$match": query_filter},
            {"$addFields": {
                "total_objects": {
                    "$sum": {"$objectToArray": "$objects_detected"}
                }
            }},
            {"$match": {"total_objects": total_objects_filter}},
            {"$skip": skip},
            {"$limit": limit}
        ]
        
        results = list(collection.aggregate(pipeline))
        return JSONResponse(content=jsonable_encoder(results))
    
    # Detection type filter
    if detection_type:
        if detection_type == "image":
            query_filter["image_id"] = {"$exists": True}
        elif detection_type == "video":
            query_filter["video_id"] = {"$exists": True}
    
    # Get results with pagination
    results = list(collection.find(query_filter)
                  .sort("timestamp", -1)
                  .skip(skip)
                  .limit(limit))
    
    # Convert ObjectId to string for JSON serialization
    for result in results:
        result["_id"] = str(result["_id"])
    
    return JSONResponse(content=jsonable_encoder(results))


@app.get("/detections/{detection_id}")
async def get_detection(detection_id: str):
    # Try to find as video first
    detection = collection.find_one({"video_id": detection_id})
    if not detection:
        # Try to find as image
        detection = collection.find_one({"image_id": detection_id})
    
    if not detection:
        raise HTTPException(status_code=404, detail="Detection not found")
    
    return JSONResponse(content=jsonable_encoder(detection))


@app.delete("/detections/{detection_id}")
async def delete_detection(detection_id: str):
    # Define a common filter to use in both find and delete operations
    query_filter = {
        "$or": [
            {"video_id": detection_id},
            {"image_id": detection_id}
        ]
    }

    # Find the detection by either video_id or image_id
    detection = collection.find_one(query_filter)
    
    if not detection:
        raise HTTPException(status_code=404, detail="Detection not found")
    
    # Delete files from filesystem
    try:
        # Delete processed result file
        result_path = detection.get("video_result_url") or detection.get("image_result_url")
        if result_path:
            file_path = os.path.join("results", os.path.basename(result_path))
            if os.path.exists(file_path):
                os.remove(file_path)
        
        # Delete object images if it's a video detection
        if "video_id" in detection:
            objects_dir = os.path.join("results", "objects", detection["video_id"])
            if os.path.exists(objects_dir):
                shutil.rmtree(objects_dir)
        
        # Delete original uploaded file(s)
        upload_filename = detection.get("uploaded_filename", "")
        upload_prefix = f"{detection_id}_{upload_filename}"
        for filename in os.listdir("uploads"):
            if filename.startswith(upload_prefix):
                os.remove(os.path.join("uploads", filename))

    except Exception as e:
        print(f"Error deleting files: {str(e)}")
        # Continue with DB deletion even if file deletion fails

    # Delete from MongoDB
    delete_result = collection.delete_one(query_filter)
    
    if delete_result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Detection not found")

    return {"status": "success", "message": "Detection deleted"}


@app.get("/detections/object-types")
async def get_object_types():
    try:
        # Try aggregation first
        pipeline = [
            {"$project": {"objects": {"$objectToArray": "$objects_detected"}}},
            {"$unwind": "$objects"},
            {"$group": {"_id": "$objects.k"}},
            {"$sort": {"_id": 1}}
        ]
        
        results = list(collection.aggregate(pipeline))
        object_types = [item["_id"] for item in results if item["_id"] in ALLOWED_CLASSES]
        
        if object_types:
            return object_types
            
        # Fallback to distinct if aggregation fails
        object_types = collection.distinct("objects_detected.keys")
        return [obj for obj in object_types if obj in ALLOWED_CLASSES]
        
    except Exception as e:
        print(f"Error in get_object_types: {str(e)}")
        return list(ALLOWED_CLASSES)


@app.get("/detections/stats")
async def get_detection_stats():
    # Total detections
    total_detections = collection.count_documents({})
    
    # Detections by type
    pipeline = [
        {
            "$facet": {
                "images": [
                    {"$match": {"image_id": {"$exists": True}}},
                    {"$count": "count"}
                ],
                "videos": [
                    {"$match": {"video_id": {"$exists": True}}},
                    {"$count": "count"}
                ],
                "objects": [
                    {"$project": {"objects": {"$objectToArray": "$objects_detected"}}},
                    {"$unwind": "$objects"},
                    {"$group": {
                        "_id": "$objects.k",
                        "count": {"$sum": "$objects.v"}
                    }},
                    {"$sort": {"count": -1}}
                ],
                "timeline": [
                    {
                        "$group": {
                            "_id": {
                                "$dateToString": {
                                    "format": "%Y-%m-%d",
                                    "date": "$timestamp"
                                }
                            },
                            "count": {"$sum": 1}
                        }
                    },
                    {"$sort": {"_id": 1}},
                    {"$limit": 30}
                ]
            }
        }
    ]
    
    stats = list(collection.aggregate(pipeline))[0]
    
    return JSONResponse(content={
        "total_detections": total_detections,
        "image_detections": stats["images"][0]["count"] if stats["images"] else 0,
        "video_detections": stats["videos"][0]["count"] if stats["videos"] else 0,
        "object_counts": {item["_id"]: item["count"] for item in stats["objects"]},
        "timeline": stats["timeline"]
    })


@app.get("/heat-map-video/{video_id}")
async def generate_heat_map_video(video_id: str, decay_factor: float = 0.95, intensity_scale: float = 2.0, force_regenerate: bool = False):
    # Find the detection in MongoDB
    detection = collection.find_one({"video_id": video_id})
    
    if not detection:
        raise HTTPException(status_code=404, detail="Video detection not found")
    
    # Check if heat map video already exists
    heat_map_filename = f"{video_id}_heatmap_video.mp4"
    heat_map_path = os.path.join("results", heat_map_filename)
    
    # If the heat map already exists and force_regenerate is False, just return it
    if os.path.exists(heat_map_path) and "heat_map_video_url" in detection and not force_regenerate:
        return JSONResponse(content={
            "heat_map_video_url": detection["heat_map_video_url"],
            "video_id": video_id,
            "direct_file_path": os.path.abspath(heat_map_path),
            "direct_file_url": f"file:///{os.path.abspath(heat_map_path).replace(os.sep, '/')}",
            "message": "Heat map video already exists."
        })
    
    # Get the path to the processed video
    video_path = os.path.join("results", os.path.basename(detection["video_result_url"]))
    if not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail="Video file not found")
    
    temp_output_path = os.path.join("results", f"temp_{heat_map_filename}")
    
    try:
        # Open the video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise HTTPException(status_code=500, detail="Could not open video file")
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Initialize heat map accumulator
        heat_map = np.zeros((height, width), dtype=np.float32)
        
        # Create video writer with specific codec
        fourcc = cv2.VideoWriter_fourcc(*'avc1')  # H.264 codec
        out = cv2.VideoWriter(temp_output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            # Fallback to a different codec if avc1 is not available
            out.release()
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(temp_output_path, fourcc, fps, (width, height))
            if not out.isOpened():
                raise HTTPException(status_code=500, detail="Could not create video writer")
        
        frame_count = 0
        
        # Process each frame
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Apply decay to the heat map (cool down effect)
            heat_map = heat_map * decay_factor
            
            # Run detection on the frame
            results = model(frame)
            
            # Process each detection
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])
                label = model.names[cls_id]
                
                if label not in ALLOWED_CLASSES or confidence < 0.6:
                    continue
                
                # Get bounding box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Add heat at object location with a Gaussian kernel
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                sigma_x = max(5, (x2 - x1) // 4)
                sigma_y = max(5, (y2 - y1) // 4)
                
                # Create a small kernel around the object
                kernel_size = max(30, min(width, height) // 10)
                y_range = np.arange(max(0, center_y - kernel_size), min(height, center_y + kernel_size))
                x_range = np.arange(max(0, center_x - kernel_size), min(width, center_x + kernel_size))
                
                for y in y_range:
                    for x in x_range:
                        # Apply Gaussian formula to calculate intensity
                        intensity = confidence * intensity_scale * np.exp(
                            -((x - center_x)**2 / (2 * sigma_x**2) + 
                              (y - center_y)**2 / (2 * sigma_y**2))
                        )
                        heat_map[y, x] += intensity
            
            # Normalize current heat map for visualization
            normalized_heat_map = np.copy(heat_map)
            max_val = np.max(normalized_heat_map)
            if max_val > 0:
                normalized_heat_map = (normalized_heat_map / max_val * 255).astype(np.uint8)
            else:
                normalized_heat_map = np.zeros((height, width), dtype=np.uint8)
            
            # Apply color map
            heat_map_colored = cv2.applyColorMap(normalized_heat_map, cv2.COLORMAP_JET)
            
            # Blend with original frame
            alpha = 0.6  # Transparency factor
            blended = cv2.addWeighted(frame, 1 - alpha, heat_map_colored, alpha, 0)
            
            # Add progress indicator
            progress_percent = (frame_count / total_frames) * 100
            cv2.putText(
                blended, 
                f"Heat Map - {progress_percent:.1f}%", 
                (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                (255, 255, 255), 
                2, 
                cv2.LINE_AA
            )
            
            # Write frame to output video
            out.write(blended)
            
            # Print progress occasionally
            if frame_count % 50 == 0:
                print(f"Processing frame {frame_count}/{total_frames} - {progress_percent:.1f}%")
        
        cap.release()
        out.release()
        
        # Now use ffmpeg directly for better compatibility
        try:
            # Ensure better compatibility with all browsers and direct file playback
            subprocess.run([
                'ffmpeg', '-y', '-i', temp_output_path,
                '-c:v', 'libx264', 
                '-profile:v', 'baseline',  # Better compatibility
                '-level', '3.0',           # Better compatibility 
                '-preset', 'fast',
                '-movflags', '+faststart',  # Puts metadata at beginning for faster start
                '-pix_fmt', 'yuv420p',      # Required for browser compatibility
                '-crf', '23',               # Good quality/size balance
                heat_map_path
            ], check=True)
            
            # Clean up temporary file
            if os.path.exists(temp_output_path):
                os.remove(temp_output_path)
                
        except Exception as e:
            print(f"FFmpeg optimization failed: {str(e)}")
            # If ffmpeg fails, try to use the original file
            if os.path.exists(temp_output_path):
                os.replace(temp_output_path, heat_map_path)
        
        # Update MongoDB to include heat map video URL
        collection.update_one(
            {"video_id": video_id},
            {"$set": {
                "heat_map_video_url": f"/results/{heat_map_filename}",
                "heat_map_params": {
                    "decay_factor": decay_factor,
                    "intensity_scale": intensity_scale
                }
            }}
        )
        
        return JSONResponse(content={
            "heat_map_video_url": f"/results/{heat_map_filename}",
            "video_id": video_id,
            "direct_file_path": os.path.abspath(heat_map_path),
            "direct_file_url": f"file:///{os.path.abspath(heat_map_path).replace(os.sep, '/')}",
            "message": "Heat map video generated successfully."
        })
        
    except Exception as e:
        print(f"Error generating heat map video: {str(e)}")
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.get("/heat-map-videos")
async def get_heat_map_videos(
    limit: int = 20,
    skip: int = 0,
    sort_by: str = "timestamp",
    sort_order: int = -1  # -1 for descending, 1 for ascending
):
    """
    Retrieve all videos that have heat maps generated.
    
    Parameters:
    - limit: Maximum number of results to return (default: 20)
    - skip: Number of results to skip (for pagination)
    - sort_by: Field to sort by (default: "timestamp")
    - sort_order: Sort direction (-1 for descending, 1 for ascending)
    
    Returns:
    - List of heat map videos with their metadata
    """
    try:
        # Find all documents with heat_map_video_url field
        query = {"heat_map_video_url": {"$exists": True}}
        
        # Get results with pagination and sorting
        results = list(collection.find(query)
                      .sort(sort_by, sort_order)
                      .skip(skip)
                      .limit(limit))
        
        # Process results for JSON response
        heat_map_videos = []
        for result in results:
            # Convert ObjectId to string for JSON serialization
            result["_id"] = str(result["_id"])
            
            # Create a simplified response object
            video_data = {
                "video_id": result.get("video_id"),
                "heat_map_video_url": result.get("heat_map_video_url"),
                "original_video_url": result.get("video_result_url"),
                "heat_map_params": result.get("heat_map_params", {}),
                "objects_detected": result.get("objects_detected", {}),
                "timestamp": result.get("timestamp"),
                "uploaded_filename": result.get("uploaded_filename")
            }
            
            heat_map_videos.append(video_data)
        
        return JSONResponse(content=jsonable_encoder(heat_map_videos))
    
    except Exception as e:
        print(f"Error retrieving heat map videos: {str(e)}")
        return JSONResponse(
            content={"error": f"Failed to retrieve heat map videos: {str(e)}"},
            status_code=500
        )


@app.get("/available-videos")
async def get_available_videos():
    """
    Retrieve a list of all available videos that can have heat maps generated.
    This assumes that each document in your 'detections' collection
    represents a video that can be processed. You might need to adjust
    the query based on how you store your video information.
    """
    try:
        available_videos = []
        for video_info in collection.find({}):  # Fetch all documents
            available_videos.append({
                "video_id": video_info.get("video_id"),
                "uploaded_filename": video_info.get("uploaded_filename")
                # Add other relevant information if needed
            })
        return JSONResponse(content=jsonable_encoder(available_videos))
    except Exception as e:
        print(f"Error retrieving available videos: {str(e)}")
        return JSONResponse(
            content={"error": f"Failed to retrieve available videos: {str(e)}"},
            status_code=500
        )



def record_camera1(video_id, ip_camera_url):
    global recording_camera1, recording_camera1_result, live_frame

    cap = None
    out = None
    try:
        output_filename = f"{video_id}_camera1.mp4"
        output_path = os.path.join("results", output_filename)
        objects_dir = os.path.join("results", "objects", video_id)
        os.makedirs(objects_dir, exist_ok=True)

        cap = cv2.VideoCapture(ip_camera_url)
        if not cap.isOpened():
            recording_camera1 = False
            print(f"Error: Could not open IP camera stream at {ip_camera_url}")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        fps = 20
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*'avc1')  # H.264
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        class_counts = defaultdict(int)
        object_images = []
        seen_ids = set()
        object_id_to_label = {}
        object_frame_count = defaultdict(int)

        while recording_camera1:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from IP camera. Exiting recording loop.")
                break

            results = model.track(frame, persist=True)
            annotated_frame = results[0].plot()
            out.write(annotated_frame)

            # 👇 Update the global live frame for streaming (if needed for IP cam live view)
            # live_frame = annotated_frame.copy()

            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])
                label = model.names[cls_id]

                if label not in ALLOWED_CLASSES or confidence < 0.6:
                    continue

                obj_id = int(box.id[0]) if box.id is not None else None
                if obj_id is None:
                    continue

                object_frame_count[(label, obj_id)] += 1

                if object_frame_count[(label, obj_id)] < 3 or (label, obj_id) in seen_ids:
                    continue

                seen_ids.add((label, obj_id))
                object_id_to_label[obj_id] = label
                class_counts[label] += 1

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cropped = frame[y1:y2, x1:x2]
                if cropped.size == 0:
                    continue

                obj_filename = f"{label}_{class_counts[label]}_{video_id}.jpg"
                obj_path = os.path.join(objects_dir, obj_filename)
                cv2.imwrite(obj_path, cropped)
                object_images.append(f"/results/objects/{video_id}/{obj_filename}")

    except Exception as e:
        print(f"Error in record_camera1: {str(e)}")
    finally:
        cleanup_video_resources(cap, out)
        recording_camera1 = False

    try:
        temp_path = f"{output_path}.temp.mp4"
        subprocess.run([
            'ffmpeg', '-y', '-i', output_path,
            '-c:v', 'libx264',
            '-preset', 'fast',
            '-movflags', '+faststart',
            '-profile:v', 'main',
            '-pix_fmt', 'yuv420p',
            '-crf', '23',
            '-c:a', 'aac',
            '-strict', 'experimental',
            temp_path
        ], check=True)
        os.replace(temp_path, output_path)
    except FileNotFoundError:
        print("Error: FFmpeg not found. Skipping video optimization.")
    except Exception as e:
        print(f"Could not optimize MP4 (camera1): {str(e)}")
        if not os.path.exists(output_path):
            recording_camera1_result = {"error": "Failed to process camera 1 video"}
            return
        

    local_time_str = datetime.now(ZoneInfo("Africa/Tunis")).strftime("%Y-%m-%d %H:%M:%S")
    if collection is not None: # Changed this line
        try:
            collection.insert_one({
                "video_id": video_id,
                "uploaded_filename": f"camera1_stream_{video_id}",
                "video_result_url": f"/results/{output_filename}",
                "objects_detected": dict(class_counts),
                "object_images": object_images,
                "timestamp": local_time_str
            })
        except Exception as e:
            print(f"Error inserting into MongoDB: {e}")
            recording_camera1_result = {"error": f"Failed to save data: {e}"}
            return
    else:
        print("Warning: MongoDB collection is not initialized. Skipping data insertion.")
        recording_camera1_result = {"error": "MongoDB collection not initialized"}
        return

    recording_camera1_result = {
        "video_result_url": f"/results/{output_filename}",
        "objects_detected": dict(class_counts),
        "object_images": object_images
    }






    


@app.post("/start-camera1-stream")
def start_camera1_stream(ip_camera_url: str = Form(...)): # Use Form to receive URL from frontend
    global recording_camera1, recording_camera1_thread, recording_camera1_result

    if recording_camera1:
        return JSONResponse(content={"message": "Camera 1 recording already in progress"}, status_code=400)

    recording_camera1 = True
    recording_camera1_result = None
    video_id = str(uuid.uuid4())
    recording_camera1_thread = threading.Thread(target=record_camera1, args=(video_id, ip_camera_url))
    recording_camera1_thread.start()

    return {"message": "Camera 1 recording started", "video_id": video_id}

@app.post("/stop-camera1-stream")
def stop_camera1_stream():
    global recording_camera1, recording_camera1_thread, recording_camera1_result

    if not recording_camera1:
        return JSONResponse(content={"message": "No camera 1 recording in progress"}, status_code=400)

    recording_camera1 = False
    if recording_camera1_thread and recording_camera1_thread.is_alive():
        recording_camera1_thread.join()

    if recording_camera1_result is None:
        return JSONResponse(content={"message": "No data captured from camera 1"}, status_code=500)

    return JSONResponse(content=recording_camera1_result)