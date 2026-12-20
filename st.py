import streamlit as st
import cv2
from FaceRecognition.simple_facerec import SimpleFacerec
from typing import Union, Any
import torch
from ultralytics import YOLO
import cvzone
import tempfile
import math
import time
from PIL import Image
import numpy as np

# Device selection
device = 'mps' if torch.backends.mps.is_available() else 'cpu'

# Initialize models
sfr = SimpleFacerec()
sfr.load_encoding_images("FaceRecognition/images/")
mobile_model = YOLO("CallDetection/yolo11n.pt")
fire_model = YOLO('FireDetection/fire.pt')
smoking_model = YOLO('SmokingDetection/detection_module.pt')

# Class labels
employee_name_id = {
    'Abderhman Lashin': '1', 'Abdullah Naser': '2', 'Khalid Ashraf': '3',
    'Mohamed Ahmed': '4', 'Mohamed Karam': '5', 'Unknown': '0'
}
fire_classnames = ['fire']
smoking_classnames = ['cigarette']

st.title("Employee Monitoring Video Processing")
uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "webm", "avi"])

if uploaded_file:
    # Save uploaded video to temp file
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    cap = cv2.VideoCapture(video_path)

    stframe = st.empty()

    face_last_detection: dict[Union[str, Any], float] = {}
    call_last_detection = time.time()
    fire_last_detection = time.time()
    smoking_last_detection = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        new_frame = frame.copy()
        current_time = time.strftime('%Y-%m-%d %H:%M:%S')
        faces_in_frame = []

        # FaceRecognition
        face_locations, face_names = sfr.detect_known_faces(frame)
        for face_loc, name in zip(face_locations, face_names):
            y1, x2, y2, x1 = face_loc
            cv2.putText(new_frame, name, (x1, y1 + 20), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 200), 2)
            cv2.rectangle(new_frame, (x1, y1), (x2, y2), (0, 0, 200), 4)
            faces_in_frame.append(name)

        # Call Detection
        mobile_results = mobile_model(frame, classes=[67], device=device)
        for result in mobile_results[0].boxes:
            class_id = int(result.cls)
            if class_id != 67:
                continue
            confidence = math.ceil(result.conf[0] * 100)
            if confidence > 50:
                x1, y1, x2, y2 = map(int, result.xyxy[0])
                cvzone.putTextRect(new_frame, f'phone {confidence}%', [x1, y1 + 20])
                cv2.rectangle(new_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Fire Detection
        fire_results = fire_model(frame, device=device, stream=True)
        for info in fire_results:
            for box in info.boxes:
                confidence = math.ceil(box.conf[0] * 100)
                Class = int(box.cls[0])
                if confidence > 60:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(new_frame, (x1, y1), (x2, y2), (0, 0, 255), 5)
                    cvzone.putTextRect(new_frame, f'{fire_classnames[Class]} {confidence}%', [x1 + 8, y1 + 20], scale=1, thickness=2)

        # Smoking Detection
        smoking_results = smoking_model(frame, device=device, stream=True)
        for info in smoking_results:
            for box in info.boxes:
                confidence = math.ceil(box.conf[0] * 100)
                Class = int(box.cls[0])
                if confidence > 65:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(new_frame, (x1, y1), (x2, y2), (255, 0, 0), 5)
                    cvzone.putTextRect(new_frame, f'{smoking_classnames[Class]} {confidence}%', [x1 + 8, y1 + 20], scale=1, thickness=2)

        # Display frame
        frame_rgb = cv2.cvtColor(new_frame, cv2.COLOR_BGR2RGB)
        stframe.image(frame_rgb, channels="RGB")
    
    cap.release()