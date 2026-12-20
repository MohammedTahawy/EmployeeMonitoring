import cv2
from FaceRecognition.simple_facerec import SimpleFacerec
from typing import Union, Any
import sqlite3
import time
import torch
from ultralytics import YOLO
import cvzone
import math

device = 'mps' if torch.backends.mps.is_available() else 'cpu'
employee_name_id = {'Abderhman Lashin': '1', 'Abdullah Naser': '2', 'Khalid Ashraf': '3', 'Mohamed Ahmed': '4', 'Mohamed Karam': '5', 'Unknown': '0'}

sfr = SimpleFacerec()
sfr.load_encoding_images("FaceRecognition/images/")

# cap = cv2.VideoCapture('TestVideos/1.webm')
# cap = cv2.VideoCapture('FireDetection/fire2.mp4')
cap = cv2.VideoCapture(1)

face_last_detection: dict[Union[str, Any], float] = {}
call_last_detection= time.time()
fire_last_detection= time.time()
smoking_last_detection=time.time()


mobile_model = YOLO("CallDetection/yolo11n.pt")
mobile_phone_class = "cell phone"
fire_model = YOLO('FireDetection/fire.pt')
fire_classnames = ['fire']
smoking_model = YOLO('SmokingDetection/detection_module.pt')
smoking_classnames = ['cigarette']


while True:
    faces_in_frame = []
    ret, frame = cap.read()
    new_frame = frame.copy()
    current_time = time.strftime('%Y-%m-%d %H:%M:%S')

    # FaceRecognition
    face_locations, face_names = sfr.detect_known_faces(frame)

    for face_loc, name in zip(face_locations, face_names):
        y1, x2, y2, x1 = face_loc[0], face_loc[1], face_loc[2], face_loc[3]
        cv2.putText(new_frame, name, (x1, y1 + 20), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 200), 2)
        cv2.rectangle(new_frame, (x1, y1), (x2, y2), (0, 0, 200), 4)
        # Check if the person was detected recently
        faces_in_frame.append(name)

        # if name not in face_last_detection or (time.time() - face_last_detection[name]) > 600:  # 60-second threshold
            # # Update the last detection time
            # face_last_detection[name] = time.time()
            # # Connect to SQLite database
            # conn = sqlite3.connect('EmployeeMonitoring.db')
            # cursor = conn.cursor()
            # # Insert event into the database
            # cursor.execute('''
            # INSERT INTO events (employee_id, employee_name,event, time)
            # VALUES (?, ?, ?, ?)
            # ''', (employee_name_id[name], name,'attend', current_time))
            # conn.commit()
            # # Close the connection
            # conn.close()


    # CallDetection
    # Only detect and process 'cell phone' (class 67)
    mobile_results = mobile_model(frame, classes=[67], device=device)
    for result in mobile_results[0].boxes:
        class_id = int(result.cls)
        if class_id != 67:
            continue  # Skip any detection not 'cell phone'
        confidence = result.conf[0]
        confidence = math.ceil(confidence * 100)
        if confidence > 50:
            x1, y1, x2, y2 = map(int, result.xyxy[0])
            cvzone.putTextRect(new_frame, f'phone {confidence}%', [x1, y1 + 20])
            cv2.rectangle(new_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            # (Optional) Add your database logic here
            # if time.time() - call_last_detection >= 5:  # Confidence threshold
            # # Update the last detection time
            #     call_last_detection = time.time()
            #     # Connect to SQLite database
            #     conn = sqlite3.connect('EmployeeMonitoring.db')
            #     cursor = conn.cursor()
            #     # Insert event into the database
            #     cursor.execute('''
            #                    INSERT INTO events (employee_id, employee_name,event, time)
            #                    VALUES (?, ?, ?, ?)
            #                    ''', (employee_name_id[faces_in_frame[0]], faces_in_frame[0],'using phone', current_time))
            #     conn.commit()
            #     # Close the connection
            #     conn.close()



    # FireDetection
    result = fire_model(frame,device=device , stream=True)
    for info in result:
        boxes = info.boxes
        for box in boxes:
            confidence = box.conf[0]
            confidence = math.ceil(confidence * 100)
            Class = int(box.cls[0])
            if confidence > 60:
                x1,y1,x2,y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1),int(y1),int(x2),int(y2)
                cv2.rectangle(new_frame,(x1,y1),(x2,y2),(0,0,255),5)
                cvzone.putTextRect(new_frame, f'{fire_classnames[Class]} {confidence}%', [x1 + 8, y1 + 20],scale=1,thickness=2)
                # if time.time() - fire_last_detection >= 3:
                    # # Update the last detection time
                    # fire_last_detection= time.time()
                    # # Connect to SQLite database
                    # conn = sqlite3.connect('EmployeeMonitoring.db')
                    # cursor = conn.cursor()
                    # # Insert event into the database
                    # cursor.execute('''
                    #                INSERT INTO events (employee_id, employee_name,event, time)
                    #                VALUES (?, ?, ?, ?)
                    #                ''', (-1,'fire','fire', current_time))
                    # conn.commit()
                    # # Close the connection
                    # conn.close()



    # SmokingDetection
    smoking_results = smoking_model(frame, device=device ,stream=True)
    for info in smoking_results:
        boxes = info.boxes
        for box in boxes:
            confidence = box.conf[0]
            confidence = math.ceil(confidence * 100)
            Class = int(box.cls[0])
            if confidence > 65:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(new_frame, (x1, y1), (x2, y2), (255, 0, 0), 5)
                cvzone.putTextRect(new_frame, f'{smoking_classnames[Class]} {confidence}%', [x1 + 8, y1 + 20], scale=1,
                                   thickness=2)
                # if time.time() - smoking_last_detection >= 3:
                   #  # Update the last detection time
                   #  smoking_last_detection= time.time()
                   #  # Connect to SQLite database
                   #  conn = sqlite3.connect('EmployeeMonitoring.db')
                   #  cursor = conn.cursor()
                   #  # Insert event into the database
                   #  cursor.execute('''
                   # INSERT INTO events (employee_id, employee_name,event, time)
                   #  VALUES (?, ?, ?, ?)
                   #  ''', (employee_name_id[faces_in_frame[0]], faces_in_frame[0],'smoking cigarette', current_time))
                   #  conn.commit()
                   #  # Close the connection
                   #  conn.close()


    # Display the frame
    cv2.imshow("EmployeeMonitoring", new_frame )
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()