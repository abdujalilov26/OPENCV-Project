import time
import cv2
from ultralytics import YOLO
import os
import datetime


model = YOLO("yolov8n.pt")

video_path = 'video'
image_path = 'media'

os.makedirs(video_path, exist_ok=True)
os.makedirs(image_path, exist_ok=True)

cap = cv2.VideoCapture('parking2.mp4')

cv2.namedWindow('Video', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Video', 800, 600)

if not cap.isOpened():
    print('Camera not found')
    exit()


frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_fps = float(cap.get(cv2.CAP_PROP_FPS))

if frame_fps == 0:
    frame_fps = 30.0

date = datetime.datetime.now().strftime('%d_%m_%Y_%H%M%S')


fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video_name = f'{video_path}/video_{date}.mp4'
out = cv2.VideoWriter(video_name, fourcc, frame_fps, (frame_width, frame_height))


classes = ['car']


while True:
    fps_start = time.time()
    ret, frame = cap.read()
    if not ret:
        print('Frame not found')
        break


    result = model(frame, stream=True, conf=0.5)


    for i in result:
        for n in i.boxes:
            cls = int(n.cls[0])
            label = model.names[cls]
            conf = float(n.conf[0])


            if label not in classes:
                continue



            x, y, w, h = map(int, n.xyxy[0])
            cv2.rectangle(frame, (x, y), (w, h), (255, 255, 0), 2)
            cv2.putText(frame, f'{label} {conf * 100:.1f}%',
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 0, 0), 2)


    fps_end = time.time()
    fps = 1 / (fps_end - fps_start)
    cv2.putText(frame, f'FPS: {round(fps, 1)}',
                (50, 300), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)


    cv2.putText(frame, 'AI - 5 Test Project', (300, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 30, 200), 4)

    current_time = datetime.datetime.now().strftime('%d-%m-%Y %H:%M:%S')
    cv2.putText(frame, current_time,
                (50, 300), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    cv2.imshow('Video', frame)


    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('s'):
        cv2.imwrite(image_path, frame)
        cv2.putText(frame, 'Saved', (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 4)
        cv2.imshow('S for take photo',frame)
        cv2.waitKey(3)
    if key == ord('v'):
        out = cv2.VideoWriter(video_path, fourcc, frame_fps, (frame_width, frame_height))

cap.release()
cv2.destroyAllWindows()


