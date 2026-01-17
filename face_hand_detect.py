import cv2
import mediapipe as mp
import math
import numpy as np

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Face Detector
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
face_options = FaceDetectorOptions(
    base_options=BaseOptions(model_asset_path="C:/Users/Mohammed Sohel/OneDrive/Desktop/ShadowDepthVision/blaze_face_short_range.tflite"),
    running_mode=VisionRunningMode.IMAGE
)
face_detector = FaceDetector.create_from_options(face_options)

# Hand Detector
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="C:/Users/Mohammed Sohel/OneDrive/Desktop/ShadowDepthVision/hand_landmarker.task"),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2
)
hand_detector = HandLandmarker.create_from_options(hand_options)

# Calibration factor (pixels per cm) — adjust after measuring with a ruler
PIXELS_PER_CM = 37 

def calculate_distance(x1, y1, x2, y2):
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

def pixels_to_cm(pixel_distance):
    return pixel_distance / PIXELS_PER_CM

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)

    mouth_x, mouth_y, bbox = None, None, None

    # Face detection
    face_result = face_detector.detect(mp_image)
    if face_result.detections:
        for d in face_result.detections:
            bbox = d.bounding_box
            cv2.rectangle(frame,
                          (bbox.origin_x, bbox.origin_y),
                          (bbox.origin_x + bbox.width, bbox.origin_y + bbox.height),
                          (0, 255, 0), 2)

            # Estimate mouth center 
            mouth_x = bbox.origin_x + bbox.width // 2
            mouth_y = bbox.origin_y + int(bbox.height * 0.75)
            cv2.circle(frame, (mouth_x, mouth_y), 5, (0, 255, 0), -1)

    # Hand detection
    hand_result = hand_detector.detect(mp_image)
    if hand_result.hand_landmarks:
        for idx, landmarks in enumerate(hand_result.hand_landmarks):
            h, w, _ = frame.shape

           
            for lm in landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 2, (255, 255, 255), -1)

            # Draw connections
            connections = [
                (0,1),(1,2),(2,3),(3,4),
                (0,5),(5,6),(6,7),(7,8),
                (0,9),(9,10),(10,11),(11,12),
                (0,13),(13,14),(14,15),(15,16),
                (0,17),(17,18),(18,19),(19,20)
            ]
            for start, end in connections:
                x1, y1 = int(landmarks[start].x * w), int(landmarks[start].y * h)
                x2, y2 = int(landmarks[end].x * w), int(landmarks[end].y * h)
                cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

           
            if hand_result.handedness:
                label = hand_result.handedness[idx][0].category_name
                score = hand_result.handedness[idx][0].score
                cx, cy = int(landmarks[0].x * w), int(landmarks[0].y * h)
                cv2.putText(frame, f"{label} ({score:.2f})", (cx, cy-20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

            # Distance to mouth (using fingertip)
            if mouth_x and mouth_y:
                fingertip = landmarks[8]
                finger_x, finger_y = int(fingertip.x * w), int(fingertip.y * h)
                cv2.circle(frame, (finger_x, finger_y), 5, (0,0,255), -1)

                distance_px = calculate_distance(finger_x, finger_y, mouth_x, mouth_y)
                distance_cm = pixels_to_cm(distance_px)

                cv2.putText(frame, f"Distance: {distance_cm:.2f} cm", (finger_x+10, finger_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

                # Action trigger
                if distance_cm < 2.0:  # threshold in cm
                    cv2.putText(frame, "Action: Touching Face", (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)

    # Shadow Heatmap Overlay + Separate Window
    if bbox is not None:
        face_roi = frame[bbox.origin_y:bbox.origin_y+bbox.height,
                         bbox.origin_x:bbox.origin_x+bbox.width]

        if face_roi.size > 0:
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
            norm = norm.astype('uint8')

            heatmap = cv2.applyColorMap(norm, cv2.COLORMAP_JET)

            overlay = cv2.addWeighted(face_roi, 0.3, heatmap, 0.7, 0)
            frame[bbox.origin_y:bbox.origin_y+bbox.height,
                  bbox.origin_x:bbox.origin_x+bbox.width] = overlay

            # Show heatmap separately
            cv2.imshow("Shadow Heatmap", heatmap)

   
    cv2.imshow("Shadow Depth Vision Demo", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()