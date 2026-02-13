import cv2
import torch
import matplotlib.pyplot as plt
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import mediapipe as mp
import os

# --- 1. SETUP MIDAS DEPTH MODEL ---
print("Loading MiDaS model...")
model_type = "MiDaS_small"  # MiDaS v2.1 - Small (use 'DPT_Large' or 'DPT_Hybrid' for better accuracy but slower)
midas = torch.hub.load("intel-isl/MiDaS", model_type)

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
midas.to(device)
midas.eval()

# Load transforms to resize and normalize the image for MiDaS
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")

if model_type == "DPT_Large" or model_type == "DPT_Hybrid":
    transform = midas_transforms.dpt_transform
else:
    transform = midas_transforms.small_transform

# --- 2. SETUP MEDIAPIPE HAND MODEL ---
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
if not os.path.exists(MODEL_PATH):
    print(f"ERROR: Model '{MODEL_PATH}' not found! Download it.")
    exit(1)

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

# --- 3. CAPTURE LOOP ---
cap = cv2.VideoCapture(0)

# OBSTACLE THRESHOLD: Adjust this value based on your room lighting and camera.
# Higher = detect closer objects only. Lower = detect objects further away.
DEPTH_THRESHOLD = 500 

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # --- A. DEPTH ESTIMATION (MiDaS) ---
    # 1. Transform input for MiDaS
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_batch = transform(img).to(device)

    # 2. Predict depth
    with torch.no_grad():
        prediction = midas(input_batch)

        # Resize to original image resolution
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_map = prediction.cpu().numpy()

    # 3. Check for Obstacles in Center ROI (Region of Interest)
    h, w = depth_map.shape
    center_y, center_x = h // 2, w // 2
    roi_size = 100 # check 100x100 box in center
    
    roi = depth_map[center_y-roi_size:center_y+roi_size, center_x-roi_size:center_x+roi_size]
    avg_depth = np.mean(roi)

    obstacle_detected = False
    if avg_depth > DEPTH_THRESHOLD:
        obstacle_detected = True

    # --- B. HAND GESTURE RECOGNITION (MediaPipe) ---
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img)
    detection_result = detector.detect(mp_image)
    
    command = "HOVER"
    color = (255, 255, 0) # Cyan

    if detection_result.hand_landmarks:
        for landmarks in detection_result.hand_landmarks:
            # ... (Inside your loop) ...
            
            # 1. Define Thumb Landmarks (Tip=4, MCP/Base=2)
            thumb_tip = landmarks[4]
            thumb_mcp = landmarks[2]

            # 2. Check 4 Fingers (Index to Pinky)
            fingers_open = []
            tips = [8, 12, 16, 20]
            pips = [6, 10, 14, 18] # Knuckles
            
            for i in range(4):
                # Check if Tip is HIGHER than Knuckle (y increases downwards)
                fingers_open.append(landmarks[tips[i]].y < landmarks[pips[i]].y)
            
            fingers_count = sum(fingers_open)
            
            # 3. Decision Logic
            command = "HOVER"
            color = (255, 255, 0) # Cyan default

            # A. MOVE FORWARD (Palm Open)
            if fingers_count == 4:
                command = "FORWARD" 
                color = (0, 255, 0) # Green

            # B. CHECK THUMB GESTURES (When 4 fingers are closed)
            elif fingers_count == 0:
                # Calculate vertical distance between Thumb Tip and Base
                # We use a threshold (0.05) to ensure the thumb is actually extended, not just a fist.
                
                # Case 1: Thumbs Up (Tip is significantly ABOVE base)
                if thumb_tip.y < thumb_mcp.y - 0.05:
                    command = "UP"
                    color = (255, 255, 0) # Yellow
                
                # Case 2: Thumbs Down (Tip is significantly BELOW base)
                elif thumb_tip.y > thumb_mcp.y + 0.05:
                    command = "DOWN"
                    color = (0, 165, 255) # Orange
                
                # Case 3: Fist (Thumb is tucked in or horizontal)
                else:
                    command = "STOP"
                    color = (0, 0, 255) # Red

    # --- C. FINAL LOGIC CONTROLLER ---
    
    final_status = command
    
    if obstacle_detected:
        if command == "FORWARD":
            final_status = "BLOCKED (OBSTACLE)"
            color = (0, 0, 255) # Red warning
        else:
            final_status = f"{command} (Obstacle Near)"

    # --- D. VISUALIZATION ---
    
    # 1. Normalize depth map for visualization (0-255 grayscale)
    depth_display = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    depth_display = cv2.applyColorMap(depth_display, cv2.COLORMAP_MAGMA)
    
    # 2. Draw Obstacle Warning
    if obstacle_detected:
        cv2.putText(frame, "WARNING: OBSTACLE", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        cv2.rectangle(frame, (center_x-roi_size, center_y-roi_size), (center_x+roi_size, center_y+roi_size), (0,0,255), 3)
    else:
        cv2.rectangle(frame, (center_x-roi_size, center_y-roi_size), (center_x+roi_size, center_y+roi_size), (0,255,0), 2)

    # 3. Draw Gesture Command
    cv2.putText(frame, f"CMD: {final_status}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
    cv2.putText(frame, f"Depth: {int(avg_depth)}", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    # Show both windows
    cv2.imshow('RGB Feed', frame)
    cv2.imshow('Depth Map', depth_display)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()