import cv2
import numpy as np
import tensorflow as tf
from datetime import datetime
import os
import argparse

# Drone command mapping
gesture_mapping = {
    0: "LANDING",
    1: "MOVE FORWARD", 
    2: "NO COMMAND",
    3: "HOVER",
    4: "MOVE DOWN",
    5: "MOVE UP"
}

# Color codes for different gestures (BGR format)
gesture_colors = {
    0: (0, 0, 255),      # Red for Landing
    1: (0, 255, 0),      # Green for Forward
    2: (128, 128, 128),  # Gray for No Command
    3: (255, 255, 0),    # Cyan for Hover
    4: (0, 165, 255),    # Orange for Down
    5: (255, 0, 255)     # Magenta for Up
}

def recognize_gesture(model, frame):
    """
    Recognize gesture from a frame
    """
    # Preprocess frame
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (128, 128))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)
    
    # Predict
    predictions = model.predict(img, verbose=0)
    gesture_id = np.argmax(predictions)
    confidence = predictions[0][gesture_id]
    
    return gesture_id, confidence

def draw_info_panel(frame, gesture_id, confidence, fps):
    """
    Draw information panel on frame
    """
    h, w = frame.shape[:2]
    
    # Semi-transparent overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (w-10, 150), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    # Gesture name
    gesture_name = gesture_mapping[gesture_id]
    color = gesture_colors[gesture_id]
    
    cv2.putText(frame, f"Gesture: {gesture_name}", (20, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    
    # Confidence
    conf_text = f"Confidence: {confidence*100:.1f}%"
    cv2.putText(frame, conf_text, (20, 90), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 125), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    # Instructions
    cv2.putText(frame, "Press 'q' to quit | 's' to save frame", (20, h-20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    
    return frame

def control_drone(gesture_id):
    """
    Send command to drone (placeholder - implement with your drone SDK)
    """
    command = gesture_mapping[gesture_id]
    
    # Here you would send actual commands to your drone
    # For example, if using DJI Tello:
    # if gesture_id == 1:  # Forward
    #     drone.move_forward(50)
    # elif gesture_id == 5:  # Up
    #     drone.move_up(50)
    # etc.
    
    return command

def main():
    # Allow model path override via CLI, otherwise search common filenames in script directory
    script_dir = os.path.abspath(os.path.dirname(__file__))
    parser = argparse.ArgumentParser(description='Realtime drone gesture recognition')
    parser.add_argument('--model', '-m', default=None, help='Path to trained model file')
    args = parser.parse_args()

    candidates = []
    if args.model:
        candidates.append(args.model)
    candidates += [
        os.path.join(script_dir, 'best_drone_gesture_model.h5'),
        os.path.join(script_dir, 'drone_gesture_model_final.h5'),
        'best_drone_gesture_model.h5',
        'drone_gesture_model_final.h5'
    ]

    model = None
    for path in candidates:
        if path and os.path.exists(path):
            try:
                print(f"Loading model from {path}...")
                model = tf.keras.models.load_model(path)
                print(f"Model loaded successfully from {path}")
                break
            except Exception as e:
                print(f"Failed to load model from {path}: {e}")
                continue

    if model is None:
        print("Error: Could not find or load a model. Try training first or provide --model path.")
        return
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("\n" + "="*50)
    print("DRONE GESTURE CONTROL - REAL-TIME RECOGNITION")
    print("="*50)
    print("\nGesture Commands:")
    for idx, command in gesture_mapping.items():
        print(f"  {idx}: {command}")
    print("\nControls:")
    print("  Press 'q' to quit")
    print("  Press 's' to save current frame")
    print("="*50 + "\n")
    
    # For FPS calculation
    prev_time = datetime.now()
    fps = 0
    
    # Saved frame counter
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Calculate FPS
        current_time = datetime.now()
        time_diff = (current_time - prev_time).total_seconds()
        if time_diff > 0:
            fps = 1 / time_diff
        prev_time = current_time
        
        # Recognize gesture
        gesture_id, confidence = recognize_gesture(model, frame)
        
        # Send command to drone (if connected)
        drone_command = control_drone(gesture_id)
        
        # Draw information panel
        frame = draw_info_panel(frame, gesture_id, confidence, fps)
        
        # Show frame
        cv2.imshow("Drone Gesture Control", frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\nExiting...")
            break
        elif key == ord('s'):
            # Save current frame
            filename = f"gesture_frame_{saved_count:04d}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Saved frame: {filename}")
            saved_count += 1
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("\nSession ended.")

if __name__ == "__main__":
    main()