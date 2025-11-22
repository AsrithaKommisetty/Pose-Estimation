
import cv2
import mediapipe as mp
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
from comtypes import CLSCTX_ALL
import time

# Initialize MediaPipe pose and drawing modules
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Initialize Video Capture
cap = cv2.VideoCapture(0)

# Volume setup (Windows with Pycaw)
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume = interface.QueryInterface(IAudioEndpointVolume)

# Gesture detection thresholds
LEFT_HAND_RAISED_THRESHOLD = 0.5
RIGHT_HAND_RAISED_THRESHOLD = 0.5

def detect_gesture(landmarks):
    # Left hand raised check
    left_wrist_y = landmarks[mp_pose.PoseLandmark.LEFT_WRIST].y
    left_shoulder_y = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].y
    left_hand_raised = left_wrist_y < left_shoulder_y - LEFT_HAND_RAISED_THRESHOLD

    # Right hand raised check
    right_wrist_y = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].y
    right_shoulder_y = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].y
    right_hand_raised = right_wrist_y < right_shoulder_y - RIGHT_HAND_RAISED_THRESHOLD

    if left_hand_raised and right_hand_raised:
        return "Both Hands Raised"
    elif left_hand_raised:
        return "Left Hand Raised"
    elif right_hand_raised:
        return "Right Hand Raised"
    else:
        return "No Hands Raised"

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    last_update_time = time.time()
    stable_gesture = "No Hands Raised"
    gesture_count = 0  # counter for stability
    last_detected = "No Hands Raised"

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            gesture = detect_gesture(results.pose_landmarks.landmark)

            # Stability filter: only accept if repeated 5 frames
            if gesture == last_detected:
                gesture_count += 1
            else:
                gesture_count = 0
            last_detected = gesture

            if gesture_count > 5:
                stable_gesture = gesture
                gesture_count = 0  # reset for next update

            # Update volume only when stable gesture detected
            current_time = time.time()
            if current_time - last_update_time > 0.2:
                currentVol = volume.GetMasterVolumeLevelScalar()

                if stable_gesture == "Right Hand Raised":
                    volume.SetMasterVolumeLevelScalar(min(currentVol + 0.05, 1.0), None)

                elif stable_gesture == "Left Hand Raised":
                    volume.SetMasterVolumeLevelScalar(max(currentVol - 0.05, 0.0), None)

                elif stable_gesture == "Both Hands Raised":
                    volume.SetMasterVolumeLevelScalar(0.5, None)

                last_update_time = current_time

        # --- Draw stable gesture on screen ---
        cv2.putText(frame, stable_gesture, (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # --- Draw Volume Bar ---
        currentVol = volume.GetMasterVolumeLevelScalar()
        bar_height = int(currentVol * 300)  # scale bar height
        cv2.rectangle(frame, (50, 400), (100, 100), (200, 200, 200), 2)  # outline
        cv2.rectangle(frame, (50, 400 - bar_height), (100, 400), (0, 255, 0), -1)  # fill
        cv2.putText(frame, f"{int(currentVol*100)}%", (50, 430),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Display frame
        cv2.imshow("Pose Estimation & Gesture Recognition", frame)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

