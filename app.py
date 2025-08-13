import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def count_fingers(hand_landmarks, img_shape):
    # Basic finger count using y-coordinate of tips vs PIP joints
    # Tip ids: 8 (index), 12 (middle), 16 (ring), 20 (pinky)
    tip_ids = [8, 12, 16, 20]
    count = 0
    for tid in tip_ids:
        tip = hand_landmarks.landmark[tid]
        pip = hand_landmarks.landmark[tid - 2]
        if tip.y < pip.y:
            count += 1
    return count

cap = cv2.VideoCapture(0)
with mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.6, min_tracking_confidence=0.6) as hands:
    while True:
        success, frame = cap.read()
        if not success:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        finger_count = 0
        if result.multi_hand_landmarks:
            for handLms in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
                finger_count = count_fingers(handLms, frame.shape)
        cv2.putText(frame, f"Fingers: {finger_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        cv2.imshow("Hand Gesture Control (Demo)", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
            break
cap.release()
cv2.destroyAllWindows()
