#GROUP-3
#NAME: KAUSHIK BUDIDA & PREMA LATHA KOLUKULAPALLY


import cv2
import mediapipe as mp
import pandas as pd
import time
import os

# Mediapipe hand tracking
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_drawing = mp.solutions.drawing_utils

# File path (saves csv file)
csv_file = "gesture_log.csv"

# Return: New user number based on existing records in CSV (starts from 1 if file not found)
user_counter = 1
if os.path.exists(csv_file):
    existing_df = pd.read_csv(csv_file)
    if "user" in existing_df.columns and not existing_df.empty:
        user_counter = existing_df["user"].str.extract('(\d+)').astype(int).max().values[0] + 1

# Return: An empty DataFrame to log user, gesture, start and end time
df = pd.DataFrame(columns=["user", "gesture", "start_time", "end_time"])

last_logged_gesture = ""
gesture_start_time = None
correct_attempts = 0

# Return: Elapsed time in seconds as string
def seconds_since(start):
    return str(int(time.time() - start))

# Return: Gesture label ('A', 'B', 'C', 'D') or None if unknown
def detect_gesture(landmarks):
    fingers = []
    tip_ids = [4, 8, 12, 16, 20]

    # Thumb
    fingers.append(landmarks[tip_ids[0]].x < landmarks[tip_ids[0] - 1].x)

    # Other 4 fingers
    for id in range(1, 5):
        fingers.append(landmarks[tip_ids[id]].y < landmarks[tip_ids[id] - 2].y)
# Match finger patterns to gesture
    if fingers == [False, True, False, False, False]:
        return "A"
    elif fingers == [False, True, True, False, False]:
        return "B"
    elif fingers == [True, True, True, True, True]:
        return "C"
    elif fingers == [True, False, False, False, False]:
        return "D"  
    return None

# Return: Live video stream and gesture labels for UI
cap = cv2.VideoCapture(0)
image_labels = ["A", "B", "C", "D"] 

session_start_time = time.time()

# Return: Interactive video UI, saved gestures to DataFrame
try:
    while True:
        current_time_sec = time.time()
        elapsed = current_time_sec - session_start_time

        if elapsed > 60:  # Stop after 1 minute
            if last_logged_gesture:
                df = pd.concat([df, pd.DataFrame([{
                    "user": f"User {user_counter}",
                    "gesture": last_logged_gesture,
                    "start_time": gesture_start_time,
                    "end_time": seconds_since(session_start_time)
                }])], ignore_index=True)
            break

        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        gesture = None

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                gesture = detect_gesture(hand_landmarks.landmark)

                if gesture:
                    if gesture != last_logged_gesture:
                        if last_logged_gesture:
                            df = pd.concat([df, pd.DataFrame([{
                                "user": f"User {user_counter}",
                                "gesture": last_logged_gesture,
                                "start_time": gesture_start_time,
                                "end_time": seconds_since(session_start_time)
                            }])], ignore_index=True)
                        gesture_start_time = seconds_since(session_start_time)
                        last_logged_gesture = gesture
                        correct_attempts += 1
                        print(f"Gesture {gesture} started at {gesture_start_time} sec")

        # Return: Visual cues for recognized gestures
        start_x = 50
        for label in image_labels:
            color = (0, 255, 0) if gesture == label else (255, 255, 255)
            cv2.rectangle(frame, (start_x, 50), (start_x + 100, 150), color, -1)
            cv2.putText(frame, label, (start_x + 35, 115), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            start_x += 120

        # Return: User number and correct gesture count
        cv2.putText(frame, f"User: {user_counter}", (10, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"Correct: {correct_attempts}", (10, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Show the live video feed
        cv2.imshow("Hand Gesture Interface", frame)
        key = cv2.waitKey(1)
        if key == ord('q'):   # manual quit option 
            break
finally:
    cap.release()
    cv2.destroyAllWindows()

    # Save gesture data in CSV
    if not df.empty:
        if os.path.exists(csv_file):
            df.to_csv(csv_file, mode='a', index=False, header=False)
        else:
            df.to_csv(csv_file, index=False)

    print(f"\nSession complete for User {user_counter}")
    print(f"Correct gestures: {correct_attempts}")
    print(f"Data saved to {csv_file}")
