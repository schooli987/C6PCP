import cv2
import mediapipe as mp
import random
import time

# --- MediaPipe setup ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

FINGER_TIPS = [8, 12, 16, 20]  

def get_hand_gesture(hand_landmarks):
    """Return 'Rock' | 'Paper' | 'Scissors' | 'Unknown'"""
    fingers = []
    for tip in FINGER_TIPS:
        fingers.append(1 if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y else 0)

    if fingers == [0, 0, 0, 0]:
        return "Rock"
    if fingers == [1, 1, 1, 1]:
        return "Paper"
    if fingers[0] == 1 and fingers[1] == 1 and fingers[2] == 0 and fingers[3] == 0:
        return "Scissors"
    return "Unknown"

# --- Game Setup ---
moves = ["Rock", "Paper", "Scissors"]
score = 0
state = "NEW_ROUND"
target_move = None
round_start = None
TIME_LIMIT = 3  # seconds to respond

cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    user_move = "Waiting..."

    if state == "NEW_ROUND":
        target_move = random.choice(moves)
        round_start = time.time()
        state = "WAIT_USER"

    elif state == "WAIT_USER":
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            user_move = get_hand_gesture(hand_landmarks)

            if user_move == target_move:
                score += 1
                state = "NEW_ROUND"

        # Check timeout
        if time.time() - round_start > TIME_LIMIT:
            state = "GAME_OVER"

    elif state == "GAME_OVER":
        cv2.putText(frame, "GAME OVER!", (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        cv2.putText(frame, f"Final Score: {score}", (100, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 200, 255), 3)
        cv2.imshow("Simon Says", frame)
        cv2.waitKey(3000)
        break

    # --- UI Text ---
    if state in ["WAIT_USER", "NEW_ROUND"]:
        cv2.putText(frame, f"Simon Says: {target_move}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 150, 255), 3)
        cv2.putText(frame, f"Your Move: {user_move}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 100), 2)
        cv2.putText(frame, f"Score: {score}", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 50), 2)

    cv2.imshow("Simon Says", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
