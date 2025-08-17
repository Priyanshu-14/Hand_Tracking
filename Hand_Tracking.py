import numpy as np
import math

import cv2
import mediapipe as mp

# compulsory to implement mediapipe functions
mpHands = mp.solutions.hands

canvas = np.zeros((480, 640, 3), dtype=np.uint8)
prev_x, prev_y = 0, 0

# has five parameters, static_image_mode = false, max_hands, model_complexity, min_detection_confidence, min_tracking_confidence
# if true, it will do the detection everytime making the model slow
# we keep it false to track the landmarks instead, if above a certain confidence level
# can specify the maximum number of hands and the confidence levels for both detection and tracking
hands = mpHands.Hands()

# this is the function to draw the neccesary coordinates and curves on our images
mpDraw = mp.solutions.drawing_utils

def FindHands(frame):
    global prev_x, prev_y, canvas
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    h, w, c = frame.shape

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            lm_list = []
            for id, lm in enumerate(handLms.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((cx, cy))

            if lm_list and len(lm_list) >= 9:
                thumb_tip = lm_list[4]
                index_tip = lm_list[8]

                # Calculate distance between thumb and index finger
                distance = math.hypot(index_tip[0] - thumb_tip[0], index_tip[1] - thumb_tip[1])

                if distance > 40:
                    if prev_x == 0 and prev_y == 0:
                        prev_x, prev_y = index_tip
                    cv2.line(canvas, (prev_x, prev_y), index_tip, (255, 0, 0), 5)
                    prev_x, prev_y = index_tip
                else:
                    prev_x, prev_y = 0, 0

            mpDraw.draw_landmarks(frame, handLms, mpHands.HAND_CONNECTIONS)

    return frame


def main():
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        frame = cv2.flip(frame, 1)

        frame = FindHands(frame)
    
        # Merge canvas with live frame
        gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, inv = cv2.threshold(gray_canvas, 50, 255, cv2.THRESH_BINARY_INV)
        inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
        frame = cv2.bitwise_and(frame, inv)
        frame = cv2.bitwise_or(frame, canvas)

        cv2.imshow('Live Drawing', frame)

        if cv2.waitKey(20) & 0xFF == ord('x'):
            break

    cv2.destroyAllWindows()
    cap.release()

if __name__ == "__main__":
    main()
