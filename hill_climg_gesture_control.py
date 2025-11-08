import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Game controls
ACCELERATE_KEY = 'right'
BRAKE_KEY = 'left'
TILT_LEFT_KEY = 'up'
TILT_RIGHT_KEY = 'down'

# Control state
active_keys = set()
last_gesture_time = time.time()
GESTURE_COOLDOWN = 0.1  # seconds

# Initialize webcam
cap = cv2.VideoCapture(0)

def release_all_keys():
    """Release all game control keys"""
    for key in list(active_keys):
        pyautogui.keyUp(key)
        active_keys.remove(key)

def press_key(key):
    """Press a key if it's not already pressed"""
    if key not in active_keys:
        pyautogui.keyDown(key)
        active_keys.add(key)

def calculate_finger_angles(landmarks):
    """Calculate the angles of fingers to determine gestures"""
    # Get coordinates for key points
    wrist = np.array([landmarks[0].x, landmarks[0].y])
    thumb_tip = np.array([landmarks[4].x, landmarks[4].y])
    index_tip = np.array([landmarks[8].x, landmarks[8].y])
    middle_tip = np.array([landmarks[12].x, landmarks[12].y])
    ring_tip = np.array([landmarks[16].x, landmarks[16].y])
    pinky_tip = np.array([landmarks[20].x, landmarks[20].y])
    
    # Calculate vertical positions relative to wrist
    thumb_up = thumb_tip[1] < wrist[1]
    index_up = index_tip[1] < wrist[1] - 0.1
    middle_up = middle_tip[1] < wrist[1] - 0.1
    ring_up = ring_tip[1] < wrist[1] - 0.1
    pinky_up = pinky_tip[1] < wrist[1] - 0.1
    
    # Calculate hand tilt
    hand_center_x = np.mean([landmarks[i].x for i in range(21)])
    hand_tilt = hand_center_x - wrist[0]
    
    return {
        "thumb_up": thumb_up,
        "index_up": index_up,
        "middle_up": middle_up,
        "ring_up": ring_up,
        "pinky_up": pinky_up,
        "hand_tilt": hand_tilt
    }

def process_gestures(finger_data):
    """Process finger positions to determine game controls"""
    global last_gesture_time
    current_time = time.time()
    
    if current_time - last_gesture_time < GESTURE_COOLDOWN:
        return "COOLDOWN"
    
    # Release all keys first
    release_all_keys()
    
    # Accelerate - index and middle fingers up (like a peace sign)
    if finger_data["index_up"] and finger_data["middle_up"] and not finger_data["ring_up"] and not finger_data["pinky_up"]:
        press_key(ACCELERATE_KEY)
        control = "ACCELERATE"
    
    # Brake - closed fist (no fingers up)
    elif not any([finger_data["index_up"], finger_data["middle_up"], finger_data["ring_up"], finger_data["pinky_up"]]):
        press_key(BRAKE_KEY)
        control = "BRAKE"
    
    # No acceleration or brake
    else:
        control = "NEUTRAL"
    
    # Add tilt control based on hand orientation
    if finger_data["hand_tilt"] > 0.05:  # Tilted right
        press_key(TILT_RIGHT_KEY)
        control += " + TILT RIGHT"
    elif finger_data["hand_tilt"] < -0.05:  # Tilted left
        press_key(TILT_LEFT_KEY)
        control += " + TILT LEFT"
    
    last_gesture_time = current_time
    return control

print("Starting Hill Climb Racing Gesture Control")
print("Gesture Controls:")
print("- Peace sign (index + middle fingers up): Accelerate")
print("- Closed fist: Brake")
print("- Tilt hand left/right: Control vehicle tilt")
print("- Press 'q' to quit")

try:
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Failed to capture frame from webcam")
            break
        
        # Flip the image horizontally for a more intuitive mirror view
        image = cv2.flip(image, 1)
        
        # Convert the BGR image to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process the image and detect hands
        results = hands.process(image_rgb)
        
        # Draw hand landmarks
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw the hand landmarks
                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )
                
                # Process hand landmarks to determine gestures
                finger_data = calculate_finger_angles(hand_landmarks.landmark)
                control_state = process_gestures(finger_data)
                
                # Display the current control state
                cv2.putText(
                    image, 
                    f"Control: {control_state}", 
                    (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    1, 
                    (0, 255, 0), 
                    2
                )
                
                # Display hand tilt value
                cv2.putText(
                    image, 
                    f"Hand tilt: {finger_data['hand_tilt']:.2f}", 
                    (10, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, 
                    (255, 0, 0), 
                    2
                )
        else:
            # No hands detected
            release_all_keys()
            cv2.putText(
                image, 
                "No hands detected", 
                (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                (0, 0, 255), 
                2
            )
        
        # Display the image
        cv2.imshow('Hill Climb Racing Gesture Control', image)
        
        # Exit on 'q' press
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break
            
except Exception as e:
    print(f"Error: {e}")
    
finally:
    # Clean up
    release_all_keys()
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("Gesture control terminated")