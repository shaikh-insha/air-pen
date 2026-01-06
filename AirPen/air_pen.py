import cv2  # type: ignore
import numpy as np  # type: ignore
import mediapipe as mp  # type: ignore

# -------------------------------
# GLOBALS
# -------------------------------
prev_x, prev_y = None, None
drawing = False
current_color = (0, 0, 255)  # Default red color (BGR)
last_color_change_time = 0
last_reset_time = 0
thumbs_up_start_time = None
THUMBS_UP_HOLD_TIME = 1.5  # Hold for 1.5 seconds to quit

# Canvas configuration
canvas_width = 640
canvas_height = 480
canvas = np.ones((canvas_height, canvas_width, 3), dtype=np.uint8) * 255

# Drawing settings
BRUSH_SIZE = 5
MAX_JUMP = 50  # Maximum distance between points to draw

# Color palette configuration
COLOR_PALETTE = [
    (0, 0, 255),    # Red
    (0, 255, 0),    # Green
    (255, 0, 0),    # Blue
    (0, 255, 255),  # Yellow
    (255, 0, 255),  # Magenta
    (255, 255, 0),  # Cyan
    (0, 0, 0),      # Black
    (128, 128, 128), # Gray
]
PALETTE_SIZE = 35
PALETTE_MARGIN = 10
PALETTE_X = canvas_width - PALETTE_SIZE - PALETTE_MARGIN  # On camera view
PALETTE_Y_START = PALETTE_MARGIN

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils


def draw_color_palette(image):
    """Draw color palette overlay on image (camera or canvas)."""
    for i, color in enumerate(COLOR_PALETTE):
        y = PALETTE_Y_START + i * (PALETTE_SIZE + 5)
        x = PALETTE_X
        
        # Draw color box
        cv2.rectangle(image, (x, y), (x + PALETTE_SIZE, y + PALETTE_SIZE), 
                     color, -1)
        # Draw border - highlight current color
        border_color = (255, 255, 255) if color == current_color else (100, 100, 100)
        border_thickness = 3 if color == current_color else 1
        cv2.rectangle(image, (x, y), (x + PALETTE_SIZE, y + PALETTE_SIZE), 
                     border_color, border_thickness)
    
    return image


def get_color_at_position(x, y):
    """Get color from palette at given position, or None if not on palette."""
    if PALETTE_X <= x <= PALETTE_X + PALETTE_SIZE:
        for i in range(len(COLOR_PALETTE)):
            palette_y = PALETTE_Y_START + i * (PALETTE_SIZE + 5)
            if palette_y <= y <= palette_y + PALETTE_SIZE:
                return COLOR_PALETTE[i]
    return None


def is_pinch(landmarks, image_width, image_height):
    """Check if index finger and thumb are pinching (close together)."""
    # Get index finger tip (landmark 8) and thumb tip (landmark 4)
    index_tip = landmarks[8]
    thumb_tip = landmarks[4]
    
    index_x = int(index_tip.x * image_width)
    index_y = int(index_tip.y * image_height)
    thumb_x = int(thumb_tip.x * image_width)
    thumb_y = int(thumb_tip.y * image_height)
    
    # Calculate distance between index and thumb
    distance = np.sqrt((index_x - thumb_x)**2 + (index_y - thumb_y)**2)
    
    # Pinch if distance is less than 30 pixels
    return distance < 30, (index_x, index_y), (thumb_x, thumb_y)


def get_index_tip(landmarks, image_width, image_height):
    """Get index finger tip position."""
    index_tip = landmarks[8]
    x = int(index_tip.x * image_width)
    y = int(index_tip.y * image_height)
    return x, y


def is_v_gesture(landmarks):
    """Detect V gesture (peace sign) - index and middle fingers extended, others closed."""
    # Finger landmarks: thumb=4, index=8, middle=12, ring=16, pinky=20
    # PIP joints: index=6, middle=10, ring=14, pinky=18
    
    # Check if index finger is extended (tip above PIP)
    index_tip = landmarks[8]
    index_pip = landmarks[6]
    index_extended = index_tip.y < index_pip.y
    
    # Check if middle finger is extended (tip above PIP)
    middle_tip = landmarks[12]
    middle_pip = landmarks[10]
    middle_extended = middle_tip.y < middle_pip.y
    
    # Check if ring finger is closed (tip below PIP)
    ring_tip = landmarks[16]
    ring_pip = landmarks[14]
    ring_closed = ring_tip.y > ring_pip.y
    
    # Check if pinky is closed (tip below PIP)
    pinky_tip = landmarks[20]
    pinky_pip = landmarks[18]
    pinky_closed = pinky_tip.y > pinky_pip.y
    
    # V gesture: index and middle extended, ring and pinky closed
    return index_extended and middle_extended and ring_closed and pinky_closed


def is_thumbs_up(landmarks):
    """Detect thumbs up gesture - thumb extended upward, other fingers closed."""
    # Thumb landmarks: tip=4, IP=3, MCP=2
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    thumb_mcp = landmarks[2]
    
    # Thumb pointing UP (tip significantly above IP and MCP) - stricter
    # Require at least 0.05 difference to avoid false positives
    thumb_pointing_up = (thumb_tip.y < thumb_ip.y - 0.05 and 
                        thumb_tip.y < thumb_mcp.y - 0.05)
    
    # Thumb extended outward (away from hand base) - required
    # Require more significant extension to avoid false positives
    thumb_extended = abs(thumb_tip.x - thumb_mcp.x) > 0.05
    
    # Check if other fingers are closed (tips below PIPs)
    # Index finger
    index_tip = landmarks[8]
    index_pip = landmarks[6]
    index_closed = index_tip.y > index_pip.y
    
    # Middle finger
    middle_tip = landmarks[12]
    middle_pip = landmarks[10]
    middle_closed = middle_tip.y > middle_pip.y
    
    # Ring finger
    ring_tip = landmarks[16]
    ring_pip = landmarks[14]
    ring_closed = ring_tip.y > ring_pip.y
    
    # Pinky
    pinky_tip = landmarks[20]
    pinky_pip = landmarks[18]
    pinky_closed = pinky_tip.y > pinky_pip.y
    
    # All fingers must be closed (stricter requirement)
    all_fingers_closed = index_closed and middle_closed and ring_closed and pinky_closed
    
    # Thumbs up: thumb pointing up significantly, thumb extended outward, all fingers closed
    return thumb_pointing_up and thumb_extended and all_fingers_closed


# -------------------------------
# MAIN PROGRAM
# -------------------------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, canvas_width * 2)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, canvas_height)

print("\nGestures:")
print(" - Point with index finger to draw")
print(" - Pinch (index + thumb) on color palette to select color")
print(" - Show V sign (index + middle) to reset canvas")
print(" - Thumbs up to quit")
print("\nKeyboard:")
print(" - R - Clear canvas (backup)")
print(" - Q - Quit (backup)\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (canvas_width, canvas_height))
    
    # Convert BGR to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    
    # Draw color palette on camera frame (for pinch selection)
    frame = draw_color_palette(frame)
    
    # Draw hand landmarks
    quit_program = False
    current_time = cv2.getTickCount()
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            h, w, _ = frame.shape
            
            # Check for thumbs up gesture (quit) - requires holding for confirmation
            if is_thumbs_up(hand_landmarks.landmark):
                if thumbs_up_start_time is None:
                    thumbs_up_start_time = current_time
                
                # Calculate how long gesture has been held
                hold_duration = (current_time - thumbs_up_start_time) / cv2.getTickFrequency()
                remaining_time = THUMBS_UP_HOLD_TIME - hold_duration
                
                if hold_duration >= THUMBS_UP_HOLD_TIME:
                    # Gesture held long enough - quit
                    cv2.putText(frame, "QUITTING...", (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
                    quit_program = True
                else:
                    # Show countdown
                    cv2.putText(frame, f"THUMBS UP - HOLD {remaining_time:.1f}s", (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                    # Draw progress bar
                    progress = hold_duration / THUMBS_UP_HOLD_TIME
                    bar_width = 200
                    bar_height = 20
                    cv2.rectangle(frame, (10, 90), (10 + bar_width, 90 + bar_height), (100, 100, 100), -1)
                    cv2.rectangle(frame, (10, 90), (10 + int(bar_width * progress), 90 + bar_height), (0, 255, 0), -1)
                continue
            else:
                # Reset timer if gesture is not detected
                thumbs_up_start_time = None
            
            # Check for V gesture (reset canvas)
            if is_v_gesture(hand_landmarks.landmark):
                cv2.putText(frame, "V GESTURE - RESET", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 3)
                # Debounce reset gesture
                if (current_time - last_reset_time) > cv2.getTickFrequency() * 0.5:
                    canvas[:] = 255
                    prev_x, prev_y = None, None
                    last_reset_time = current_time
                    print("Canvas cleared (V gesture)")
                continue
            
            # Check for pinch gesture
            is_pinching, index_pos, thumb_pos = is_pinch(
                hand_landmarks.landmark, w, h)
            
            if is_pinching:
                # Pinch detected - check if on color palette
                pinch_x = (index_pos[0] + thumb_pos[0]) // 2
                pinch_y = (index_pos[1] + thumb_pos[1]) // 2
                
                # Check if pinch is on color palette (with debouncing)
                selected_color = get_color_at_position(pinch_x, pinch_y)
                current_time = cv2.getTickCount()
                if selected_color is not None and selected_color != current_color:
                    # Only change color if enough time has passed (debounce)
                    if (current_time - last_color_change_time) > cv2.getTickFrequency() * 0.3:
                        current_color = selected_color
                        last_color_change_time = current_time
                        print(f"Color selected: RGB{current_color[::-1]}")
                
                # Draw pinch indicator
                cv2.circle(frame, index_pos, 10, (255, 255, 0), -1)
                cv2.circle(frame, thumb_pos, 10, (255, 255, 0), -1)
                cv2.line(frame, index_pos, thumb_pos, (255, 255, 0), 2)
                cv2.putText(frame, "PINCH", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            else:
                # Get index finger tip for drawing
                index_x, index_y = get_index_tip(hand_landmarks.landmark, w, h)
                
                # Draw indicator on camera feed
                cv2.circle(frame, (index_x, index_y), 8, (0, 255, 0), -1)
                cv2.putText(frame, "Drawing", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Draw on canvas
                if prev_x is not None:
                    dist = np.sqrt((index_x - prev_x)**2 + (index_y - prev_y)**2)
                    if dist < MAX_JUMP:
                        cv2.line(canvas, (prev_x, prev_y), (index_x, index_y), 
                                current_color, BRUSH_SIZE)
                
                prev_x, prev_y = index_x, index_y
    else:
        prev_x, prev_y = None, None
    
    # Show current color indicator
    cv2.putText(frame, f"Color: RGB{current_color[::-1]}", (10, frame.shape[0] - 10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, current_color, 2)
    
    # Combine camera and canvas
    combined = np.hstack((frame, canvas))
    cv2.imshow("Air Pen - Finger Drawing | V=Reset  Thumbs Up=Quit", combined)
    
    # Quit if thumbs up detected
    if quit_program:
        print("Quitting (thumbs up gesture detected)...")
        break
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        canvas[:] = 255
        prev_x, prev_y = None, None
        print("Canvas cleared (keyboard)")

cap.release()
cv2.destroyAllWindows()
hands.close()
