import cv2
import os

# ===== CONFIGURATION =====
BASE_DIR = r"C:\Users\divya\myproject\dataset"   # main dataset folder
GESTURE_NAME = input("Enter gesture name (e.g. hello, yes, no): ").strip()
NUM_IMAGES = int(input("Enter number of images to capture: "))

# Create gesture folder
gesture_path = os.path.join(BASE_DIR, GESTURE_NAME)
os.makedirs(gesture_path, exist_ok=True)

# Start webcam
cap = cv2.VideoCapture(0)
print(f"[INFO] Collecting {NUM_IMAGES} images for gesture: {GESTURE_NAME}")
print("[INFO] Press 'c' to capture image, 'q' to quit")

count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Flip for natural feel
    frame = cv2.flip(frame, 1)

    # ROI (Region of Interest) box
    x, y, w, h = 200, 100, 300, 300
    roi = frame[y:y+h, x:x+w]

    cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
    cv2.putText(frame, f"Images: {count}/{NUM_IMAGES}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.imshow("Dataset Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    # Save image when 'c' is pressed
    if key == ord('c'):
        img_path = os.path.join(gesture_path, f"{count}.jpg")
        cv2.imwrite(img_path, roi)
        count += 1
        print(f"[SAVED] {img_path}")

    # Stop when enough images
    if count >= NUM_IMAGES:
        print("[INFO] Dataset collection completed.")
        break

    # Exit if 'q' pressed
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
