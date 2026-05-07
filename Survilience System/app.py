from flask import Flask, render_template, Response
import cv2
import face_recognition
import numpy as np
import os
import requests
import time
import threading

# ============================================================
# TELEGRAM CONFIGURATION
# ============================================================
# TODO: Fill in your Bot Token and Chat ID below
TELEGRAM_BOT_TOKEN = "YOUR_TELEGRAM_BOT_TOKEN_HERE"
TELEGRAM_CHAT_ID = "YOUR_TELEGRAM_CHAT_ID_HERE"
ALERT_COOLDOWN_SECONDS = 30
last_alert_time = 0

def send_telegram_alert(image_bytes):
    """Sends an alert with the photo to Telegram via a background thread."""
    if TELEGRAM_BOT_TOKEN == "YOUR_TELEGRAM_BOT_TOKEN_HERE" or TELEGRAM_CHAT_ID == "YOUR_TELEGRAM_CHAT_ID_HERE":
        print("Telegram bot token or chat ID not configured. Skipping alert.")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    data = {"chat_id": TELEGRAM_CHAT_ID, "caption": "🚨 UNKNOWN PERSON DETECTED! 🚨"}
    files = {"photo": ("alert.jpg", image_bytes, "image/jpeg")}
    
    try:
        response = requests.post(url, data=data, files=files)
        if response.status_code == 200:
            print("Telegram alert sent successfully!")
        else:
            print(f"Failed to send Telegram alert: {response.text}")
    except Exception as e:
        print(f"Error sending Telegram alert: {e}")

app = Flask(__name__)

# ============================================================
# LOAD KNOWN FACES SAFELY
# ============================================================
known_faces = []
known_names = []

if not os.path.exists("known_faces"):
    os.makedirs("known_faces")

for filename in os.listdir('known_faces'):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        try:
            img = face_recognition.load_image_file(f"known_faces/{filename}", mode="RGB")
            enc = face_recognition.face_encodings(img)
            if len(enc) > 0:
                known_faces.append(enc[0])
                known_names.append(os.path.splitext(filename)[0])
                print(f"Loaded face: {filename}")
            else:
                print(f"No face detected in: {filename}")
        except Exception as e:
            print(f"Error processing {filename}: {e}")


# ============================================================
# CAMERA SETUP
# ============================================================
# ============================================================
# CAMERA SETUP
# ============================================================
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not camera.isOpened():
    print("❌ ERROR: Cannot open webcam")

# ============================================================
# FRAME GENERATOR
# ============================================================
def gen_frames():
    global last_alert_time
    print("gen_frames started")
    
    while True:
        success, frame = camera.read()
        if not success or frame is None:
            time.sleep(0.1)
            continue

        # Resize for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

        # Convert BGR → RGB and ensure it's contiguous for dlib
        rgb_small_frame = np.ascontiguousarray(cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB))

        # FACE RECOGNITION
        try:
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
            
            # DRAW RESULTS
            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):

                matches = face_recognition.compare_faces(known_faces, face_encoding)
                name = "Unknown"

                if len(known_faces) > 0:
                    face_distances = face_recognition.face_distance(known_faces, face_encoding)
                    best_match_index = np.argmin(face_distances)

                    if matches[best_match_index]:
                        name = known_names[best_match_index]

                # Scale back to original frame size
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4

                # Draw rectangle + name
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.putText(frame, name, (left, top - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                
                # TRIGGER ALERT FOR UNKNOWN
                if name == "Unknown":
                    current_time = time.time()
                    if current_time - last_alert_time > ALERT_COOLDOWN_SECONDS:
                        last_alert_time = current_time
                        ret_alert, alert_buffer = cv2.imencode('.jpg', frame)
                        if ret_alert:
                            threading.Thread(target=send_telegram_alert, args=(alert_buffer.tobytes(),), daemon=True).start()

        except Exception as e:
            print("Face recognition error:", e)
            # DO NOT continue here! We still want to yield the frame so the video stream doesn't freeze!

        # ENCODE FRAME FOR STREAMING
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')



# ============================================================
# ROUTES
# ============================================================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')



# ============================================================
# RUN APP
# ============================================================
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
