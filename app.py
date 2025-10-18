from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
import tensorflow as tf

app = Flask(__name__)

# Camera
camera = cv2.VideoCapture(0)
latest_frame = None

# Load model
model = tf.keras.models.load_model("gesture_model_augmented.h5")
classes = ["hello", "yes", "no", "victory"]
emoji_map = {"hello": "👋", "yes": "👍", "no": "👎", "victory": "✌️"}

# Default ROI
roi_params = {"x": 100, "y": 70, "w": 200, "h": 200}

def gen_frames():
    global latest_frame, roi_params
    while True:
        success, frame = camera.read()
        if not success:
            break
        latest_frame = frame.copy()
        x, y, w, h = roi_params["x"], roi_params["y"], roi_params["w"], roi_params["h"]
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

def predict_frame(frame):
    x, y, w, h = roi_params["x"], roi_params["y"], roi_params["w"], roi_params["h"]
    roi = frame[y:y+h, x:x+w]
    if roi.size == 0:
        return "No Hand", 0.0
    img = cv2.resize(roi, (64,64))/255.0
    img = np.expand_dims(img, axis=0)
    pred = model.predict(img)
    class_id = np.argmax(pred)
    confidence = np.max(pred)
    print(f"Predicted: {classes[class_id]}, Confidence: {confidence:.2f}")
    return classes[class_id], confidence

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/predict')
def predict():
    global latest_frame
    if latest_frame is None:
        return jsonify({"gesture":"Not detected","emoji":"❌","confidence":"0.00"})
    gesture, conf = predict_frame(latest_frame)
    return jsonify({
        "gesture": gesture,
        "emoji": emoji_map.get(gesture,"❓"),
        "confidence": f"{conf:.2f}"
    })

@app.route('/update_roi', methods=['POST'])
def update_roi():
    global roi_params
    data = request.json
    roi_params["x"] = int(data.get("x", roi_params["x"]))
    roi_params["y"] = int(data.get("y", roi_params["y"]))
    roi_params["w"] = int(data.get("w", roi_params["w"]))
    roi_params["h"] = int(data.get("h", roi_params["h"]))
    return jsonify({"status":"ROI updated","roi":roi_params})

if __name__ == "__main__":
    app.run(debug=True)
