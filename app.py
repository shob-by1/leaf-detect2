from flask import Flask, render_template, Response, jsonify
from camera import VideoCamera   # <<<<< USE YOUR CORRECT CAMERA CLASS
import cv2

app = Flask(__name__)

camera = None   # global instance


# ---------------------------
# ROUTES
# ---------------------------

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/start_camera')
def start_camera():
    global camera

    if camera is None:
        try:
            camera = VideoCamera(0)   # webcam index
            return jsonify({'status': 'camera started'})
        except Exception as e:
            print("Camera start error:", e)
            return jsonify({'status': 'error', 'message': str(e)})
    else:
        return jsonify({'status': 'already running'})


@app.route('/stop_camera')
def stop_camera():
    global camera
    camera = None
    return jsonify({'status': 'camera stopped'})


def generate_frames():
    global camera

    while True:
        if camera is None:
            continue

        frame = camera.get_frame()

        if frame:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        else:
            continue


@app.route('/video_feed')
def video_feed():
    global camera

    if camera is None:
        try:
            camera = VideoCamera(0)
        except Exception as e:
            print("Video feed error:", e)
            return "Camera error"

    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ---------------------------
# START SERVER
# ---------------------------
if __name__ == "__main__":
    print("Starting Flask Server...")
    app.run(host="0.0.0.0", port=5000, debug=True)
