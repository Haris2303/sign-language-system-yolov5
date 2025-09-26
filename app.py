import argparse
import io
from PIL import Image
import cv2
import numpy as np

import torch # Pastikan torch di-import
from flask import Flask, render_template, request, redirect, Response
# from ultralytics import YOLO # Tidak perlu ini jika pakai cara lama

app = Flask(__name__)

# --- PERBAIKAN: Gunakan Cara Lama untuk memuat model YOLOv5 ---
# model = torch.hub.load('ultralytics/yolov5', 'custom', path='yolov5/best.pt', force_reload=True)
model = torch.hub.load('./yolov5', 'custom', path='best_repaired_bar.pt', source='local')

# Atur parameter model
model.conf = 0.6  # confidence threshold
model.iou = 0.45   # iou threshold

def gen():
    cap=cv2.VideoCapture(0)
    while(cap.isOpened()):
        success, frame = cap.read()
        if not success:
            break
        
        frame = cv2.flip(frame, 1)

        # --- PERBAIKAN: Gunakan sintaks Cara Lama untuk deteksi ---
        # Konversi frame BGR dari OpenCV ke RGB untuk model
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Lakukan deteksi dengan argumen 'size'
        results = model(img_rgb, size=224)
        
        # Gunakan metode .render() untuk menggambar kotak
        # .render() menghasilkan list, ambil elemen pertama
        img_with_boxes = results.render()[0]
        
        # Konversi kembali ke BGR untuk ditampilkan
        img_bgr = cv2.cvtColor(img_with_boxes, cv2.COLOR_RGB2BGR)

        ret, buffer = cv2.imencode('.jpg', img_bgr)
        frame_bytes = buffer.tobytes()
        
        yield(b'--frame\r\n'
              b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ... (sisa kode Anda bisa tetap sama, tapi pastikan fungsi predict juga disesuaikan jika ingin dipakai) ...

@app.route('/')
def index():
    return render_template('webcam.html')

@app.route('/video')
def video():
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')
    
# ... (sisa kode)
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flask app exposing YOLOv5 models")
    parser.add_argument("--port", default=5000, type=int, help="port number")
    args = parser.parse_args()
    app.run(host="0.0.0.0", port=args.port)