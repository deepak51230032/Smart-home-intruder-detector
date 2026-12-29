from flask import Flask, render_template, Response, request, redirect, url_for, flash, jsonify
import cv2
import numpy as np
import os
import json
import threading
import time
import re
import base64
from datetime import datetime
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
import socket
import shutil

try:
    import winsound
except ImportError:
    winsound = None

from face_engine import FaceEngine

def play_warning_beep():
    if winsound:
        try:
            # Play a double-siren alert beep: 1000Hz then 800Hz
            winsound.Beep(1000, 300)
            winsound.Beep(850, 400)
        except Exception as e:
            print("Server beep failed:", e)

app = Flask(__name__)
app.secret_key = "aura_shield_secret_key"

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
KNOWN_FACES_DIR = os.path.join(DATA_DIR, "known_faces")
INTRUDERS_DIR = os.path.join(DATA_DIR, "intruders")
DB_PATH = os.path.join(DATA_DIR, "db.json")

# Ensure folders exist
os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
os.makedirs(INTRUDERS_DIR, exist_ok=True)

# Global variables
face_engine = FaceEngine(DATA_DIR)
camera = None
lock = threading.Lock()
latest_frame = None

# SSE notification queue
sse_clients = []

# Alert cooling period (in seconds) - avoid spamming alerts for the same intruder
ALERT_COOLDOWN = 15
last_alert_time = 0

# Database Thread Lock & Cache to avoid Windows concurrent write conflicts
db_lock = threading.Lock()
cached_db_data = None

def get_server_url():
    db_data = load_db()
    settings = db_data.get("settings", {})
    configured_url = settings.get("server_url", "").strip()
    if configured_url:
        return configured_url
    
    # Auto-detect local network IP
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return f"http://{ip}:5000"
    except Exception:
        return "http://localhost:5000"

def get_current_delay():
    global last_alert_time
    if last_alert_time > 0:
        time_passed = time.time() - last_alert_time
        remaining = ALERT_COOLDOWN - time_passed
        if remaining > 0:
            return f"{int(remaining)}s"
    return "0s"

def draw_hud(frame, status, access, delay):
    """Draw a styled semi-transparent dark box for HUD in the top-right corner."""
    try:
        h, w, _ = frame.shape
        x1, y1 = w - 240, 10
        x2, y2 = w - 10, 95
        
        # Semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 15, 30), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
        
        # Purple border
        cv2.rectangle(frame, (x1, y1), (x2, y2), (139, 92, 246), 1)
        
        # Text fields
        cv2.putText(frame, f"STATUS: {status}", (x1 + 10, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Color access depending on status
        if "Granted" in access:
            access_color = (0, 255, 0) # Green
        elif access == "Denied":
            access_color = (0, 0, 255) # Red
        else:
            access_color = (150, 150, 150) # Gray
            
        cv2.putText(frame, f"ACCESS: {access}", (x1 + 10, y1 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, access_color, 1, cv2.LINE_AA)
        
        # Color for delay
        delay_color = (0, 165, 255) if delay != "0s" else (150, 150, 150) # Orange if active, else Gray
        cv2.putText(frame, f"DELAY: {delay}", (x1 + 10, y1 + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.45, delay_color, 1, cv2.LINE_AA)
    except Exception as e:
        print(f"Error in draw_hud: {e}")

def load_db(force_reload=False):
    global cached_db_data
    with db_lock:
        if cached_db_data is not None and not force_reload:
            return cached_db_data
            
        if not os.path.exists(DB_PATH):
            data = {
                "settings": {
                    "intruder_detection_enabled": True,
                    "recognition_threshold": 40,
                    "email_notifications": False,
                    "email_smtp_server": "smtp.gmail.com",
                    "email_smtp_port": 587,
                    "email_sender": "",
                    "email_receiver": "",
                    "email_password": "",
                    "server_url": ""
                },
                "known_faces": [],
                "logs": []
            }
            cached_db_data = data
            try:
                with open(DB_PATH, 'w') as f:
                    json.dump(data, f, indent=2)
            except Exception as e:
                print(f"Error writing initial db.json: {e}")
            return data
        
        try:
            with open(DB_PATH, 'r') as f:
                cached_db_data = json.load(f)
            return cached_db_data
        except Exception as e:
            print(f"Error loading db.json: {e}")
            if cached_db_data is not None:
                return cached_db_data
            return {"settings": {}, "known_faces": [], "logs": []}

def save_db(data):
    global cached_db_data
    with db_lock:
        cached_db_data = data
        try:
            with open(DB_PATH, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Error saving db.json: {e}")

def send_sse_event(event_type, data):
    """Notify all connected clients via SSE."""
    global sse_clients
    payload = json.dumps({"type": event_type, **data})
    for client in list(sse_clients):
        try:
            client.put(payload)
        except Exception:
            sse_clients.remove(client)

def log_message(msg_type, recipient, content, status):
    """Add a notification dispatch record to db.json."""
    try:
        db_data = load_db()
        if "messages" not in db_data:
            db_data["messages"] = []
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        db_data["messages"].append({
            "timestamp": timestamp,
            "type": msg_type,
            "recipient": recipient,
            "content": content,
            "status": status
        })
        save_db(db_data)
    except Exception as e:
        print(f"Error in log_message: {e}")

def send_email_alert(image_path, timestamp):
    """Sends email alert asynchronously with the intruder snapshot."""
    try:
        db_data = load_db()
        settings = db_data.get("settings", {})
        
        sender = settings.get("email_sender")
        password = settings.get("email_password")
        receiver = settings.get("email_receiver")
        smtp_server = settings.get("email_smtp_server")
        smtp_port = settings.get("email_smtp_port")

        msg_body = f"🚨 Smart Home Intruder Detection Alert: Intruder detected at {timestamp}! Status: NOT ALLOWED. Please check your home security camera dashboard immediately."

        if not settings.get("email_notifications"):
            return

        if not sender or not password or not receiver:
            log_message("EMAIL", receiver or "user@domain.com", msg_body, "Simulated")
            print("SMTP Email Configuration missing fields. Logged as Simulated.")
            return

        filename = os.path.basename(image_path)
        server_url = get_server_url()

        msg = MIMEMultipart()
        msg['Subject'] = f"🚨 SECURITY ALERT: Intruder Detected at {timestamp}"
        msg['From'] = sender
        msg['To'] = receiver

        # Body with Status, Access, and Delay
        body = f"""
        <h3>Smart Home Intruder Detection HUD Alert</h3>
        <p>An unrecognized face was detected by your Smart Home Security Camera.</p>
        <p><strong>Real-Time System Info:</strong></p>
        <ul>
            <li><strong>Status:</strong> <span style="color: red; font-weight: bold;">INTRUDER DETECTED</span></li>
            <li><strong>Access:</strong> <span style="color: red; font-weight: bold;">DENIED</span></li>
            <li><strong>Delay Cooldown:</strong> 15s</li>
        </ul>
        <p><strong>Time:</strong> {timestamp}</p>
        <p>See attached snapshot for identification (the image has been annotated with the security HUD and bounding box).</p>
        <br>
        <div style="margin: 24px 0; padding: 16px; background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px;">
            <p style="margin-top: 0; font-weight: bold;">Remote Action Control:</p>
            <p style="font-size: 0.9em; color: #64748b; margin-bottom: 16px;">You can grant or deny access to this guest from your current remote location:</p>
            <a href="{server_url}/remote_action/allow/{filename}" style="background-color: #10B981; color: white; padding: 12px 24px; text-decoration: none; border-radius: 6px; font-weight: bold; margin-right: 15px; display: inline-block;">🟢 Allow Access & Register</a>
            <a href="{server_url}/remote_action/deny/{filename}" style="background-color: #EF4444; color: white; padding: 12px 24px; text-decoration: none; border-radius: 6px; font-weight: bold; display: inline-block;">🔴 Deny Access</a>
        </div>
        <br>
        <p>This is an automated message sent by Smart Home Intruder Detection Security.</p>
        """
        msg.attach(MIMEText(body, 'html'))

        # Attachment
        with open(image_path, 'rb') as f:
            img_data = f.read()
        
        image = MIMEImage(img_data, name=filename)
        msg.attach(image)

        # Connect and Send
        with smtplib.SMTP(smtp_server, int(smtp_port)) as server:
            server.starttls()
            server.login(sender, password)
            server.send_message(msg)
            
        log_message("EMAIL", receiver, msg_body, "Delivered")
        print(f"Alert email sent successfully to {receiver}")
    except Exception as e:
        log_message("EMAIL", receiver, msg_body, f"Error: {str(e)[:40]}")
        print(f"Failed to send alert email: {e}")

def send_sms_alert(timestamp):
    """Sends SMS alert via Twilio, or simulates it if not configured or twilio package is missing."""
    try:
        db_data = load_db()
        settings = db_data.get("settings", {})
        
        if not settings.get("sms_notifications"):
            return
            
        sid = settings.get("twilio_sid")
        token = settings.get("twilio_auth_token")
        from_num = settings.get("twilio_from")
        to_num = settings.get("twilio_to")
        
        msg_content = f"🚨 Smart Home Intruder Detection Security Alert: Intruder detected at {timestamp}! Status: NOT ALLOWED. Please check your home security camera dashboard immediately."
        
        if not sid or not token or not from_num or not to_num:
            log_message("SMS", to_num or "+91XXXXXXXXXX", msg_content, "Simulated")
            print("Twilio SMS Configuration missing fields. Logged as Simulated.")
            return
            
        from twilio.rest import Client as TwilioClient
        client = TwilioClient(sid, token)
        client.messages.create(
            body=msg_content,
            from_=from_num,
            to=to_num
        )
        log_message("SMS", to_num, msg_content, "Delivered")
        print(f"SMS Alert sent successfully to {to_num}")
    except ImportError:
        log_message("SMS", to_num, msg_content + " (twilio module missing)", "Simulated")
        print("Twilio package not installed. Logged as Simulated.")
    except Exception as e:
        log_message("SMS", to_num, msg_content, f"Error: {str(e)[:40]}")
        print(f"Failed to send Twilio SMS: {e}")

def trigger_intruder_alert(frame, timestamp):
    """Save snapshot, update database, and notify via SSE, Email, and SMS."""
    global last_alert_time
    try:
        now = time.time()
        
        # Cooldown check
        if now - last_alert_time < ALERT_COOLDOWN:
            return
        
        last_alert_time = now
        
        # Format file path
        filename = f"intruder_{timestamp.replace(':', '-').replace(' ', '_')}.jpg"
        filepath = os.path.join(INTRUDERS_DIR, filename)
        
        # Save frame (annotated frame)
        cv2.imwrite(filepath, frame)
        
        # Update DB
        db_data = load_db()
        settings = db_data.get("settings", {})
        
        email_active = settings.get("email_notifications", False)
        sms_active = settings.get("sms_notifications", False)
        
        action = "Logged"
        if email_active and sms_active:
            action = "Logged, Email & SMS Dispatched"
        elif email_active:
            action = "Logged & Email Dispatched"
        elif sms_active:
            action = "Logged & SMS Dispatched"

        # Save log
        log_entry = {
            "timestamp": timestamp,
            "is_intruder": True,
            "name": "Unknown",
            "confidence": 100,
            "image": filename,
            "action": action
        }
        if "logs" not in db_data:
            db_data["logs"] = []
        db_data["logs"].append(log_entry)
        save_db(db_data)
        
        # Play warning alarm sound on the server side (Windows host)
        threading.Thread(target=play_warning_beep, daemon=True).start()
        
        # Dispatch Email/SMS in separate threads
        if email_active:
            threading.Thread(target=send_email_alert, args=(filepath, timestamp), daemon=True).start()
        else:
            log_message("EMAIL", "None", f"Intruder detected at {timestamp}. Email alerts disabled.", "Simulated")

        if sms_active:
            threading.Thread(target=send_sms_alert, args=(timestamp,), daemon=True).start()
        else:
            log_message("SMS", "None", f"Intruder detected at {timestamp}. SMS alerts disabled.", "Simulated")
        
        # Send SSE push notification
        send_sse_event("intruder_alert", {
            "time": timestamp,
            "image": filename
        })
    except Exception as e:
        print(f"Error in trigger_intruder_alert: {e}")

def trigger_known_face_log(name, confidence, filename, timestamp):
    """Logs the presence of a known family member in db.json."""
    try:
        db_data = load_db()
        
        # To prevent logs from flooding, log the same person max once every 2 minutes
        recent_logs = [l for l in db_data.get("logs", []) if l.get("name") == name]
        if recent_logs:
            # Check time of the last log
            last_log_time_str = recent_logs[-1].get("timestamp")
            if last_log_time_str:
                try:
                    last_log_dt = datetime.strptime(last_log_time_str, "%Y-%m-%d %H:%M:%S")
                    diff = (datetime.now() - last_log_dt).total_seconds()
                    if diff < 120:  # 2 minutes cooldown
                        return
                except ValueError:
                    pass

        log_entry = {
            "timestamp": timestamp,
            "is_intruder": False,
            "name": name,
            "confidence": confidence,
            "image": filename,
            "action": "Authorized Access"
        }
        
        if "logs" not in db_data:
            db_data["logs"] = []
        db_data["logs"].append(log_entry)
        save_db(db_data)
        send_sse_event("intruder_alert", {
            "status": "AUTHORIZED ACCESS",
            "access": f"Granted ({name})",
            "time": timestamp,
        })

        # Log details of the detected authorized face in the message center
        msg_content = f"🔓 Smart Home Intruder Detection Info: Registered user '{name}' was recognized at the front door (Confidence: {confidence}%)."
        
        settings = db_data.get("settings", {})
        sms_active = settings.get("sms_notifications", False)
        log_message("SMS" if sms_active else "EMAIL", "In-App Console", msg_content, "Simulated")
    except Exception as e:
        print(f"Error in trigger_known_face_log: {e}")

# Camera Capture Thread
def camera_stream_loop():
    global camera, latest_frame

# Try opening camera 0
    camera = cv2.VideoCapture(0)
    
    # Simulated Camera states (fallbacks)
    use_mock_stream = False
    if not camera.isOpened():
        print("Physical camera not found. Launching Simulated/Mock Camera Feed.")
        use_mock_stream = True
        
    # Variables for mock simulation
    mock_x, mock_y = 100, 100
    mock_dx, mock_dy = 6, 4
    mock_face_type = 0 # 0 = Empty, 1 = Known Person, 2 = Intruder
    state_timer = time.time()
    
    while True:
        
        timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        db_data = load_db()
        settings = db_data.get("settings", {})
        detection_enabled = settings.get("intruder_detection_enabled", True)
        threshold = settings.get("recognition_threshold", 40)

        
        if not use_mock_stream:
            # Physical camera stream
            success, frame = camera.read()
            if not success:
                print("Failed to grab physical camera frame. Falling back to simulated stream.")
                use_mock_stream = True
                continue
        else:
            # Simulated stream: Draw a moving face on a dark stylish background
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            # Create a subtle radial background gradient
            for r in range(480):
                color_val = int(12 + (r/480)*15)
                frame[r, :] = (color_val + 8, color_val, color_val + 18)
            
            # Grid overlay
            for x in range(0, 640, 80):
                cv2.line(frame, (x, 0), (x, 480), (30, 25, 45), 1)
            for y in range(0, 480, 60):
                cv2.line(frame, (0, y), (640, y), (30, 25, 45), 1)
                
            # Camera details HUD
            cv2.putText(frame, "INTRUDER DETECTION SECURITY - SIMULATED FEED", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (139, 92, 246), 1, cv2.LINE_AA)
            cv2.putText(frame, timestamp_str, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
            
            # Cycle through simulation states:
            # every 10 seconds: empty room -> known face -> intruder face
            now = time.time()
            if now - state_timer > 10:
                mock_face_type = (mock_face_type + 1) % 3
                state_timer = now
            
            mock_delay = get_current_delay()
            
            if mock_face_type == 0:
                # Room empty state
                mock_status = "SECURE"
                mock_access = "Idle"
            else:
                # Face simulation
                mock_x += mock_dx
                mock_y += mock_dy
                
                # Boundary collisions
                if mock_x < 80 or mock_x > 560:
                    mock_dx = -mock_dx
                if mock_y < 80 or mock_y > 400:
                    mock_dy = -mock_dy
                
                # Draw simulated face features
                cv2.circle(frame, (mock_x, mock_y), 50, (200, 200, 200), -1) # Head
                cv2.circle(frame, (mock_x - 15, mock_y - 12), 6, (40, 40, 40), -1) # Left Eye
                cv2.circle(frame, (mock_x + 15, mock_y - 12), 6, (40, 40, 40), -1) # Right Eye
                cv2.circle(frame, (mock_x, mock_y + 10), 8, (40, 40, 40), 2) # Mouth
                
                if mock_face_type == 1:
                    # Known person simulation
                    known_users = db_data.get("known_faces", [])
                    name = known_users[0] if known_users else "Rajeev Kumar"
                    color = (0, 255, 0)
                    cv2.rectangle(frame, (mock_x - 55, mock_y - 55), (mock_x + 55, mock_y + 55), color, 2)
                    cv2.putText(frame, f"{name} (92%)", (mock_x - 55, mock_y - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    mock_status = "AUTHORIZED ACCESS"
                    mock_access = f"Granted ({name})"
                    
                    # Log presence of known user
                    user_img = f"{name.replace(' ', '_')}.jpg"
                    trigger_known_face_log(name, 92, user_img, timestamp_str)
                else:
                    # Intruder simulation
                    color = (0, 0, 255)
                    cv2.rectangle(frame, (mock_x - 55, mock_y - 55), (mock_x + 55, mock_y + 55), color, 2)
                    cv2.putText(frame, "Intruder (Unknown)", (mock_x - 55, mock_y - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    mock_status = "INTRUDER DETECTED"
                    mock_access = "Denied"
                    draw_hud(frame, mock_status, mock_access, mock_delay)

            
            # Draw HUD on the frame
            if mock_face_type == 0 or mock_face_type == 1:
                draw_hud(frame, mock_status, mock_access, mock_delay)
                        
        # Apply face recognition engine on physical camera frame
        if not use_mock_stream:
            try:
                annotated_frame, detections = face_engine.detect_and_recognize(frame, threshold)
                
                # Determine Status, Access, Delay
                status = "SECURE"
                access = "Idle"
                delay = get_current_delay()
                
                # Classify the frame status: Prioritize Authorized Detections
                has_intruder = False
                has_authorized = False
                authorized_name = ""
                authorized_confidence = 0
                
                for det in detections:
                    if det["is_intruder"]:
                        has_intruder = True
                    else:
                        has_authorized = True
                        if det["confidence"] > authorized_confidence:
                            authorized_confidence = det["confidence"]
                            authorized_name = det["name"]
                
                if has_authorized:
                    status = "AUTHORIZED ACCESS"
                    access = f"Granted ({authorized_name})"
                    
                    filename = f"{authorized_name.replace(' ', '_')}.jpg"
                    files = os.listdir(KNOWN_FACES_DIR)
                    matching = [f for f in files if f.startswith(authorized_name.replace(' ', '_') + "__") or f.startswith(authorized_name.replace(' ', '_') + ".")]
                    filename = matching[0] if matching else "default.jpg"
                    
                    trigger_known_face_log(authorized_name, authorized_confidence, filename, timestamp_str)
                elif has_intruder:
                    status = "INTRUDER DETECTED"
                    access = "Denied"
                    if detection_enabled:
                        draw_hud(annotated_frame, status, access, delay)
                        trigger_intruder_alert(annotated_frame, timestamp_str)
                else:
                    status = "SECURE"
                    access = "Idle"
                
                # Draw HUD on the frame
                draw_hud(annotated_frame, status, access, delay)
                frame = annotated_frame
            except Exception as e:
                print(f"Error processing frame: {e}")
        
        # Save frame to global latest
        with lock:
            latest_frame = frame.copy()
            
        time.sleep(0.04) # cap around 25 FPS

def generate_video_stream():
    """Generates the MJPEG stream from latest_frame."""
    global latest_frame
    while True:
        with lock:
            if latest_frame is None:
                # Render loading frame
                loading_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(loading_frame, "CONNECTING TO SURVEILLANCE FEED...", (120, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (139, 92, 246), 2)
                _, buffer = cv2.imencode('.jpg', loading_frame)
            else:
                _, buffer = cv2.imencode('.jpg', latest_frame)
                
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.04)

# Web Endpoints
@app.route('/')
def index():
    return redirect(url_for('dashboard'))

@app.route('/dashboard')
def dashboard():
    db_data = load_db()
    logs = db_data.get("logs", [])
    settings = db_data.get("settings", {})
    
    # Sync registered users directly from KNOWN_FACES_DIR folder
    valid_ext = ('.jpg', '.jpeg', '.png')
    image_files = [f for f in os.listdir(KNOWN_FACES_DIR) if f.lower().endswith(valid_ext)] if os.path.exists(KNOWN_FACES_DIR) else []
    unique_users = set()
    for f in image_files:
        base = os.path.splitext(f)[0]
        uname = base.split('__')[0].replace('_', ' ') if '__' in base else base.split('_')[0].replace('-', ' ')
        unique_users.add(uname)
        
    # Ensure face_engine is trained if files exist
    if unique_users and not face_engine.is_trained:
        face_engine.train_engine()
        
    registered_count = len(unique_users)
    intruder_count = sum(1 for log in logs if log.get("is_intruder"))
    recent_intruders = [log for log in logs if log.get("is_intruder")][-5:]
    recent_intruders.reverse() # Show newest first

    return render_template('dashboard.html',
                           active_page='dashboard',
                           registered_count=registered_count,
                           intruder_count=intruder_count,
                           email_notifications=settings.get("email_notifications", False),
                           recent_intruders=recent_intruders)

@app.route('/video_feed')
def video_feed():
    return Response(generate_video_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/process_frame', methods=['POST'])
def process_frame():
    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({"error": "No image data"}), 400
        
    try:
        # Decode base64 image
        image_data = re.sub('^data:image/.+;base64,', '', data['image'])
        img_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({"error": "Decode failed"}), 400
            
        timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        db_data = load_db()
        settings = db_data.get("settings", {})
        detection_enabled = settings.get("intruder_detection_enabled", True)
        threshold = settings.get("recognition_threshold", 40)

        # Ensure face_engine stays synced with KNOWN_FACES_DIR across workers
        valid_ext = ('.jpg', '.jpeg', '.png')
        has_saved_faces = (
            os.path.exists(KNOWN_FACES_DIR)
            and any(f.lower().endswith(valid_ext) for f in os.listdir(KNOWN_FACES_DIR))
        )
        if not face_engine.is_trained and has_saved_faces:
            face_engine.train_engine()
        
        # Process frame
        annotated_frame, detections = face_engine.detect_and_recognize(frame, threshold)
        
        # Determine Status, Access, Delay: Prioritize Authorized detections
        has_intruder = False
        has_authorized = False
        authorized_name = ""
        authorized_confidence = 0
        
        for det in detections:
            if det["is_intruder"]:
                has_intruder = True
            else:
                has_authorized = True
                if det["confidence"] > authorized_confidence:
                    authorized_confidence = det["confidence"]
                    authorized_name = det["name"]
                    
        delay = get_current_delay()

        if has_intruder:
            status = "INTRUDER DETECTED"
            access = f"Denied (Intruder with {authorized_name})" if has_authorized else "Denied"
            if detection_enabled:
                draw_hud(annotated_frame, status, access, delay)
                trigger_intruder_alert(annotated_frame, timestamp_str)
        elif has_authorized:
            status = "AUTHORIZED ACCESS"
            access = f"Granted ({authorized_name})"
            
            filename = f"{authorized_name.replace(' ', '_')}.jpg"
            files = os.listdir(KNOWN_FACES_DIR)
            matching = [f for f in files if f.startswith(authorized_name.replace(' ', '_') + "__") or f.startswith(authorized_name.replace(' ', '_') + ".")]
            filename = matching[0] if matching else "default.jpg"
            
            trigger_known_face_log(authorized_name, authorized_confidence, filename, timestamp_str)
        else:
            status = "SECURE"
            access = "Idle"


        # Draw HUD on frame
        draw_hud(annotated_frame, status, access, delay)
        
        # Encode annotated frame back to base64
        _, buffer = cv2.imencode('.jpg', annotated_frame)
        encoded_img = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            "image": f"data:image/jpeg;base64,{encoded_img}",
            "status": status,
            "access": access,
            "delay": delay
        })
    except Exception as e:
        print(f"Error processing client frame: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/database')
def database():
    db_data = load_db()
    
    # Scan known faces directory and group by user name to support multiple samples
    user_images = {}
    files = os.listdir(KNOWN_FACES_DIR)
    for f in files:
        if f.lower().endswith(('.jpg', '.jpeg', '.png')):
            base_name = os.path.splitext(f)[0]
            if "__" in base_name:
                name = base_name.split('__')[0].replace('_', ' ')
            else:
                name = base_name.split('_')[0].replace('-', ' ')
                
            if name not in user_images:
                user_images[name] = []
            user_images[name].append(f)
            
    known_faces = []
    for name, img_list in user_images.items():
        img_list.sort()
        known_faces.append({
            "name": name,
            "image": img_list[0],  # Main avatar
            "count": len(img_list),
            "all_images": img_list
        })

    return render_template('database.html',
                           active_page='database',
                           known_faces=known_faces)

@app.route('/register_user', methods=['POST'])
def register_user():
    username = request.form.get('username').strip()
    input_mode = request.form.get('input_mode')
    
    if not username:
        flash("Username is required.", "danger")
        return redirect(url_for('database'))
        
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Store multiple photos using double underscore separator
    filename = f"{username.replace(' ', '_')}__{timestamp}.jpg"
    filepath = os.path.join(KNOWN_FACES_DIR, filename)
    
    try:
        if input_mode == 'upload':
            file = request.files.get('userimage')
            if not file or file.filename == '':
                flash("No image file uploaded.", "danger")
                return redirect(url_for('database'))
            file.save(filepath)
        elif input_mode == 'capture':
            base64_data = request.form.get('captured_image_data')
            if not base64_data:
                flash("Failed to capture snapshot from webcam.", "danger")
                return redirect(url_for('database'))
            
            # Decode base64 image data
            image_data = re.sub('^data:image/.+;base64,', '', base64_data)
            img_bytes = base64.b64decode(image_data)
            
            with open(filepath, 'wb') as f:
                f.write(img_bytes)
        
        # Retrain the face engine with the new image
        retrained = face_engine.train_engine()
        if retrained:
            flash(f"Successfully registered and trained sample for {username}!", "success")
        else:
            flash(f"Registered {username}, but face recognition engine could not find a clear face to train on. Try another photo.", "warning")
            
    except Exception as e:
        flash(f"Error registering user: {str(e)}", "danger")
        
    return redirect(url_for('database'))

@app.route('/delete_user/<username>', methods=['POST'])
def delete_user(username):
    try:
        files = os.listdir(KNOWN_FACES_DIR)
        deleted_count = 0
        for f in files:
            base_name = os.path.splitext(f)[0]
            if "__" in base_name:
                name = base_name.split('__')[0].replace('_', ' ')
            else:
                name = base_name.split('_')[0].replace('-', ' ')
                
            if name.lower() == username.lower():
                os.remove(os.path.join(KNOWN_FACES_DIR, f))
                deleted_count += 1
                
        # Retrain face recognition
        face_engine.train_engine()
        
        # Sync with database known faces names
        db_data = load_db()
        db_data["known_faces"] = [n for n in db_data.get("known_faces", []) if n.lower() != username.lower()]
        save_db(db_data)
        
        flash(f"User '{username}' and all {deleted_count} sample images deleted successfully.", "success")
    except Exception as e:
        flash(f"Error deleting user: {str(e)}", "danger")
        
    return redirect(url_for('database'))

@app.route('/logs')
def logs():
    db_data = load_db()
    logs_list = db_data.get("logs", [])
    return render_template('logs.html', active_page='logs', logs=logs_list)

@app.route('/clear_logs', methods=['POST'])
def clear_logs():
    db_data = load_db()
    db_data["logs"] = []
    save_db(db_data)
    
    # Delete all photos in the intruders folder
    try:
        for f in os.listdir(INTRUDERS_DIR):
            file_path = os.path.join(INTRUDERS_DIR, f)
            if os.path.isfile(file_path):
                os.remove(file_path)
        flash("Activity history and snapshots cleared.", "success")
    except Exception as e:
        flash(f"Error clearing logs: {str(e)}", "danger")
        
    return redirect(url_for('logs'))

@app.route('/settings')
def settings():
    db_data = load_db()
    return render_template('settings.html', active_page='settings', settings=db_data.get("settings", {}))

@app.route('/save_settings', methods=['POST'])
def save_settings():
    db_data = load_db()
    settings = db_data.get("settings", {})
    
    settings["intruder_detection_enabled"] = 'intruder_detection_enabled' in request.form
    settings["recognition_threshold"] = int(request.form.get('recognition_threshold', 40))
    settings["email_notifications"] = 'email_notifications' in request.form
    settings["email_smtp_server"] = request.form.get('email_smtp_server', '').strip()
    settings["email_smtp_port"] = int(request.form.get('email_smtp_port', 587))
    settings["email_sender"] = request.form.get('email_sender', '').strip()
    settings["email_receiver"] = request.form.get('email_receiver', '').strip()
    settings["server_url"] = request.form.get('server_url', '').strip()
    
    # If a new password is submitted, update it; otherwise keep the old one
    new_password = request.form.get('email_password', '').strip()
    if new_password:
        settings["email_password"] = new_password

    # SMS settings
    settings["sms_notifications"] = 'sms_notifications' in request.form
    settings["twilio_sid"] = request.form.get('twilio_sid', '').strip()
    settings["twilio_auth_token"] = request.form.get('twilio_auth_token', '').strip()
    settings["twilio_from"] = request.form.get('twilio_from', '').strip()
    settings["twilio_to"] = request.form.get('twilio_to', '').strip()
        
    db_data["settings"] = settings
    save_db(db_data)
    
    flash("Settings updated successfully.", "success")
    # Force reload database cache to apply new settings immediately
    load_db(force_reload=True)
    return redirect(url_for('settings'))

@app.route('/messages')
def messages_page():
    db_data = load_db()
    messages_list = db_data.get("messages", [])
    return render_template('messages.html', active_page='messages', messages=messages_list)

@app.route('/capture_current_frame', methods=['GET'])
def capture_current_frame():
    """Returns the current raw video frame as a base64 encoded string to bypass browser canvas capture limits."""
    global latest_frame
    with lock:
        if latest_frame is None:
            return jsonify({"error": "Camera feed is not ready yet."}), 503
        _, buffer = cv2.imencode('.jpg', latest_frame)
        encoded_img = base64.b64encode(buffer).decode('utf-8')
        return jsonify({"image": f"data:image/jpeg;base64,{encoded_img}"})

@app.route('/clear_messages', methods=['POST'])
def clear_messages():
    db_data = load_db()
    db_data["messages"] = []
    save_db(db_data)
    flash("Message dispatch archives cleared.", "success")
    return redirect(url_for('messages_page'))

# Serve images from data folder securely
@app.route('/data/known_faces/<filename>')
def get_known_face_image(filename):
    from flask import send_from_directory
    return send_from_directory(KNOWN_FACES_DIR, filename)

@app.route('/data/intruders/<filename>')
def get_intruder_image(filename):
    from flask import send_from_directory
    return send_from_directory(INTRUDERS_DIR, filename)

# Remote Access Actions endpoints
@app.route('/remote_action/allow/<filename>', methods=['GET'])
def remote_allow(filename):
    try:
        intruder_path = os.path.join(INTRUDERS_DIR, filename)
        if not os.path.exists(intruder_path):
            return f"<h3>Error: Image file {filename} not found or has been cleared.</h3>", 404
            
        # Generate a unique guest name based on timestamp
        timestamp_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
        guest_name = f"Allowed Guest {timestamp_suffix}"
        new_filename = f"Allowed_Guest__{timestamp_suffix}.jpg"
        known_path = os.path.join(KNOWN_FACES_DIR, new_filename)
        
        # Copy the intruder image to known faces directory
        shutil.copy(intruder_path, known_path)
        
        # Retrain face recognition engine to recognize them next time!
        face_engine.train_engine()
        
        # Log the action
        timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        db_data = load_db()
        
        # Update latest log entry for this intruder to mark it as authorized
        if "logs" not in db_data:
            db_data["logs"] = []
            
        for log in reversed(db_data.get("logs", [])):
            if log.get("image") == filename:
                log["is_intruder"] = False
                log["name"] = guest_name
                log["action"] = "Access Granted Remotely via Email"
                break
                
        # Add a new log entry for the action
        log_entry = {
            "timestamp": timestamp_str,
            "is_intruder": False,
            "name": guest_name,
            "confidence": 100,
            "image": new_filename,
            "action": "Access Allowed Remotely via Email"
        }
        db_data["logs"].append(log_entry)
        
        # Also log message center event
        msg_content = f"🔓 Smart Home Intruder Detection Remote: Owner allowed access to unrecognized guest via Email. Registered as '{guest_name}'."
        if "messages" not in db_data:
            db_data["messages"] = []
        db_data["messages"].append({
            "timestamp": timestamp_str,
            "type": "EMAIL",
            "recipient": "In-App Console",
            "content": msg_content,
            "status": "Success"
        })
        
        save_db(db_data)
        
        # Render confirmation page with a nice modern UI
        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Access Allowed - Smart Home Intruder Detection Remote</title>
            <style>
                :root {{
                    --primary: #10b981;
                    --primary-dark: #059669;
                    --bg: #0f172a;
                    --card-bg: #1e293b;
                    --text: #f8fafc;
                    --text-muted: #94a3b8;
                }}
                body {{
                    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                    background-color: var(--bg);
                    color: var(--text);
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    min-height: 100vh;
                    margin: 0;
                    padding: 20px;
                }}
                .card {{
                    background-color: var(--card-bg);
                    border-radius: 16px;
                    padding: 32px;
                    max-width: 450px;
                    width: 100%;
                    text-align: center;
                    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3), 0 8px 10px -6px rgba(0, 0, 0, 0.3);
                }}
                .badge {{
                    display: inline-block;
                    background-color: rgba(16, 185, 129, 0.1);
                    color: var(--primary);
                    padding: 6px 12px;
                    border-radius: 9999px;
                    font-size: 0.85rem;
                    font-weight: 600;
                    margin-bottom: 16px;
                }}
                h1 {{
                    font-size: 1.8rem;
                    margin-top: 0;
                    margin-bottom: 8px;
                }}
                p {{
                    color: var(--text-muted);
                    font-size: 0.95rem;
                    line-height: 1.5;
                    margin-bottom: 24px;
                }}
                .visitor-img {{
                    width: 200px;
                    height: 200px;
                    object-fit: cover;
                    border-radius: 12px;
                    border: 4px solid var(--primary);
                    margin: 0 auto 24px auto;
                    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
                }}
                .form-group {{
                    text-align: left;
                    margin-bottom: 20px;
                }}
                label {{
                    display: block;
                    font-size: 0.85rem;
                    font-weight: 600;
                    margin-bottom: 8px;
                    color: var(--text-muted);
                }}
                .form-control {{
                    width: 100%;
                    box-sizing: border-box;
                    padding: 12px;
                    background-color: rgba(15, 23, 42, 0.6);
                    border: 1px solid rgba(148, 163, 184, 0.2);
                    border-radius: 8px;
                    color: var(--text);
                    font-size: 1rem;
                    transition: border-color 0.2s;
                }}
                .form-control:focus {{
                    outline: none;
                    border-color: var(--primary);
                }}
                .btn {{
                    background-color: var(--primary);
                    color: white;
                    border: none;
                    padding: 12px 24px;
                    font-size: 1rem;
                    font-weight: 600;
                    border-radius: 8px;
                    cursor: pointer;
                    width: 100%;
                    transition: background-color 0.2s;
                }}
                .btn:hover {{
                    background-color: var(--primary-dark);
                }}
            </style>
        </head>
        <body>
            <div class="card">
                <span class="badge">🟢 ACCESS GRANTED</span>
                <h1>Access Allowed</h1>
                <p>You have approved access for this visitor. Their face has been saved and registered as allowed.</p>
                
                <img class="visitor-img" src="/data/known_faces/{new_filename}" alt="Visitor Photo">
                
                <form action="/remote_action/rename/{new_filename}" method="POST">
                    <div class="form-group">
                        <label for="new_name">Label/Name for this person</label>
                        <input type="text" id="new_name" name="new_name" class="form-control" placeholder="e.g. Uncle John, Delivery Person" required>
                    </div>
                    <button type="submit" class="btn">Save & Update Name</button>
                </form>
            </div>
        </body>
        </html>
        """
        return html_content
    except Exception as e:
        print(f"Error in remote_allow: {e}")
        return f"""
        <div style="font-family: sans-serif; text-align: center; padding: 40px; color: #ef4444;">
            <h2>❌ Server Side Error</h2>
            <p>{str(e)}</p>
            <p>Please check the server logs for more details.</p>
        </div>
        """, 500

@app.route('/remote_action/rename/<filename>', methods=['POST'])
def remote_rename(filename):
    try:
        new_name = request.form.get('new_name', '').strip()
        if not new_name:
            return "<h3>Error: Name cannot be empty.</h3>", 400
            
        old_filepath = os.path.join(KNOWN_FACES_DIR, filename)
        if not os.path.exists(old_filepath):
            return f"<h3>Error: Registered file {filename} not found.</h3>", 404
            
        # Standardize the file name using double underscores to preserve space formatting
        timestamp_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
        clean_name = new_name.replace(' ', '_')
        new_filename = f"{clean_name}__{timestamp_suffix}.jpg"
        new_filepath = os.path.join(KNOWN_FACES_DIR, new_filename)
        
        # Rename file
        os.rename(old_filepath, new_filepath)
        
        # Retrain recognition engine
        face_engine.train_engine()
        
        # Update logs with the new name
        db_data = load_db()
        
        base_old_name = os.path.splitext(filename)[0].split('__')[0].replace('_', ' ')
        
        for log in db_data.get("logs", []):
            if log.get("name") == base_old_name or log.get("image") == filename:
                log["name"] = new_name
                log["image"] = new_filename
                
        save_db(db_data)
        
        # Render success page
        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Name Updated - Smart Home Intruder Detection Remote</title>
            <style>
                :root {{
                    --primary: #10b981;
                    --bg: #0f172a;
                    --card-bg: #1e293b;
                    --text: #f8fafc;
                    --text-muted: #94a3b8;
                }}
                body {{
                    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                    background-color: var(--bg);
                    color: var(--text);
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    min-height: 100vh;
                    margin: 0;
                }}
                .card {{
                    background-color: var(--card-bg);
                    border-radius: 16px;
                    padding: 40px;
                    max-width: 400px;
                    width: 100%;
                    text-align: center;
                    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
                }}
                h1 {{
                    font-size: 1.8rem;
                    margin-top: 0;
                    margin-bottom: 8px;
                }}
                p {{
                    color: var(--text-muted);
                    font-size: 0.95rem;
                    line-height: 1.5;
                    margin-bottom: 30px;
                }}
                .success-icon {{
                    font-size: 4rem;
                    margin-bottom: 20px;
                }}
                .btn {{
                    background-color: var(--primary);
                    color: white;
                    border: none;
                    padding: 12px 24px;
                    font-size: 1rem;
                    font-weight: 600;
                    border-radius: 8px;
                    text-decoration: none;
                    display: inline-block;
                    transition: opacity 0.2s;
                }}
                .btn:hover {{
                    opacity: 0.9;
                }}
            </style>
        </head>
        <body>
            <div class="card">
                <div class="success-icon">✅</div>
                <h1>Name Registered!</h1>
                <p>The visitor has been successfully registered under the name <strong>"{new_name}"</strong>. Next time they are seen at the camera, they will be recognized automatically.</p>
                <a href="/" class="btn">Go to Dashboard</a>
            </div>
        </body>
        </html>
        """
        return html_content
    except Exception as e:
        print(f"Error in remote_rename: {e}")
        return f"""
        <div style="font-family: sans-serif; text-align: center; padding: 40px; color: #ef4444;">
            <h2>❌ Server Side Error</h2>
            <p>{str(e)}</p>
            <p>Please check the server logs for more details.</p>
        </div>
        """, 500

@app.route('/remote_action/deny/<filename>', methods=['GET'])
def remote_deny(filename):
    try:
        intruder_path = os.path.join(INTRUDERS_DIR, filename)
        if not os.path.exists(intruder_path):
            return f"<h3>Error: Image file {filename} not found or has been cleared.</h3>", 404
            
        # Log the action
        timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        db_data = load_db()
        
        # Update log entry for this intruder to mark it as explicitly denied
        for log in reversed(db_data.get("logs", [])):
            if log.get("image") == filename:
                log["action"] = "Access Denied Remotely via Email"
                break
                
        # Add message log
        msg_content = f"🚨 Smart Home Intruder Detection Remote: Owner explicitly DENIED access to guest."
        if "messages" not in db_data:
            db_data["messages"] = []
        db_data["messages"].append({
            "timestamp": timestamp_str,
            "type": "EMAIL",
            "recipient": "In-App Console",
            "content": msg_content,
            "status": "Warning"
        })
        save_db(db_data)
        
        # Render confirmation page with a nice modern UI
        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Access Denied - Smart Home Intruder Detection Remote</title>
            <style>
                :root {{
                    --danger: #ef4444;
                    --bg: #0f172a;
                    --card-bg: #1e293b;
                    --text: #f8fafc;
                    --text-muted: #94a3b8;
                }}
                body {{
                    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                    background-color: var(--bg);
                    color: var(--text);
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    min-height: 100vh;
                    margin: 0;
                }}
                .card {{
                    background-color: var(--card-bg);
                    border-radius: 16px;
                    padding: 40px;
                    max-width: 400px;
                    width: 100%;
                    text-align: center;
                    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
                }}
                .badge {{
                    display: inline-block;
                    background-color: rgba(239, 68, 68, 0.1);
                    color: var(--danger);
                    padding: 6px 12px;
                    border-radius: 9999px;
                    font-size: 0.85rem;
                    font-weight: 600;
                    margin-bottom: 16px;
                }}
                h1 {{
                    font-size: 1.8rem;
                    margin-top: 0;
                    margin-bottom: 8px;
                }}
                p {{
                    color: var(--text-muted);
                    font-size: 0.95rem;
                    line-height: 1.5;
                    margin-bottom: 30px;
                }}
                .visitor-img {{
                    width: 180px;
                    height: 180px;
                    object-fit: cover;
                    border-radius: 12px;
                    border: 4px solid var(--danger);
                    margin: 0 auto 24px auto;
                }}
                .btn {{
                    background-color: var(--danger);
                    color: white;
                    border: none;
                    padding: 12px 24px;
                    font-size: 1rem;
                    font-weight: 600;
                    border-radius: 8px;
                    text-decoration: none;
                    display: inline-block;
                    transition: opacity 0.2s;
                    width: 80%;
                }}
                .btn:hover {{
                    opacity: 0.9;
                }}
            </style>
        </head>
        <body>
            <div class="card">
                <span class="badge">🔴 ACCESS DENIED</span>
                <h1>Access Denied</h1>
                <p>You have explicitly denied access for this visitor. The alert logs have been updated.</p>
                <img class="visitor-img" src="/data/intruders/{filename}" alt="Visitor Photo">
                <div>
                    <a href="/" class="btn">Go to Dashboard</a>
                </div>
            </div>
        </body>
        </html>
        """
        return html_content
    except Exception as e:
        print(f"Error in remote_deny: {e}")
        return f"""
        <div style="font-family: sans-serif; text-align: center; padding: 40px; color: #ef4444;">
            <h2>❌ Server Side Error</h2>
            <p>{str(e)}</p>
            <p>Please check the server logs for more details.</p>
        </div>
        """, 500

# Server-Sent Events endpoint for real-time notifications
@app.route('/event_stream')
def event_stream():
    def event_generator():
        from queue import Queue
        q = Queue()
        sse_clients.append(q)
        try:
            while True:
                # blocks until queue receives message from triggers
                message = q.get()
                yield f"data: {message}\n\n"
        except GeneratorExit:
            sse_clients.remove(q)

    return Response(event_generator(), mimetype="text/event-stream")

# Start the background thread for capturing video frames (outside __main__ to support Gunicorn/Render imports)
capture_thread = threading.Thread(target=camera_stream_loop, daemon=True)
capture_thread.start()

if __name__ == '__main__':
    # Run the web server locally
    app.run(host='0.0.0.0', port=5000, debug=False)
