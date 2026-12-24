import cv2
import os
import numpy as np
import json
import threading
import sys

# Force stdout/stderr to UTF-8 to prevent cp1252 encoding crashes on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# Suppress TensorFlow logging output clutter
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

try:
    print("Initializing DeepFace Recognition Engine...")
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    print("DeepFace not installed. Using lightweight OpenCV fallback recognition.")
    DeepFace = None
    DEEPFACE_AVAILABLE = False

class FaceEngine:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.known_faces_dir = os.path.join(data_dir, "known_faces")
        self.db_path = os.path.join(data_dir, "db.json")
        self.lock = threading.Lock() # Thread lock to prevent concurrent prediction and training
        
        # Ensure directories exist
        os.makedirs(self.known_faces_dir, exist_ok=True)
        
        # Load Haar Cascade
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            print("Error: Could not load Haar cascade classifier.")
            
        self.registered_embeddings = {}
        self.is_trained = False
        self.recognizer = "DeepFace" if DEEPFACE_AVAILABLE else "OpenCV-Lightweight"
        self.train_engine()

    def cosine_distance(self, v1, v2):
        """Computes the cosine distance between two embedding vectors."""
        v1 = np.array(v1, dtype=np.float32)
        v2 = np.array(v2, dtype=np.float32)
        dot_product = np.dot(v1, v2)
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        if norm_v1 == 0 or norm_v2 == 0:
            return 1.0
        return 1.0 - (dot_product / (norm_v1 * norm_v2))

    def _extract_lightweight_embedding(self, bgr_img):
        """
        Lightweight OpenCV fallback feature extractor (runs under 512MB RAM).
        Detects face, crops, equalizes lighting, and creates a normalized 1D feature vector.
        """
        if bgr_img is None or bgr_img.size == 0:
            return None

        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))

        if len(faces) > 0:
            # Pick the largest detected face
            x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
            face_crop = gray[y:y+h, x:x+w]
        else:
            # If already tightly cropped ROI, use the image directly
            face_crop = gray

        resized = cv2.resize(face_crop, (64, 64))
        equalized = cv2.equalizeHist(resized)
        vec = equalized.flatten().astype(np.float32)
        # Zero-mean normalization so brightness shifts don't break cosine similarity
        vec = vec - np.mean(vec)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def train_engine(self):
        """Load images from known_faces directory and extract embeddings (DeepFace or OpenCV fallback)."""
        with self.lock:
            valid_extensions = ('.jpg', '.jpeg', '.png')
            image_files = [f for f in os.listdir(self.known_faces_dir) if f.lower().endswith(valid_extensions)]
            
            if not image_files:
                self.is_trained = False
                self.registered_embeddings = {}
                print("No known faces found. Ready for registering new faces.")
                return False

            self.registered_embeddings = {}
            name_to_label = {}

            print(f"Loading and extracting embeddings for {len(image_files)} image files...")
            for img_file in image_files:
                base_name = os.path.splitext(img_file)[0]
                if "__" in base_name:
                    name = base_name.split('__')[0].replace('_', ' ')
                else:
                    name = base_name.split('_')[0].replace('-', ' ')
                
                name_to_label[name] = True
                img_path = os.path.join(self.known_faces_dir, img_file)
                
                try:
                    embedding = None
                    if DEEPFACE_AVAILABLE:
                        representations = DeepFace.represent(img_path=img_path, model_name="VGG-Face", enforce_detection=False)
                        if representations and len(representations) > 0:
                            embedding = representations[0]["embedding"]
                    else:
                        img_bgr = cv2.imread(img_path)
                        embedding = self._extract_lightweight_embedding(img_bgr)

                    if embedding is not None:
                        if name not in self.registered_embeddings:
                            self.registered_embeddings[name] = []
                        self.registered_embeddings[name].append(embedding)
                except Exception as e:
                    print(f"Error extracting embedding for {img_file}: {e}")

            if self.registered_embeddings:
                self.is_trained = True
                mode_label = "DeepFace" if DEEPFACE_AVAILABLE else "OpenCV-Lightweight"
                print(f"{mode_label} Engine built successfully with {sum(len(v) for v in self.registered_embeddings.values())} embeddings for {len(self.registered_embeddings)} users.")
                self._update_db_known_faces(name_to_label.keys())
                return True
            else:
                self.is_trained = False
                return False

    def _update_db_known_faces(self, names_list):
        """Sync registered face names to the db.json file."""
        if not os.path.exists(self.db_path):
            return
        
        try:
            with open(self.db_path, 'r') as f:
                db_data = json.load(f)
            
            db_data['known_faces'] = list(names_list)
            
            with open(self.db_path, 'w') as f:
                json.dump(db_data, f, indent=2)
        except Exception as e:
            print(f"Error updating db.json: {e}")

    def detect_and_recognize(self, frame, threshold=40):
        """
        Detects faces in frame and recognizes them using DeepFace or OpenCV lightweight fallback.
        """
        with self.lock:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=6, minSize=(45, 45))
            
            detections = []
            annotated_frame = frame.copy()
            
            # Distance threshold calibration for DeepFace vs OpenCV fallback
            if DEEPFACE_AVAILABLE:
                distance_limit = (100 - threshold) * 0.0067
            else:
                distance_limit = (100 - threshold) * 0.0075
            
            for (x, y, w, h) in faces:
                name = "Unknown"
                is_intruder = True
                confidence = 0.0
                color = (0, 0, 255) # Red for Unknown/Intruder
                
                if self.is_trained and self.registered_embeddings:
                    face_roi = frame[y:y+h, x:x+w]
                    if face_roi.size > 0 and face_roi.shape[0] > 0 and face_roi.shape[1] > 0:
                        try:
                            live_emb = None
                            if DEEPFACE_AVAILABLE:
                                representations = DeepFace.represent(img_path=face_roi, model_name="VGG-Face", enforce_detection=False)
                                if representations and len(representations) > 0:
                                    live_emb = representations[0]["embedding"]
                            else:
                                live_emb = self._extract_lightweight_embedding(face_roi)

                            if live_emb is not None:
                                best_match_name = "Unknown"
                                best_match_distance = 2.0
                                
                                for reg_name, embeddings in self.registered_embeddings.items():
                                    for reg_emb in embeddings:
                                        dist = self.cosine_distance(live_emb, reg_emb)
                                        if dist < best_match_distance:
                                            best_match_distance = dist
                                            best_match_name = reg_name
                                            
                                if best_match_distance <= distance_limit:
                                    name = best_match_name
                                    is_intruder = False
                                    confidence = int((1.0 - (best_match_distance / distance_limit)) * 40 + 60)
                                    confidence = max(0, min(100, confidence))
                                    color = (0, 255, 0) # Green for Authorized
                                else:
                                    confidence = int(max(0, min(100, (1.0 - best_match_distance) * 100)))
                        except Exception as e:
                            print(f"Error predicting face: {e}")
                
                cv2.rectangle(annotated_frame, (x, y), (x+w, y+h), color, 2)
                label_text = f"{name} ({int(confidence)}%)" if name != "Unknown" else "Intruder (Unknown)"
                cv2.putText(annotated_frame, label_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                detections.append({
            "name": name,
            "is_intruder": is_intruder,
            "confidence": confidence,
            "box": (x, y, w, h)
        })

            return annotated_frame, detections


