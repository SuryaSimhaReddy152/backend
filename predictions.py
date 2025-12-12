import os
import sys
import numpy as np
import tensorflow as tf
from PIL import Image
import cv2
from flask import Flask, request, jsonify
from io import BytesIO

# ==========================================
# ENVIRONMENT CONFIGURATION
# ==========================================
os.environ["TF_USE_LEGACY_KERAS"] = "1" 
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0" 

app = Flask(__name__)

# --- CONFIGURATION ---
MODEL_PATH = "my-model1.h5" # Your EfficientNet Model
# ---------------------

print(f" Loading EfficientNet Model from {MODEL_PATH}...")

# --- ROBUST MODEL LOADING ---
if not os.path.exists(MODEL_PATH):
    print(f" FATAL ERROR: Model file '{MODEL_PATH}' not found.")
    sys.exit(1)

try:
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print(" Model Loaded Successfully!")
except Exception as e:
    print(f" Load Error: {e}")
    model = None
    
# Original 5 Classes (Used for model output)
CLASSES = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']

# --- PLACEHOLDER FUNCTION (NOT USED) ---
# We keep this here to prevent Python errors, but it is never called 
# because Port 5002 handles the heatmap.
def make_gradcam_heatmap(img_array, model):
    return np.zeros((600, 600)) 
# ---------------------------------------

# --- FLASK API ENDPOINT ---
@app.route('/analyze', methods=['POST'])
def analyze():
    print("\n NEW REQUEST RECEIVED at /analyze")

    if model is None:
        print(" Error: Model is not loaded.")
        return jsonify({"error": "Model not loaded"}), 500

    if 'file' not in request.files:
        return jsonify({"error": "No file provided in request"}), 400
    
    file = request.files['file']
    
    try:
        # --- 1. PRE-PROCESSING & PREDICTION ---
        img_pil = Image.open(BytesIO(file.read())).convert('RGB')
        img_resized = img_pil.resize((600, 600)) 
        img_array = np.array(img_resized)
        img_batch = np.expand_dims(img_array, axis=0)

        print(" Running AI Prediction (EfficientNet)...")
        preds_probs = model.predict(img_batch, verbose=0)[0]
        original_class_idx = np.argmax(preds_probs)
        confidence = float(np.max(preds_probs)) * 100
        
        # NOTE: Console print removed per user request
        print(f" Prediction Complete: {CLASSES[original_class_idx]} with {confidence:.2f}% confidence") 
        
        # --- 2. SEND RAW PREDICTION ONLY ---
        # Node.js needs the raw index and confidence for grouping
        return jsonify({
            "original_class_idx": int(original_class_idx),
            "confidence": confidence,
        })
        
    except Exception as e:
        print(f" Critical Prediction Error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5001, debug=False)