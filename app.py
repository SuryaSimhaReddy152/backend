import os
import sys
import numpy as np
import tensorflow as tf
import cv2
import base64
from flask import Flask, request, jsonify
from io import BytesIO
from PIL import Image
import pkg_resources

# ==========================================
# 🛑 ENVIRONMENT SETUP 🛑
# We are using the MODERN TensorFlow/Keras loader. 
# Assuming TensorFlow was reinstalled to a stable version (e.g., 2.15.0).
# ==========================================
# We explicitly remove the legacy Keras flag which caused conflicts.
# os.environ["TF_USE_LEGACY_KERAS"] = "1" # <-- REMOVED/COMMENTED OUT
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0" 

app = Flask(__name__)

# --- CONFIGURATION ---
MODEL_PATH = 'Resnet50.keras' 
# ---------------------

print(f"⏳ Loading Model from {MODEL_PATH}...")

# --- ROBUST MODEL LOADING ---
if not os.path.exists(MODEL_PATH):
    print(f"❌ FATAL ERROR: Model file '{MODEL_PATH}' not found in the current directory.")
    print("Please ensure the model file is present or correct the MODEL_PATH.")
    sys.exit(1)

try:
    # Use compile=False to maximize compatibility during load
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print("✅ Model Loaded Successfully!")
except Exception as e:
    print(f"❌ Load Error: {e}")
    # --- Debug Information ---
    tf_version = tf.__version__
    try:
        keras_version = pkg_resources.get_distribution("tf-keras").version
    except:
        keras_version = "unknown (package check failed)"
        
    print(f"Debug: Keras Backend Version (tf-keras): {keras_version}")
    print(f"Debug: TensorFlow Version: {tf_version}")
    model = None
    
# --- END ROBUST MODEL LOADING ---

# Original 5 Classes (Used for model output)
CLASSES = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']

# --- GRADCAM HEATMAP FUNCTION ---
def make_gradcam_heatmap(img_array, model):
    if model is None: return np.zeros((600, 600))
    
    # 1. Identify the Nested Base Model and Target Layer
    try:
        # NOTE: This assumes the base model is EfficientNet B0, as per your original code.
        # If your model is ResNet50, these layer names ('efficientnetb0', 'top_activation') 
        # WILL CAUSE A ValueError LATER when the model loads.
        base_model_layer = model.get_layer('efficientnetb0')
        last_conv_layer = base_model_layer.get_layer('top_activation') 
    except ValueError:
        print("❌ Error: Cannot find required EfficientNet layers for GradCAM.")
        print("If your model is ResNet50, you must update layer names here.")
        return np.zeros((600, 600))

    print(f"🔥 Generating Heatmap using layer: {last_conv_layer.name} (Nested)")

    # 2. BUILD GRADIENT MODEL 
    grad_model = tf.keras.models.Model(
        inputs=[base_model_layer.input],
        outputs=[last_conv_layer.output, model.output]
    )

    # 3. FORWARD PASS AND GRADIENT CALCULATION
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array) 
        pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    # 4. COMPUTE GRADIENTS
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # 5. CREATE HEATMAP
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

# --- FLASK API ENDPOINT ---
@app.route('/analyze', methods=['POST'])
def analyze():
    print("\n🔔 NEW REQUEST RECEIVED at /analyze")

    if model is None:
        print("❌ Error: Model is not loaded.")
        return jsonify({"error": "Model not loaded"}), 500

    if 'file' not in request.files:
        print("❌ Error: No file provided in request.")
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    print(f"📄 Processing Image: {file.filename}")
    
    try:
        # --- 1. PRE-PROCESSING & PREDICTION ---
        img_pil = Image.open(BytesIO(file.read())).convert('RGB')
        img_resized = img_pil.resize((600, 600)) 
        img_array = np.array(img_resized)
        img_batch = np.expand_dims(img_array, axis=0)

        print("🧠 Running AI Prediction...")
        # Use verbose=0 to suppress Keras output during prediction
        preds_probs = model.predict(img_batch, verbose=0)[0]
        original_class_idx = np.argmax(preds_probs)
        
        # --- 2. FINAL 3-STAGE GROUPING LOGIC ---
        
        new_diagnosis = "Error"
        new_severity = -1
        new_confidence = 0.0
        
        if original_class_idx in [0, 1]:
            # Group: No DR (0) & Mild (1) -> New Severity 0
            new_diagnosis = "No DR" 
            new_severity = 0
            new_confidence = (preds_probs[0] + preds_probs[1]) * 100
            
        elif original_class_idx in [2, 3]:
            # Group: Moderate (2) & Severe (3) -> New Severity 1
            new_diagnosis = "Moderate DR"
            new_severity = 1
            new_confidence = (preds_probs[2] + preds_probs[3]) * 100
            
        elif original_class_idx == 4:
            # Group: Proliferative (4) -> New Severity 2
            new_diagnosis = "Proliferative DR"
            new_severity = 2
            new_confidence = preds_probs[4] * 100
            
        else:
            new_diagnosis = CLASSES[original_class_idx]
            new_severity = original_class_idx
            new_confidence = float(np.max(preds_probs)) * 100

        print(f"✅ Prediction Complete: Group {new_severity} ({new_diagnosis}) with {new_confidence:.2f}% confidence")

        # --- 3. HEATMAP GENERATION ---
        heatmap_uri = None
        try:
            print("🔥 Generating Heatmap...")
            
            heatmap = make_gradcam_heatmap(img_batch, model) 
            
            heatmap = cv2.resize(heatmap, (600, 600)) 
            heatmap = np.uint8(255 * heatmap) 
            heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
            
            # Superimpose the heatmap onto the original image
            superimposed_img = heatmap * 0.4 + img_array.astype(float) * 0.6 
            
            superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
            
            _, buffer = cv2.imencode('.jpg', superimposed_img)
            heatmap_b64 = base64.b64encode(buffer).decode('utf-8')
            heatmap_uri = f"data:image/jpeg;base64,{heatmap_b64}"
            print("✅ Heatmap Encoded Successfully!")
            
        except Exception as e:
            print(f"⚠️ Heatmap Generation Failed: {e}")
            heatmap_uri = None 

        print("🚀 Sending Response back...")
        return jsonify({
            "diagnosis": new_diagnosis,
            "severity": int(new_severity),
            "confidence": float(new_confidence),
            "heatmap": heatmap_uri
        })
        
    except Exception as e:
        print(f"❌ Critical Prediction Error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5001, debug=False)