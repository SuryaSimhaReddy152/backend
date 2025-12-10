import os
import sys

# ==========================================
# 🛑 THE MAGIC FIX 🛑
# This must run BEFORE importing tensorflow!
# ==========================================
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import tensorflow as tf
import cv2
import base64
from flask import Flask, request, jsonify
from io import BytesIO
from PIL import Image

app = Flask(__name__)

# --- CONFIGURATION ---
MODEL_PATH = 'my-model1.h5' 
# ---------------------

print(f"⏳ Loading Model from {MODEL_PATH}...")

try:
    # Use standard loading. The env var above fixes the version conflict.
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model Loaded Successfully!")
except Exception as e:
    print(f"❌ Load Error: {e}")
    # Print the specific Keras version to debug if it fails again
    print(f"Debug: Keras Version: {tf.keras.__version__}")
    model = None

CLASSES = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']

def make_gradcam_heatmap(img_array, model, last_conv_layer_name="top_activation"):
    if model is None: return np.zeros((456, 456))
    
    # 1. Search for the target layer (Handling Nested Models)
    target_layer = None
    
    # Try finding it directly
    try:
        target_layer = model.get_layer(last_conv_layer_name)
    except ValueError:
        # If not found, check if it's inside a nested model (like 'efficientnetb0')
        print(f"⚠️ Layer '{last_conv_layer_name}' not found at top level. Searching inside nested layers...")
        for layer in model.layers:
            # Check if this layer is actually a sub-model (EfficientNet)
            if hasattr(layer, 'layers'): 
                try:
                    target_layer = layer.get_layer(last_conv_layer_name)
                    print(f"✅ Found '{last_conv_layer_name}' inside layer '{layer.name}'")
                    # We need a new model that outputs this inner layer
                    # Create a sub-model that goes from Input -> Target Layer
                    grad_model = tf.keras.models.Model(
                        inputs=[layer.input],
                        outputs=[target_layer.output, layer.output]
                    )
                    
                    with tf.GradientTape() as tape:
                        # We have to compute gradients on the sub-model
                        # Note: This is complex. Simplified approach:
                        # Pass input to sub-model
                        # We need to preprocess input for the sub-model if needed.
                        pass
                except ValueError:
                    continue

    # --- SIMPLIFIED ROBUST FIX ---
    # Instead of complex sub-model graph manipulation (which breaks easily),
    # let's automatically find the last 4D layer of the TOP model.
    
    last_conv_layer = None
    for layer in reversed(model.layers):
        # We look for a layer with 4D output (batch, height, width, channels)
        if len(layer.output_shape) == 4:
            last_conv_layer = layer
            break

    if last_conv_layer is None:
        print("❌ Could not find a suitable Convolutional layer for Heatmap.")
        return np.zeros((456, 456))

    print(f"🔥 Generating Heatmap using layer: {last_conv_layer.name}")

    grad_model = tf.keras.models.Model(
        inputs=[model.inputs],
        outputs=[last_conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()
@app.route('/analyze', methods=['POST'])
def analyze():
    # --- 1. LOG REQUEST IMMEDIATELY ---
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
        img_pil = Image.open(BytesIO(file.read())).convert('RGB')
        
        # RESIZE to 456x456
        img_resized = img_pil.resize((600, 600)) 
        img_array = np.array(img_resized)
        img_batch = np.expand_dims(img_array, axis=0)

        print("🧠 Running AI Prediction...")
        preds = model.predict(img_batch)
        class_idx = np.argmax(preds)
        confidence = float(np.max(preds)) * 100
        print(f"✅ Prediction Complete: Class {class_idx} ({CLASSES[class_idx]})")

        heatmap_uri = None
        try:
            print("🔥 Generating Heatmap...")
            heatmap = make_gradcam_heatmap(img_batch, model, "top_activation")
            heatmap = np.uint8(255 * heatmap)
            heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
            heatmap = cv2.resize(heatmap, (img_array.shape[1], img_array.shape[0]))
            
            superimposed_img = heatmap * 0.4 + img_array
            superimposed_img = np.clip(superimposed_img, 0, 255).astype('uint8')
            
            _, buffer = cv2.imencode('.jpg', superimposed_img)
            heatmap_b64 = base64.b64encode(buffer).decode('utf-8')
            heatmap_uri = f"data:image/jpeg;base64,{heatmap_b64}"
        except Exception as e:
            print(f"⚠️ Heatmap Generation Failed: {e}")

        print("🚀 Sending Response back to Node.js")
        return jsonify({
            "diagnosis": CLASSES[class_idx],
            "severity": int(class_idx),
            "confidence": confidence,
            "heatmap": heatmap_uri
        })
        
    except Exception as e:
        print(f"❌ Critical Prediction Error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(port=5001, debug=False)