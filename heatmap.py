import os
import numpy as np
import tensorflow as tf
from PIL import Image
import io
import cv2
import base64
from flask import Flask, request, jsonify
import matplotlib.pyplot as plt
from io import BytesIO

# ==========================================
# ENVIRONMENT CONFIGURATION
# ==========================================
# Ensure Keras compatibility
os.environ["TF_USE_LEGACY_KERAS"] = "1" 
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

app = Flask(__name__)

# --------------------------
# 1. Constants (must match training/saving)
# --------------------------
IMG_HEIGHT = 356 
IMG_WIDTH = 536 
HIDDEN_DIM = 512
NUM_CLASSES = 5
MODEL_WEIGHTS_PATH = 'complete_mobilenet_model.h5' # Path to your saved MobileNetV2 weights

# --------------------------
# 2. Recreate Model Architecture
# --------------------------
# The model MUST be defined exactly as it was during training
class NetworkPretrained(tf.keras.Model):
    def __init__(self, hidden_dim, num_classes,
                 reg=tf.keras.regularizers.l2(0.0001)):
        super(NetworkPretrained, self).__init__()

        self.pretrained = tf.keras.applications.MobileNetV2(
            input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
            include_top=False,
            weights='imagenet'
        )

        fine_tune_at = 100
        for layer in self.pretrained.layers[:fine_tune_at]:
            layer.trainable = False

        self.l1 = tf.keras.layers.Dense(hidden_dim, activation='relu', kernel_regularizer=reg, bias_regularizer=reg)
        self.l2 = tf.keras.layers.Dense(hidden_dim, activation='relu', kernel_regularizer=reg, bias_regularizer=reg)
        self.l3 = tf.keras.layers.Dense(hidden_dim, activation='relu', kernel_regularizer=reg, bias_regularizer=reg)

        self.out = tf.keras.layers.Dense(num_classes, activation='softmax', kernel_regularizer=reg, bias_regularizer=reg)

    # CRITICAL: Dual output is required for Grad-CAM
    def call(self, obs):
        fin_cnn_layer = self.pretrained(obs)
        x = tf.keras.layers.Flatten()(fin_cnn_layer)
        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        return self.out(x), fin_cnn_layer


# --------------------------
# 3. Load Model and Weights (FIXED)
# --------------------------
try:
    # Instantiate the model architecture
    model = NetworkPretrained(HIDDEN_DIM, NUM_CLASSES)
    
    # CRITICAL FIX: Build the model graph by calling it once with dummy input.
    # This ensures all layers are created and the weight loading logic knows 
    # the structure BEFORE it tries to match the weights.
    dummy = tf.zeros((1, IMG_HEIGHT, IMG_WIDTH, 3), dtype=tf.float32)
    _ = model(dummy) 
    
    # Load the weights. Using by_name=True handles mismatches from non-trainable layers.
    model.load_weights(MODEL_WEIGHTS_PATH, by_name=True)
    print(f"✅ MobileNetV2 Weights Loaded Successfully from {MODEL_WEIGHTS_PATH}!")
    
except Exception as e:
    print(f"❌ Model/Weight Load Error: {e}")
    model = None


# --------------------------
# 4. Grad-CAM implementation
# --------------------------
def compute_grad_cam(model, input_tensor):
    with tf.GradientTape() as tape:
        out, conv_output = model(input_tensor, training=False)
        y = tf.reduce_max(out, axis=1)

    grads = tape.gradient(y, conv_output)[0]
    conv_output = conv_output[0]

    weights = tf.reduce_mean(grads, axis=(0, 1))

    cam = tf.zeros(conv_output.shape[0:2], dtype=tf.float32)
    for i in range(conv_output.shape[-1]):
        cam += weights[i] * conv_output[:, :, i]

    cam = tf.nn.relu(cam)

    cam -= tf.reduce_min(cam)
    cam /= (tf.reduce_max(cam) + 1e-8)

    cam = tf.image.resize(
        cam[..., tf.newaxis],
        (IMG_HEIGHT, IMG_WIDTH),
        method='bilinear'
    )
    return tf.squeeze(cam, axis=-1).numpy()


# --------------------------
# 5. Preprocessing & Server Route
# --------------------------
def preprocess_image(pil_img: Image.Image):
    img = pil_img.convert('RGB')
    img = img.resize((IMG_WIDTH, IMG_HEIGHT)) 
    img_array = np.array(img).astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)    
    return img_array

@app.route('/generate_heatmap', methods=['POST'])
def generate_heatmap():
    print("\n🔔 NEW REQUEST RECEIVED at /generate_heatmap")
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    
    try:
        # Read and preprocess the image
        img_bytes = file.read()
        pil_img = Image.open(io.BytesIO(img_bytes))
        input_tensor = preprocess_image(pil_img)
        
        # Compute Grad-CAM
        print("🔥 Computing Grad-CAM...")
        cam_array = compute_grad_cam(model, tf.convert_to_tensor(input_tensor, dtype=tf.float32))

        # Convert CAM array to color image for Base64 encoding
        cam_img_uint8 = (cam_array * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(cam_img_uint8, cv2.COLORMAP_JET)
        
        # We need the original image array for blending
        orig_img_array = np.array(pil_img.convert('RGB')) 
        heatmap_resized = cv2.resize(heatmap_colored, (orig_img_array.shape[1], orig_img_array.shape[0]))
        
        # Blend (Superimpose)
        superimposed_img = cv2.addWeighted(orig_img_array.astype(np.uint8), 0.5, heatmap_resized, 0.5, 0)
        
        # Encode to Base64
        _, buffer = cv2.imencode('.jpg', superimposed_img)
        heatmap_b64 = base64.b64encode(buffer).decode('utf-8')
        heatmap_uri = f"data:image/jpeg;base64,{heatmap_b64}"
        
        print("✅ Heatmap Encoded Successfully!")

        return jsonify({"heatmap": heatmap_uri}), 200
        
    except Exception as e:
        print(f"❌ Heatmap Generation Critical Error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(port=5002, debug=True)