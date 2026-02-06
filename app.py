import torch
import torchvision
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F
from torchvision.transforms import Compose
import os
import matplotlib
matplotlib.use('Agg')  # Set non-interactive backend to avoid GUI warnings
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
import io
import base64

from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
from torchvision.ops import nms

app = Flask(__name__)

# --- Configuration (Ensure these match your training setup) ---
NUM_CLASSES = 3 # 1 (empty) + 1 (occupied) + 1 (background)
MODEL_SAVE_PATH = 'models/best_parking_detector.pth' # Path where your best model is saved
DEVICE = torch.device('cpu') # Force CPU for local demonstration
MAX_DETECTIONS = 10000  # Maximum number of detections to allow

# Define category names for visualization (match your COCO category IDs)
CATEGORY_NAMES = {1: 'Empty Space', 2: 'Occupied Space'}

# --- Model Definition (Must match the one used for training) ---
def get_model_instance_segmentation(num_classes):
    """
    Loads a pre-trained Faster R-CNN model and modifies its classification head
    to match the number of custom classes.
    """
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=weights)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    # Remove detection limits to allow unlimited detections
    # Set post_nms_topk_test to a very high value (default is 100)
    model.roi_heads.post_nms_topk_test = MAX_DETECTIONS  # Allow up to MAX_DETECTIONS detections
    model.roi_heads.post_nms_topk_train = MAX_DETECTIONS  # Also update training limit for consistency
    
    # Increase RPN limits to generate more proposals
    model.rpn.post_nms_topk_test = MAX_DETECTIONS  # Allow more RPN proposals
    model.rpn.post_nms_topk_train = MAX_DETECTIONS
    
    # Increase pre_nms_topk to generate more initial proposals
    model.rpn.pre_nms_topk_train = MAX_DETECTIONS
    model.rpn.pre_nms_topk_test = MAX_DETECTIONS
    
    return model

# --- Load the trained model ---
# This part runs once when the Flask app starts
model = None # Initialize model as None
try:
    print(f"Loading model from {MODEL_SAVE_PATH}...")
    if not os.path.exists(MODEL_SAVE_PATH):
        print(f"Error: Model file not found at '{MODEL_SAVE_PATH}'. Please ensure you have trained the model and saved it correctly.")
        # In a real app, you might want to serve an error page or prevent startup.
        # For this example, we'll just log and continue, but inference will fail.
        raise FileNotFoundError(f"Model file not found at '{MODEL_SAVE_PATH}'")
    
    model = get_model_instance_segmentation(NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
    
    # IMPORTANT: Apply detection limits AFTER loading the model state
    # This ensures our configuration isn't overwritten by the saved model
    print(f"Applying detection limits: {MAX_DETECTIONS} detections allowed")
    model.roi_heads.post_nms_topk_test = MAX_DETECTIONS
    model.roi_heads.post_nms_topk_train = MAX_DETECTIONS
    model.rpn.post_nms_topk_test = MAX_DETECTIONS
    model.rpn.post_nms_topk_train = MAX_DETECTIONS
    model.rpn.pre_nms_topk_train = MAX_DETECTIONS
    model.rpn.pre_nms_topk_test = MAX_DETECTIONS
    
    model.to(DEVICE)
    model.eval() # Set model to evaluation mode
    print("Model loaded and set to evaluation mode (on CPU).")
    print(f"Final configuration - ROI Heads test limit: {model.roi_heads.post_nms_topk_test}")
    print(f"Final configuration - RPN test limit: {model.rpn.post_nms_topk_test}")
except Exception as e:
    print(f"Failed to load model: {e}")
    model = None # Ensure model is None if loading fails

# --- Inference Transformation (Must match validation/test transforms) ---
transform_inference = Compose([
    F.to_tensor,
    torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def rotate_image(image, angle):
    """
    Rotate an image by the specified angle.
    """
    if angle == 0:
        return image
    elif angle == 90:
        return image.transpose(Image.ROTATE_90)
    elif angle == 180:
        return image.transpose(Image.ROTATE_180)
    elif angle == 270:
        return image.transpose(Image.ROTATE_270)
    else:
        return image.rotate(angle, expand=True)

# This function is no longer needed as detection logic is now handled directly in predict_and_visualize_image_multi_angle

def remove_duplicate_detections(boxes, labels, scores, iou_threshold=0.5):
    """
    Remove duplicate detections using torchvision.ops.nms (per class).
    Returns deduplicated boxes, labels, and scores.
    """
    if len(boxes) == 0:
        return boxes, labels, scores
    boxes = np.array(boxes)
    labels = np.array(labels)
    scores = np.array(scores)
    keep_indices = []
    for cls in np.unique(labels):
        cls_indices = np.where(labels == cls)[0]
        if len(cls_indices) == 0:
            continue
        cls_boxes = torch.tensor(boxes[cls_indices], dtype=torch.float32)
        cls_scores = torch.tensor(scores[cls_indices], dtype=torch.float32)
        keep = nms(cls_boxes, cls_scores, iou_threshold).numpy()
        keep_indices.extend(cls_indices[keep])
    keep_indices = np.array(keep_indices)
    # Sort by score descending
    sorted_indices = np.argsort(scores[keep_indices])[::-1]
    keep_indices = keep_indices[sorted_indices]
    return boxes[keep_indices], labels[keep_indices], scores[keep_indices]

def predict_and_visualize_image_multi_angle(image: Image.Image, score_threshold: float = 0.5):
    """
    Performs inference on 2 different perspectives: original and 180° center rotation.
    Returns individual perspective images and combined result.
    """
    if model is None:
        return None, 0, 0, "Model not loaded. Please check server logs.", {}

    model.eval()
    
    # Define perspectives: original and 180° rotation around center
    perspectives = ['original', 'rotated']
    
    all_boxes = []
    all_labels = []
    all_scores = []
    perspective_info = []  # Track which perspective each detection came from
    per_perspective_stats = {}  # Track stats per perspective
    individual_perspective_images = {}  # Store individual perspective visualizations
    
    print(f"Detecting spots from {len(perspectives)} different perspectives...")
    
    # Detect spots in each perspective
    for i, perspective in enumerate(perspectives):
        print(f"Processing {perspective} perspective...")
        
        # Get detections for this perspective
        if model is None:
            boxes, labels, scores = [], [], []
        else:
            # Create the perspective image
            if perspective == 'original':
                perspective_image = image
            else:  # rotated - 180° around center
                perspective_image = image.rotate(180, expand=False)  # expand=False keeps same size
            
            # Perform detection on perspective image
            img_tensor = transform_inference(perspective_image.convert("RGB")).to(DEVICE)
            
            with torch.no_grad():
                prediction = model([img_tensor])
            
            boxes = prediction[0]['boxes'].cpu().numpy()
            labels = prediction[0]['labels'].cpu().numpy()
            scores = prediction[0]['scores'].cpu().numpy()
            
            # Filter by threshold
            keep_indices = scores > score_threshold
            boxes = boxes[keep_indices]
            labels = labels[keep_indices]
            scores = scores[keep_indices]
        
        print(f"  {perspective.capitalize()} perspective: Found {len(boxes)} detections")
        
        # Track per-perspective statistics
        per_perspective_stats[perspective] = {
            'total_detections': int(len(boxes)),
            'empty_spaces': int(np.sum(labels == 1)),
            'occupied_spaces': int(np.sum(labels == 2)),
            'avg_confidence': float(np.mean(scores)) if len(scores) > 0 else 0.0
        }
        
        # Create individual perspective visualization using original coordinates
        if len(boxes) > 0:
            fig, ax = plt.subplots(1, figsize=(12, 9))
            
            # Show the perspective image
            ax.imshow(perspective_image)
            
            color_map = {1: 'green', 2: 'red'}
            empty_count = 0
            occupied_count = 0
            
            # Sort by confidence score
            sorted_indices = np.argsort(scores)[::-1]
            sorted_boxes = boxes[sorted_indices]
            sorted_labels = labels[sorted_indices]
            sorted_scores = scores[sorted_indices]
            
            drawn_texts = []
            
            for box, label, score in zip(sorted_boxes, sorted_labels, sorted_scores):
                x_min, y_min, x_max, y_max = map(int, box)
                width = x_max - x_min
                height = y_max - y_min
                
                color = color_map.get(label, 'blue')
                rect = patches.Rectangle((x_min, y_min), width, height,
                                         linewidth=2, edgecolor=color, facecolor='none')
                ax.add_patch(rect)
                
                # Add label for empty spaces only (to avoid clutter)
                if label == 1:
                    label_text = f"{CATEGORY_NAMES.get(label, 'Unknown')}: {score:.2f}"
                    text_x = x_min
                    text_y = y_min - 5
                    if text_y < 0:
                        text_y = 5
                    
                    # Avoid overlapping text
                    for existing_text_pos in drawn_texts:
                        if abs(text_x - existing_text_pos[0]) < 50 and abs(text_y - existing_text_pos[1]) < 15:
                            text_y -= 10
                    drawn_texts.append((text_x, text_y))
                    
                    ax.text(text_x, text_y, label_text,
                            color='white', fontsize=7,
                            bbox=dict(facecolor=color, alpha=0.8, edgecolor='none', pad=1),
                            verticalalignment='bottom', horizontalalignment='left')
                
                if label == 1:
                    empty_count += 1
                elif label == 2:
                    occupied_count += 1
            
            ax.set_title(f"{perspective.capitalize()} Perspective Detection Results (Threshold: {score_threshold})\nEmpty: {empty_count}, Occupied: {occupied_count}")
            ax.axis('off')
            
            # Save matplotlib figure to a bytes buffer and then encode to base64
            buf = io.BytesIO()
            plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
            plt.close(fig)  # Close the figure to free up memory
            buf.seek(0)
            img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
            
            individual_perspective_images[perspective] = img_base64
        else:
            # Create empty visualization for perspectives with no detections
            fig, ax = plt.subplots(1, figsize=(12, 9))
            
            # Show the perspective image even when no detections
            ax.imshow(perspective_image)
            
            ax.set_title(f"{perspective.capitalize()} Perspective Detection Results (Threshold: {score_threshold})\nNo detections found")
            ax.axis('off')
            
            buf = io.BytesIO()
            plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
            plt.close(fig)
            buf.seek(0)
            img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
            
            individual_perspective_images[perspective] = img_base64
        
        # Transform coordinates back to original image orientation for combination
        if perspective == 'rotated' and len(boxes) > 0:
            w, h = perspective_image.size
            
            adjusted_boxes = []
            for box in boxes:
                x_min, y_min, x_max, y_max = box
                
                # Rotate 180° around center: (x,y) -> (w-x, h-y)
                new_x_min = w - x_max
                new_y_min = h - y_max
                new_x_max = w - x_min
                new_y_max = h - y_min
                
                adjusted_boxes.append([new_x_min, new_y_min, new_x_max, new_y_max])
            
            boxes = np.array(adjusted_boxes)
        
        # Add perspective information for each detection
        for j in range(len(boxes)):
            perspective_info.append(perspective)
        
        all_boxes.extend(boxes)
        all_labels.extend(labels)
        all_scores.extend(scores)
    
    # Convert to numpy arrays
    all_boxes = np.array(all_boxes)
    all_labels = np.array(all_labels)
    all_scores = np.array(all_scores)
    perspective_info = np.array(perspective_info)
    
    print(f"Total detections from all perspectives: {len(all_boxes)}")
    print(f"Empty spaces detected: {np.sum(all_labels == 1)}")
    print(f"Occupied spaces detected: {np.sum(all_labels == 2)}")
    
    # Remove duplicate detections
    print("Removing duplicate detections...")
    deduplicated_boxes, deduplicated_labels, deduplicated_scores = remove_duplicate_detections(
        all_boxes, all_labels, all_scores, iou_threshold=0.5
    )
    
    print(f"After deduplication: {len(deduplicated_boxes)} detections")
    print(f"Empty spaces after deduplication: {np.sum(deduplicated_labels == 1)}")
    print(f"Occupied spaces after deduplication: {np.sum(deduplicated_labels == 2)}")
    
    # Create combined visualization
    fig, ax = plt.subplots(1, figsize=(12, 9))
    ax.imshow(image)
    
    color_map = {1: 'green', 2: 'red'}
    empty_count = 0
    occupied_count = 0
    
    # Sort by confidence score
    sorted_indices = np.argsort(deduplicated_scores)[::-1]
    deduplicated_boxes = deduplicated_boxes[sorted_indices]
    deduplicated_labels = deduplicated_labels[sorted_indices]
    deduplicated_scores = deduplicated_scores[sorted_indices]
    
    drawn_texts = []
    
    for i, (box, label, score) in enumerate(zip(deduplicated_boxes, deduplicated_labels, deduplicated_scores)):
        x_min, y_min, x_max, y_max = map(int, box)
        width = x_max - x_min
        height = y_max - y_min
        
        color = color_map.get(label, 'blue')
        rect = patches.Rectangle((x_min, y_min), width, height,
                                 linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)
        
        # Add label for empty spaces only (to avoid clutter)
        if label == 1:
            label_text = f"{CATEGORY_NAMES.get(label, 'Unknown')}: {score:.2f}"
            text_x = x_min
            text_y = y_min - 5
            if text_y < 0:
                text_y = 5
            
            # Avoid overlapping text
            for existing_text_pos in drawn_texts:
                if abs(text_x - existing_text_pos[0]) < 50 and abs(text_y - existing_text_pos[1]) < 15:
                    text_y -= 10
            drawn_texts.append((text_x, text_y))
            
            ax.text(text_x, text_y, label_text,
                    color='white', fontsize=7,
                    bbox=dict(facecolor=color, alpha=0.8, edgecolor='none', pad=1),
                    verticalalignment='bottom', horizontalalignment='left')
        
        if label == 1:
            empty_count += 1
        elif label == 2:
            occupied_count += 1
    
    ax.set_title(f"Multi-Perspective Detection Results (Threshold: {score_threshold})\nEmpty: {empty_count}, Occupied: {occupied_count}")
    ax.axis('off')
    
    # Save matplotlib figure to a bytes buffer and then encode to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close(fig) # Close the figure to free up memory
    buf.seek(0)
    img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    
    return img_base64, empty_count, occupied_count, None, per_perspective_stats, individual_perspective_images

def predict_and_visualize_image_single(image: Image.Image, score_threshold: float = 0.5):
    """
    Performs inference and visualization on a single angle, returning the annotated image as a base64 string
    and occupancy counts.
    """
    if model is None:
        return None, 0, 0, "Model not loaded. Please check server logs."

    model.eval()

    img_tensor = transform_inference(image.convert("RGB")).to(DEVICE)

    with torch.no_grad():
        prediction = model([img_tensor])

    boxes = prediction[0]['boxes'].cpu().numpy()
    labels = prediction[0]['labels'].cpu().numpy()
    scores = prediction[0]['scores'].cpu().numpy()

    # Debug: Print total detections found
    print(f"Total detections before threshold: {len(boxes)}")

    keep_indices = scores > score_threshold
    boxes = boxes[keep_indices]
    labels = labels[keep_indices]
    scores = scores[keep_indices]
    
    # Debug: Print detections after threshold
    print(f"Detections after threshold ({score_threshold}): {len(boxes)}")
    print(f"Empty spaces detected: {np.sum(labels == 1)}")
    print(f"Occupied spaces detected: {np.sum(labels == 2)}")

    fig, ax = plt.subplots(1, figsize=(12, 9))
    ax.imshow(image)

    color_map = {1: 'green', 2: 'red'}

    empty_count = 0
    occupied_count = 0

    sorted_indices = np.argsort(scores)[::-1]
    boxes = boxes[sorted_indices]
    labels = labels[sorted_indices]
    scores = scores[sorted_indices]

    drawn_texts = []

    for box, label, score in zip(boxes, labels, scores):
        x_min, y_min, x_max, y_max = map(int, box)
        width = x_max - x_min
        height = y_max - y_min

        color = color_map.get(label, 'blue')
        rect = patches.Rectangle((x_min, y_min), width, height,
                                 linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)

        if label == 1:
            label_text = f"{CATEGORY_NAMES.get(label, 'Unknown')}: {score:.2f}"
            text_x = x_min
            text_y = y_min - 5
            if text_y < 0:
                text_y = 5

            for existing_text_pos in drawn_texts:
                if abs(text_x - existing_text_pos[0]) < 50 and abs(text_y - existing_text_pos[1]) < 15:
                    text_y -= 10
            drawn_texts.append((text_x, text_y))

            ax.text(text_x, text_y, label_text,
                    color='white', fontsize=7,
                    bbox=dict(facecolor=color, alpha=0.8, edgecolor='none', pad=1),
                    verticalalignment='bottom', horizontalalignment='left')

        if label == 1:
            empty_count += 1
        elif label == 2:
            occupied_count += 1

    ax.set_title(f"Single-Angle Detection Results (Threshold: {score_threshold})\nEmpty: {empty_count}, Occupied: {occupied_count}")
    ax.axis('off')

    # Save matplotlib figure to a bytes buffer and then encode to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close(fig) # Close the figure to free up memory
    buf.seek(0)
    img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')

    return img_base64, empty_count, occupied_count, None # Return None for error_message

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image part in the request"}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No selected image file"}), 400

    if file:
        try:
            image = Image.open(io.BytesIO(file.read()))
            
            # Check image size and warn if too large
            width, height = image.size
            if width > 2000 or height > 2000:
                print(f"Warning: Large image detected ({width}x{height}). This may slow down processing.")
            
            score_threshold = float(request.form.get('score_threshold', 0.5))
            
            # Get max_detections parameter if provided
            max_detections = int(request.form.get('max_detections', MAX_DETECTIONS))
            
            # Get multi_angle parameter
            multi_angle = request.form.get('multi_angle', 'true').lower() == 'true'
            
            if multi_angle:
                img_base64, empty_count, occupied_count, error_msg, per_angle_stats, individual_angle_images = predict_and_visualize_image_multi_angle(image, score_threshold)
            else:
                # Use the original single-angle detection
                img_base64, empty_count, occupied_count, error_msg = predict_and_visualize_image_single(image, score_threshold)
                per_angle_stats = {}
                individual_angle_images = {} # Ensure it's an empty dict if not multi-angle

            if error_msg:
                return jsonify({"error": error_msg}), 500

            return jsonify({
                "image": img_base64,
                "empty_spaces": empty_count,
                "occupied_spaces": occupied_count,
                "total_detections": empty_count + occupied_count,
                "multi_angle_used": multi_angle,
                "detection_method": "Multi-Angle (4 rotations)" if multi_angle else "Single-Angle",
                "per_angle_stats": per_angle_stats if multi_angle else {},
                "individual_angle_images": individual_angle_images if multi_angle else {},
                "image_info": {
                    "width": width,
                    "height": height,
                    "size_warning": width > 2000 or height > 2000
                }
            })
        except Exception as e:
            print(f"Error during prediction: {str(e)}")
            return jsonify({"error": f"Processing error: {str(e)}"}), 500

@app.route('/config', methods=['GET'])
def get_config():
    """Return current configuration settings"""
    return jsonify({
        "max_detections": MAX_DETECTIONS,
        "num_classes": NUM_CLASSES,
        "device": str(DEVICE)
    })

if __name__ == '__main__':
    # Ensure the models directory exists
    os.makedirs('models', exist_ok=True)
    # If you run this directly, it will serve on http://127.0.0.1:5000/
    app.run(debug=True) # debug=True enables auto-reloading and better error messages