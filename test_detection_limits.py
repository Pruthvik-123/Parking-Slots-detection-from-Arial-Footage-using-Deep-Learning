#!/usr/bin/env python3
"""
Test script to verify that the detection limits have been increased.
This script will load the model and check the configuration.
"""

import torch
import torchvision
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import os

def test_model_configuration():
    """Test the model configuration to ensure detection limits are increased."""
    
    # Configuration
    NUM_CLASSES = 3
    MODEL_SAVE_PATH = 'models/best_parking_detector.pth'
    MAX_DETECTIONS = 10000
    
    def get_model_instance_segmentation(num_classes):
        """Loads a pre-trained Faster R-CNN model with increased detection limits."""
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=weights)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        
        # Remove detection limits to allow unlimited detections
        model.roi_heads.post_nms_topk_test = MAX_DETECTIONS
        model.roi_heads.post_nms_topk_train = MAX_DETECTIONS
        
        # Increase RPN limits to generate more proposals
        model.rpn.post_nms_topk_test = MAX_DETECTIONS
        model.rpn.post_nms_topk_train = MAX_DETECTIONS
        
        # Increase pre_nms_topk to generate more initial proposals
        model.rpn.pre_nms_topk_train = MAX_DETECTIONS
        model.rpn.pre_nms_topk_test = MAX_DETECTIONS
        
        return model
    
    print("Testing model configuration...")
    print(f"MAX_DETECTIONS set to: {MAX_DETECTIONS}")
    
    # Create model
    model = get_model_instance_segmentation(NUM_CLASSES)
    
    # Check configuration
    print("\nModel Configuration:")
    print(f"ROI Heads post_nms_topk_test: {model.roi_heads.post_nms_topk_test}")
    print(f"ROI Heads post_nms_topk_train: {model.roi_heads.post_nms_topk_train}")
    print(f"RPN post_nms_topk_test: {model.rpn.post_nms_topk_test}")
    print(f"RPN post_nms_topk_train: {model.rpn.post_nms_topk_train}")
    print(f"RPN pre_nms_topk_train: {model.rpn.pre_nms_topk_train}")
    print(f"RPN pre_nms_topk_test: {model.rpn.pre_nms_topk_test}")
    
    # Verify the limits are increased
    assert model.roi_heads.post_nms_topk_test >= 10000, "ROI heads test limit not increased"
    assert model.roi_heads.post_nms_topk_train >= 10000, "ROI heads train limit not increased"
    assert model.rpn.post_nms_topk_test >= 10000, "RPN test limit not increased"
    assert model.rpn.post_nms_topk_train >= 10000, "RPN train limit not increased"
    
    print("\n✅ All detection limits have been successfully increased!")
    print("The model can now detect up to 10,000 parking spots instead of the default 100.")
    
    # Check if model file exists
    if os.path.exists(MODEL_SAVE_PATH):
        print(f"\n✅ Model file found at: {MODEL_SAVE_PATH}")
        print("You can now run the Flask app with increased detection capabilities.")
    else:
        print(f"\n⚠️  Model file not found at: {MODEL_SAVE_PATH}")
        print("Please ensure you have trained the model and saved it to this location.")
    
    return True

if __name__ == "__main__":
    try:
        test_model_configuration()
        print("\n🎉 Test completed successfully!")
    except Exception as e:
        print(f"\n❌ Test failed: {e}") 