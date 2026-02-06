#!/usr/bin/env python3
"""
Test script to verify deduplication functionality.
This script tests the remove_duplicate_detections function.
"""

import numpy as np
import torch
from torchvision.ops import nms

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

def test_deduplication():
    """Test the deduplication function with various scenarios."""
    print("🧪 Testing Deduplication Function (torchvision NMS)")
    print("=" * 50)
    # Test case 1: No duplicates
    print("\nTest 1: No duplicates")
    boxes1 = np.array([[10, 10, 30, 30], [50, 50, 70, 70]])
    labels1 = np.array([1, 2])
    scores1 = np.array([0.9, 0.8])
    dedup_boxes, dedup_labels, dedup_scores = remove_duplicate_detections(boxes1, labels1, scores1)
    print(f"Original: {len(boxes1)}, After dedup: {len(dedup_boxes)}")
    assert len(dedup_boxes) == len(boxes1), "Should keep all when no duplicates"
    print("✅ Test 1 passed")
    # Test case 2: Duplicate boxes (high overlap)
    print("\nTest 2: Duplicate boxes (high overlap)")
    boxes2 = np.array([[10, 10, 30, 30], [12, 12, 32, 32], [50, 50, 70, 70]])
    labels2 = np.array([1, 1, 2])
    scores2 = np.array([0.9, 0.7, 0.8])
    dedup_boxes, dedup_labels, dedup_scores = remove_duplicate_detections(boxes2, labels2, scores2)
    print(f"Original: {len(boxes2)}, After dedup: {len(dedup_boxes)}")
    assert len(dedup_boxes) < len(boxes2), "Should remove duplicates"
    print("✅ Test 2 passed")
    # Test case 3: Empty input
    print("\nTest 3: Empty input")
    boxes3 = np.array([])
    labels3 = np.array([])
    scores3 = np.array([])
    dedup_boxes, dedup_labels, dedup_scores = remove_duplicate_detections(boxes3, labels3, scores3)
    print(f"Original: {len(boxes3)}, After dedup: {len(dedup_boxes)}")
    assert len(dedup_boxes) == 0, "Should handle empty input"
    print("✅ Test 3 passed")
    # Test case 4: Different labels (should not be considered duplicates)
    print("\nTest 4: Different labels")
    boxes4 = np.array([[10, 10, 30, 30], [12, 12, 32, 32]])
    labels4 = np.array([1, 2])  # Different labels
    scores4 = np.array([0.9, 0.8])
    dedup_boxes, dedup_labels, dedup_scores = remove_duplicate_detections(boxes4, labels4, scores4)
    print(f"Original: {len(boxes4)}, After dedup: {len(dedup_boxes)}")
    assert len(dedup_boxes) == len(boxes4), "Should keep different labels"
    print("✅ Test 4 passed")
    # Test case 5: Low overlap (should keep both)
    print("\nTest 5: Low overlap")
    boxes5 = np.array([[10, 10, 30, 30], [40, 40, 60, 60]])
    labels5 = np.array([1, 1])
    scores5 = np.array([0.9, 0.8])
    dedup_boxes, dedup_labels, dedup_scores = remove_duplicate_detections(boxes5, labels5, scores5)
    print(f"Original: {len(boxes5)}, After dedup: {len(dedup_boxes)}")
    assert len(dedup_boxes) == len(boxes5), "Should keep low overlap boxes"
    print("✅ Test 5 passed")
    print("\n" + "=" * 50)
    print("🎉 All deduplication tests passed!")
    return True

if __name__ == "__main__":
    try:
        test_deduplication()
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc() 