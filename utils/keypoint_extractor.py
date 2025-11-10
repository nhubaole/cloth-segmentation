"""
Keypoint extraction from segmentation masks
Extracts keypoints like centroids, corners, and contour points from segmented regions
"""

import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional


class KeypointExtractor:
    """Extract keypoints from segmentation masks"""
    
    def __init__(self):
        self.class_names = {
            0: "background",
            1: "upper_body",
            2: "lower_body", 
            3: "full_body"
        }
    
    def extract_keypoints(self, mask: np.ndarray, class_id: int, 
                        min_area: int = 100) -> Optional[Dict]:
        """
        Extract keypoints from a binary mask for a specific class
        
        Args:
            mask: Binary mask (H, W) where True/1 indicates the class region
            class_id: Class ID (0=background, 1=upper_body, 2=lower_body, 3=full_body)
            min_area: Minimum area to consider a valid region
            
        Returns:
            Dictionary containing various keypoints or None if no valid region
        """
        # Find contours
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if len(contours) == 0:
            return None
        
        # Find the largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        if area < min_area:
            return None
        
        keypoints = {
            "class_id": class_id,
            "class_name": self.class_names.get(class_id, "unknown"),
            "area": float(area)
        }
        
        # 1. Centroid (center of mass)
        M = cv2.moments(largest_contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            keypoints["centroid"] = {"x": cx, "y": cy}
        
        # 2. Bounding box corners
        x, y, w, h = cv2.boundingRect(largest_contour)
        keypoints["bbox"] = {
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h)
        }
        keypoints["corners"] = {
            "top_left": {"x": x, "y": y},
            "top_right": {"x": x + w, "y": y},
            "bottom_left": {"x": x, "y": y + h},
            "bottom_right": {"x": x + w, "y": y + h}
        }
        
        # 3. Extreme points (top, bottom, left, right)
        leftmost = tuple(largest_contour[largest_contour[:, :, 0].argmin()][0])
        rightmost = tuple(largest_contour[largest_contour[:, :, 0].argmax()][0])
        topmost = tuple(largest_contour[largest_contour[:, :, 1].argmin()][0])
        bottommost = tuple(largest_contour[largest_contour[:, :, 1].argmax()][0])
        
        keypoints["extreme_points"] = {
            "top": {"x": int(topmost[0]), "y": int(topmost[1])},
            "bottom": {"x": int(bottommost[0]), "y": int(bottommost[1])},
            "left": {"x": int(leftmost[0]), "y": int(leftmost[1])},
            "right": {"x": int(rightmost[0]), "y": int(rightmost[1])}
        }
        
        # 4. Contour points (simplified - sample every Nth point)
        # Simplify contour using Douglas-Peucker algorithm
        epsilon = 0.02 * cv2.arcLength(largest_contour, True)
        simplified_contour = cv2.approxPolyDP(largest_contour, epsilon, True)
        
        contour_points = []
        for point in simplified_contour:
            contour_points.append({"x": int(point[0][0]), "y": int(point[0][1])})
        keypoints["contour_points"] = contour_points
        keypoints["num_contour_points"] = len(contour_points)
        
        # 5. Additional features
        # Aspect ratio
        aspect_ratio = float(w) / h if h > 0 else 0
        keypoints["aspect_ratio"] = aspect_ratio
        
        # Extent (ratio of contour area to bounding box area)
        rect_area = w * h
        extent = float(area) / rect_area if rect_area > 0 else 0
        keypoints["extent"] = extent
        
        return keypoints
    
    def extract_all_keypoints(self, segmentation_mask: np.ndarray, 
                            exclude_background: bool = True) -> Dict:
        """
        Extract keypoints for all classes in the segmentation mask
        
        Args:
            segmentation_mask: Segmentation mask (H, W) with class IDs
            exclude_background: Whether to exclude background (class 0)
            
        Returns:
            Dictionary with keypoints for each class
        """
        all_keypoints = {
            "image_shape": {
                "height": int(segmentation_mask.shape[0]),
                "width": int(segmentation_mask.shape[1])
            },
            "classes": {}
        }
        
        unique_classes = np.unique(segmentation_mask)
        
        for class_id in unique_classes:
            if exclude_background and class_id == 0:
                continue
            
            # Create binary mask for this class
            binary_mask = (segmentation_mask == class_id)
            
            keypoints = self.extract_keypoints(binary_mask, int(class_id))
            
            if keypoints is not None:
                class_name = self.class_names.get(int(class_id), f"class_{class_id}")
                all_keypoints["classes"][class_name] = keypoints
        
        return all_keypoints
    
    def visualize_keypoints(self, image: np.ndarray, keypoints_dict: Dict, 
                          class_colors: Optional[Dict] = None) -> np.ndarray:
        """
        Visualize keypoints on the image
        
        Args:
            image: Original image (H, W, 3)
            keypoints_dict: Dictionary from extract_all_keypoints
            class_colors: Optional dict mapping class names to BGR colors
            
        Returns:
            Image with keypoints drawn
        """
        if class_colors is None:
            class_colors = {
                "upper_body": (0, 0, 255),      # Red
                "lower_body": (0, 255, 0),       # Green
                "full_body": (255, 255, 0),     # Cyan
                "background": (128, 128, 128)    # Gray
            }
        
        vis_image = image.copy()
        
        for class_name, keypoints in keypoints_dict["classes"].items():
            color = class_colors.get(class_name, (255, 255, 255))
            
            # Draw centroid
            if "centroid" in keypoints:
                cv2.circle(vis_image, 
                          (keypoints["centroid"]["x"], keypoints["centroid"]["y"]),
                          5, color, -1)
                cv2.circle(vis_image,
                          (keypoints["centroid"]["x"], keypoints["centroid"]["y"]),
                          10, color, 2)
            
            # Draw bounding box
            if "bbox" in keypoints:
                bbox = keypoints["bbox"]
                cv2.rectangle(vis_image,
                            (bbox["x"], bbox["y"]),
                            (bbox["x"] + bbox["width"], bbox["y"] + bbox["height"]),
                            color, 2)
            
            # Draw extreme points
            if "extreme_points" in keypoints:
                ep = keypoints["extreme_points"]
                cv2.circle(vis_image, (ep["top"]["x"], ep["top"]["y"]), 4, color, -1)
                cv2.circle(vis_image, (ep["bottom"]["x"], ep["bottom"]["y"]), 4, color, -1)
                cv2.circle(vis_image, (ep["left"]["x"], ep["left"]["y"]), 4, color, -1)
                cv2.circle(vis_image, (ep["right"]["x"], ep["right"]["y"]), 4, color, -1)
            
            # Draw contour
            if "contour_points" in keypoints and len(keypoints["contour_points"]) > 2:
                points = np.array([[p["x"], p["y"]] for p in keypoints["contour_points"]], 
                                dtype=np.int32)
                cv2.polylines(vis_image, [points], True, color, 2)
            
            # Draw class label
            if "centroid" in keypoints:
                label = f"{class_name}"
                cv2.putText(vis_image, label,
                          (keypoints["centroid"]["x"] + 10, keypoints["centroid"]["y"] - 10),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return vis_image

