"""
Oak-D Photobooth - Minimal version based on working head_pose.py
Press SPACE to capture, Q to quit.
"""

import depthai as dai
import cv2
import json
import os
from datetime import datetime
from depthai_nodes.node import ParsingNeuralNetwork

# =============================================================================
# CONFIGURATION
# =============================================================================

OUTPUT_DIR = "captures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# SAVE FUNCTION
# =============================================================================

def save_capture(high_res_frame, faces, preview_w, preview_h):
    """Save image and metadata with face bounding boxes."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    
    # Save image
    img_path = os.path.join(OUTPUT_DIR, f"{timestamp}.jpg")
    cv2.imwrite(img_path, high_res_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    
    # High-res dimensions
    h, w = high_res_frame.shape[:2]
    
    # Prepare metadata
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "image_path": img_path,
        "image_resolution": {"width": w, "height": h},
        "faces": []
    }
    
    for det in faces:
        # Extract bbox from ParsingNeuralNetwork detection
        rect = det.rotated_rect
        cx = int(rect.center.x * preview_w)
        cy = int(rect.center.y * preview_h)
        bw = int(rect.size.width * preview_w)
        bh = int(rect.size.height * preview_h)
        
        # Convert to high-res coordinates
        x_min = max(0, int((cx - bw // 2) * w / preview_w))
        y_min = max(0, int((cy - bh // 2) * h / preview_h))
        x_max = min(w, int((cx + bw // 2) * w / preview_w))
        y_max = min(h, int((cy + bh // 2) * h / preview_h))
        
        metadata["faces"].append({
            "bbox": [x_min, y_min, x_max, y_max]
        })
    
    # Save metadata
    meta_path = os.path.join(OUTPUT_DIR, f"{timestamp}.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Saved: {img_path}")
    print(f"Metadata: {meta_path}")
    print(f"Detected {len(metadata['faces'])} face(s)")


# =============================================================================
# MAIN - Based on working head_pose.py
# =============================================================================

cv2.namedWindow("Photobooth", cv2.WINDOW_NORMAL)

with dai.Pipeline() as pipeline:
    # Camera - same as head_pose.py
    cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    
    # Face detection - same as head_pose.py
    face_nn = pipeline.create(ParsingNeuralNetwork).build(
        cam, dai.NNModelDescription("luxonis/yunet:640x480"))
    face_q = face_nn.out.createOutputQueue()
    
    # Preview output (640x480 for face detection display)
    preview = cam.requestOutput((640, 480), dai.ImgFrame.Type.BGR888p)
    preview_q = preview.createOutputQueue()
    
    # High-res output (1920x1080 for capture)
    high_res = cam.requestOutput((1920, 1080), dai.ImgFrame.Type.BGR888p)
    high_res_q = high_res.createOutputQueue()
    
    pipeline.start()
    print("Photobooth - Press SPACE to capture, Q to quit")
    print(f"Output: {os.path.abspath(OUTPUT_DIR)}")
    
    faces = []  # Store latest detections
    
    while pipeline.isRunning():
        preview_msg = preview_q.tryGet()
        face_msg = face_q.tryGet()
        
        # Update faces from detections
        if face_msg and hasattr(face_msg, 'detections'):
            faces = [
                det for det in face_msg.detections
                if hasattr(det, 'rotated_rect')
            ]
        
        # Display preview
        if preview_msg:
            frame = preview_msg.getCvFrame()
            h, w = frame.shape[:2]
            
            # Draw bounding boxes
            for det in faces:
                rect = det.rotated_rect
                cx = int(rect.center.x * w)
                cy = int(rect.center.y * h)
                bw = int(rect.size.width * w)
                bh = int(rect.size.height * h)
                cv2.rectangle(frame,
                              (cx - bw // 2, cy - bh // 2),
                              (cx + bw // 2, cy + bh // 2),
                              (0, 255, 0), 2)
            
            cv2.imshow("Photobooth", frame)
        
        # Handle keys
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):  # SPACE - capture
            print("Capturing...")
            high_res_msg = high_res_q.get()
            high_res_frame = high_res_msg.getCvFrame()
            save_capture(high_res_frame, faces, 640, 480)
        elif key in (ord('q'), 27):  # Q or ESC - quit
            print("Exiting...")
            break

cv2.destroyAllWindows()
