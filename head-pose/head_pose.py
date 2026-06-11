import depthai as dai
import numpy as np
import cv2
from depthai_nodes.node import ParsingNeuralNetwork

# 3D model points of a generic face
MODEL_POINTS = np.array([
    ( 0.0,    0.0,    0.0  ),   # Nose tip
    (-30.0, -30.0,  -30.0 ),   # Right eye
    ( 30.0, -30.0,  -30.0 ),   # Left eye
    (-25.0,  25.0,  -25.0 ),   # Right mouth
    ( 25.0,  25.0,  -25.0 ),   # Left mouth
    ( 0.0,   50.0,  -30.0 ),   # Chin
], dtype=np.float64)

def get_head_pose(keypoints, w, h):
    re   = (keypoints[0].x * w, keypoints[0].y * h)
    le   = (keypoints[1].x * w, keypoints[1].y * h)
    nos  = (keypoints[2].x * w, keypoints[2].y * h)
    rm   = (keypoints[3].x * w, keypoints[3].y * h)
    lm   = (keypoints[4].x * w, keypoints[4].y * h)
    chin = ((rm[0]+lm[0])/2, (rm[1]+lm[1])/2 + abs(lm[1]-le[1])*0.5)

    image_points = np.array([nos, re, le, rm, lm, chin], dtype=np.float64)

    focal = w
    cam_matrix = np.array([[focal, 0, w/2],
                            [0, focal, h/2],
                            [0, 0,    1   ]], dtype=np.float64)
    dist_coeffs = np.zeros((4,1), dtype=np.float64)

    try:
        success, rvec, tvec = cv2.solvePnP(
            MODEL_POINTS, image_points, cam_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_SQPNP
        )
    except cv2.error:
        return None
    if not success:
        return None

    rmat, _ = cv2.Rodrigues(rvec)

    # ZYX decomposition from OpenCV camera frame (X=right, Y=down, Z=forward):
    #   arctan2(r21, r22) → rotation around X-axis → PITCH (nodding, + = nose down)
    #   arctan2(-r20, sy) → rotation around Y-axis → YAW  (turning, + = person's right)
    #   arctan2(r10, r00) → rotation around Z-axis → ROLL (tilting, + = clockwise)
    sy = np.sqrt(rmat[0,0]**2 + rmat[1,0]**2)
    singular = sy < 1e-6
    if not singular:
        pitch =  np.degrees(np.arctan2( rmat[2,1], rmat[2,2]))
        yaw   = -np.degrees(np.arctan2(-rmat[2,0], sy))   # negated: + = person turns right
        roll  =  np.degrees(np.arctan2( rmat[1,0], rmat[0,0]))
    else:
        pitch =  np.degrees(np.arctan2(-rmat[1,2], rmat[1,1]))
        yaw   = -np.degrees(np.arctan2(-rmat[2,0], sy))
        roll  =  0.0

    return yaw, pitch, roll

def draw_gaze_arrow(frame, nx, ny, yaw, pitch):
    """Single arrow from the nose tip showing gaze direction in screen space."""
    length = 80.0
    dx = int( np.sin(np.radians(yaw))   * length)
    dy = int(-np.sin(np.radians(pitch)) * length)   # pitch+ = looking down → negate for screen Y
    cv2.arrowedLine(frame, (nx, ny), (nx + dx, ny + dy), (255, 255, 255), 3, tipLength=0.2)

def draw_roll_indicator(frame, cx, cy, roll):
    """Circle with a line pointing 'up', tilting with roll to show head tilt."""
    r = 50
    rr = np.radians(-roll)
    cv2.circle(frame, (cx, cy), r, (150, 150, 150), 1)
    tx = int(cx + r * np.sin(rr))
    ty = int(cy - r * np.cos(rr))
    cv2.line(frame, (cx, cy), (tx, ty), (150, 150, 150), 2)

cv2.namedWindow("Head Pose", cv2.WINDOW_NORMAL)

with dai.Pipeline() as pipeline:
    cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)

    face_nn = pipeline.create(ParsingNeuralNetwork).build(
        cam, dai.NNModelDescription("luxonis/yunet:640x480"))
    face_q = face_nn.out.createOutputQueue()

    preview = cam.requestOutput((640, 480), dai.ImgFrame.Type.BGR888p)
    frame_q = preview.createOutputQueue()

    pipeline.start()
    print("Running — press Q to quit")

    faces = []  # list of (face_box, keypoints) per detection

    while pipeline.isRunning():
        frame_msg = frame_q.tryGet()
        face_msg  = face_q.tryGet()

        if face_msg and hasattr(face_msg, 'detections'):
            faces = [
                (det.rotated_rect, det.keypoints)
                for det in face_msg.detections
                if hasattr(det, 'keypoints') and len(det.keypoints) >= 5
            ]

        if frame_msg:
            frame = frame_msg.getCvFrame()
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            for face_box, keypoints in faces:
                cx = int((1 - face_box.center.x) * w)
                cy = int(face_box.center.y * h)
                bw = int(face_box.size.width  * w)
                bh = int(face_box.size.height * h)
                cv2.rectangle(frame,
                              (cx-bw//2, cy-bh//2),
                              (cx+bw//2, cy+bh//2),
                              (255,255,0), 2)

                result = get_head_pose(keypoints, w, h)
                if result:
                    yaw, pitch, roll = result
                    nx = int((1 - keypoints[2].x) * w)
                    ny = int(keypoints[2].y * h)
                    draw_gaze_arrow(frame, nx, ny, yaw, pitch)
                    draw_roll_indicator(frame, cx, cy, roll)

                for kp in keypoints[:5]:
                    cv2.circle(frame, (int((1-kp.x)*w), int(kp.y*h)), 4, (0,255,255), -1)

            cv2.imshow("Head Pose", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):  # q or Esc
            break

cv2.destroyAllWindows()
