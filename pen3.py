# -*- coding: utf-8 -*-
# RealSense: centroid of a purple object (color+depth) + LIVE TRACKBARS
# Requires: pyrealsense2, numpy, opencv-python, scipy

import pyrealsense2 as rs
import numpy as np
import cv2
from time import perf_counter
from scipy.spatial.transform import Rotation as R

# ---------- Trackbar helpers ----------
WIN_NAME = 'Purple Centroid (q=quit, r=reset)'
def _noop(x): pass

DEFAULTS = {
    'H_low': 120,      # matches your prior 125..175 purple span
    'H_high': 175,
    'S_min': 60,
    'V_min': 50,
    'Near_cm': 1,      # 1 cm
    'Far_cm': 150,     # 150 cm
    'MinArea': 500,    # px
    'Kernel': 5,       # odd
}

def _ensure_odd(k: int) -> int:
    if k < 1: k = 1
    if k % 2 == 0: k += 1
    return k

def _create_trackbars():
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.createTrackbar('H_low',   WIN_NAME, DEFAULTS['H_low'],   179, _noop)
    cv2.createTrackbar('H_high',  WIN_NAME, DEFAULTS['H_high'],  179, _noop)
    cv2.createTrackbar('S_min',   WIN_NAME, DEFAULTS['S_min'],   255, _noop)
    cv2.createTrackbar('V_min',   WIN_NAME, DEFAULTS['V_min'],   255, _noop)
    cv2.createTrackbar('Near_cm', WIN_NAME, DEFAULTS['Near_cm'], 300, _noop)
    cv2.createTrackbar('Far_cm',  WIN_NAME, DEFAULTS['Far_cm'],  300, _noop)
    cv2.createTrackbar('MinArea', WIN_NAME, DEFAULTS['MinArea'], 20000, _noop)
    cv2.createTrackbar('Kernel',  WIN_NAME, DEFAULTS['Kernel'],  31, _noop)

def _read_trackbars(depth_scale):
    h_lo  = cv2.getTrackbarPos('H_low',   WIN_NAME)
    h_hi  = cv2.getTrackbarPos('H_high',  WIN_NAME)
    s_min = cv2.getTrackbarPos('S_min',   WIN_NAME)
    v_min = cv2.getTrackbarPos('V_min',   WIN_NAME)
    n_cm  = cv2.getTrackbarPos('Near_cm', WIN_NAME)
    f_cm  = cv2.getTrackbarPos('Far_cm',  WIN_NAME)
    area  = cv2.getTrackbarPos('MinArea', WIN_NAME)
    k     = _ensure_odd(cv2.getTrackbarPos('Kernel', WIN_NAME))

    if h_hi < h_lo: h_hi = h_lo
    if f_cm <= n_cm: f_cm = n_cm + 1
    near_units = max(1, int((n_cm / 100.0) / depth_scale))
    far_units  = max(near_units + 1, int((f_cm / 100.0) / depth_scale))

    return (h_lo, h_hi, s_min, v_min, near_units, far_units, max(10, area), k)

def _reset_trackbars():
    for k, v in DEFAULTS.items():
        cv2.setTrackbarPos(k, WIN_NAME, v)

def main(duration_s: float = 50.0):
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    profile = pipeline.start(config)

    # Depth scale and aligner
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()  # meters per depth unit
    print("Depth scale:", depth_scale)
    align = rs.align(rs.stream.color)

    # Trackbars
    _create_trackbars()

    Coordinates = []
    try:
        deadline = perf_counter() + duration_s
        while perf_counter() < deadline:
            frames = pipeline.wait_for_frames()
            aligned = align.process(frames)
            depth_f = aligned.get_depth_frame()
            color_f = aligned.get_color_frame()
            if not depth_f or not color_f:
                continue

            depth_np = np.asanyarray(depth_f.get_data())
            color_np = np.asanyarray(color_f.get_data())
            vis = color_np.copy()

            # --- Read live UI values ---
            H_LO, H_HI, S_MIN, V_MIN, near_units, far_units, min_area_px, ksize = _read_trackbars(depth_scale)

            # ---- Color mask (single HSV span; your previous 125..175) ----
            hsv = cv2.cvtColor(color_np, cv2.COLOR_BGR2HSV)
            lower = np.array([H_LO, S_MIN, V_MIN], dtype=np.uint8)
            upper = np.array([H_HI, 255, 255], dtype=np.uint8)
            mask_color = cv2.inRange(hsv, lower, upper)
            mask_color = cv2.medianBlur(mask_color, 5)

            # ---- Depth mask ----
            mask_depth = cv2.inRange(depth_np, near_units, far_units)

            # ---- Combine ----
            mask = cv2.bitwise_and(mask_color, mask_depth)

            kernel = np.ones((ksize, ksize), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

            # ---- Largest blob & centroid ----
            cnts_info = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnts = cnts_info[0] if len(cnts_info) == 2 else cnts_info[1]
            if cnts:
                c = max(cnts, key=cv2.contourArea)
                area = cv2.contourArea(c)
                if area > min_area_px:
                    M = cv2.moments(c)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])

                        x, y, w, h = cv2.boundingRect(c)
                        cv2.drawContours(vis, [c], -1, (0, 255, 0), 2)
                        cv2.rectangle(vis, (x, y), (x+w, y+h), (255, 255, 0), 2)
                        cv2.circle(vis, (cx, cy), 6, (0, 0, 255), -1)

                        z_m = depth_f.get_distance(cx, cy)
                        intr = color_f.profile.as_video_stream_profile().intrinsics
                        X, Y, Z = rs.rs2_deproject_pixel_to_point(intr, [cx, cy], z_m)
                        Coordinates.append((X, Y, Z))

                        cv2.putText(vis, f"Centroid px: ({cx},{cy})",
                                    (cx + 10, cy - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                        cv2.putText(vis, f"Pose m: ({X:.2f}, {Y:.2f}, {Z:.2f})",
                                    (cx + 10, cy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            # ---- Visuals ----
            depth_vis = cv2.applyColorMap(cv2.convertScaleAbs(depth_np, alpha=0.03), cv2.COLORMAP_JET)
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            stacked = np.hstack((vis, depth_vis, mask_bgr))

        

            cv2.imshow(WIN_NAME, stacked)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('r'):
                _reset_trackbars()

    finally:
        cv2.destroyAllWindows()
        pipeline.stop()

    return Coordinates[0] if Coordinates else None

if __name__ == "__main__":
    main(50.0)

# ---------- Calibration (tiny fix: return Rot, t) ----------


