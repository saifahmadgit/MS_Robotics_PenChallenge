# -*- coding: utf-8 -*-
# RealSense: centroid of a purple object (color+depth)
# Requires: pyrealsense2, numpy, opencv-python

import pyrealsense2 as rs
import numpy as np
import cv2

from time import perf_counter

from scipy.spatial.transform import Rotation as R

Coordinates = []

def main(duration_s: float = 50.0):
    # ---- RealSense setup ----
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

    # ---- Tunables ----
    # Depth gate (meters): keep objects between near_m and far_m
    near_m, far_m = 0.01, 1.50
    near_units = max(1, int(near_m / depth_scale))
    far_units  = int(far_m / depth_scale)

    # Purple in HSV (OpenCV Hue: 0..179). We cover violet→magenta with two bands.
    # Adjust S/V minimums to reject gray/white areas in low light.
    s_min, v_min = 60, 50
    purple_range_1 = (np.array([125, s_min, v_min]), np.array([150, 255, 255]))  # violet
    purple_range_2 = (np.array([150, s_min, v_min]), np.array([175, 255, 255]))  # magenta tail

    # Minimum blob size (pixels) to accept
    min_area_px = 500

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

            # ---- Color mask for purple ----
            hsv = cv2.cvtColor(color_np, cv2.COLOR_BGR2HSV)
            mask1 = cv2.inRange(hsv, *purple_range_1)
            mask2 = cv2.inRange(hsv, *purple_range_2)
            mask_purple = cv2.bitwise_or(mask1, mask2)

            # Optional cleanup on color mask
            mask_purple = cv2.medianBlur(mask_purple, 5)

            # ---- Depth mask (within gate and valid) ----
            mask_depth = cv2.inRange(depth_np, near_units, far_units)

            # ---- Combine: must be purple AND in depth band ----
            mask = cv2.bitwise_and(mask_purple, mask_depth)

            # Morph to remove speckles and fill small gaps
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

            # ---- Find largest purple blob ----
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

                        # Draw contour, centroid, bbox
                        x, y, w, h = cv2.boundingRect(c)
                        cv2.drawContours(vis, [c], -1, (0, 255, 0), 2)
                        cv2.rectangle(vis, (x, y), (x+w, y+h), (255, 255, 0), 2)
                        cv2.circle(vis, (cx, cy), 6, (0, 0, 255), -1)

                        # 3D position at centroid (meters) in camera frame
                        z_m = depth_f.get_distance(cx, cy)
                        intr = color_f.profile.as_video_stream_profile().intrinsics
                        X, Y, Z = rs.rs2_deproject_pixel_to_point(intr, [cx, cy], z_m)
                        
                        Coordinates.append((X,Y,Z))


                        cv2.putText(vis, f"Centroid px: ({cx},{cy})",
                                    (cx + 10, cy - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                        cv2.putText(vis, f"Pose m: ({X:.2f}, {Y:.2f}, {Z:.2f})",
                                    (cx + 10, cy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            # ---- Visuals ----
            depth_vis = cv2.applyColorMap(cv2.convertScaleAbs(depth_np, alpha=0.03), cv2.COLORMAP_JET)
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            stacked = np.hstack((vis, depth_vis, mask_bgr))  # color|depth|mask

            cv2.namedWindow('Purple Centroid (q to quit)', cv2.WINDOW_NORMAL)
            cv2.imshow('Purple Centroid (q to quit)', stacked)
            #print(X, Y, Z)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break

    

    finally:
        cv2.destroyAllWindows()
        pipeline.stop()

    return Coordinates[0]        

if __name__ == "__main__":
    main(3.0)


from scipy.spatial.transform import Rotation as R


class callibration:

    def __init__ (self, P, Q):
        self.P = P
        self.Q = Q

    def callibrate(self):

        Q_centroid =  np.mean(self.Q, axis = 0)
        P_centroid = np.mean(self.P, axis =0)

        Q_hat = self.Q - Q_centroid
        P_hat = self.P - P_centroid

        

        Rot, rssd, sens = R.align_vectors(Q_hat, P_hat, return_sensitivity=True)

        self.t = self.Q - Rot.apply(self.P)

       
        return R, self.t

    

      

