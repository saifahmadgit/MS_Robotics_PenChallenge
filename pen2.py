import pyrealsense2 as rs
import numpy as np
import cv2 as cv

pipeline = rs.pipeline()
config = rs.config()

## configuring the device and some setup for fps and all
pipeline_wrapper = rs.pipeline_wrapper(pipeline)
pipeline_profile = config.resolve(pipeline_wrapper)
device = pipeline_profile.get_device()
device_product_line = str(device.get_info(rs.camera_info.product_line))
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
#config.enable_record_to_file("testRecord.bag")

## start getting the camera in action
profile = pipeline.start(config)

## getting depth from the realsense camera
depth = profile.get_device().first_depth_sensor()
depth_scale = depth.get_depth_scale()
print("Depth Scale is: " , depth_scale)

### clipping the distance 

clipping_distance_in_meters = 1 #1 meter
clipping_distance = clipping_distance_in_meters / depth_scale


### aligning depth to rgb

align_to = rs.stream.color
align = rs.align(align_to)

## range for purple colors

lower_purple = np.array([125, 60, 50])
upper_purple = np.array([175, 255, 255])


try:

    while True:

        frames = pipeline.wait_for_frames()

        aligned_frames = align.process(frames) ## contains 3d rgb data and the 2d depth data syncronised
        aligned_depth_frame = aligned_frames.get_depth_frame() 
        color_frame = aligned_frames.get_color_frame()

        depth_image = np.asanyarray(aligned_depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        vis = depth_image.copy()

        ## setting colors to pixels greater than clipping distance to grey
        grey_color = 153
        depth_image_3d = np.dstack((depth_image,depth_image,depth_image)) #depth image is 1 channel, color is 3 channels
        bg_removed = np.where((depth_image_3d > clipping_distance) | (depth_image_3d <= 0), grey_color, color_image)

        
        frame_hsv = cv.cvtColor(bg_removed, cv.COLOR_BGR2HSV)   # convert rgb to hsv for open CV

        mask = cv.inRange(frame_hsv, lower_purple, upper_purple)

        mask = cv.medianBlur(mask, 5)

        res = cv.bitwise_and(bg_removed,bg_removed, mask= mask)

        contours,hierarchy = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)


        if contours:

            M = cv.moments(contours)
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])      
           

        cv.imshow('mask',mask)
        


    
        key = cv.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

finally:
    cv.destroyAllWindows()
    pipeline.stop()

if __name__ == "__main__":
    main()