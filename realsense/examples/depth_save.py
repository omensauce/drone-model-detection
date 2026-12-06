import pyrealsense2 as rs
import numpy as np
import cv2

pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

pipe.start(cfg)

for _ in range(30):
    frames = pipe.wait_for_frames()

depth_frame = frames.get_depth_frame()
depth = np.asanyarray(depth_frame.get_data())

vis = cv2.applyColorMap(
    cv2.convertScaleAbs(depth, alpha=0.03),
    cv2.COLORMAP_JET
)

cv2.imwrite("depth.png", vis)
pipe.stop()

print("Saved depth.png")
