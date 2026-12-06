import pyrealsense2 as rs
import numpy as np

pipe = rs.pipeline()

cfg = rs.config()
cfg.enable_stream(
    rs.stream.depth,
    640, 480,
    rs.format.z16,
    30
)

profile = pipe.start(cfg)

sensor = profile.get_device().first_depth_sensor()
scale = sensor.get_depth_scale()

print("Depth scale:", scale)

try:
    while True:
        frames = pipe.wait_for_frames()
        frame = frames.get_depth_frame()

        depth = np.asanyarray(frame.get_data())

        h, w = depth.shape

        # center pixel
        d = frame.get_distance(w // 2, h // 2)

        print(f"\rCenter: {d:.3f} m", end="")

finally:
    pipe.stop()
