#!/usr/bin/env python3

import argparse
import time
import cv2
import numpy as np
import pyrealsense2 as rs


# ------------------------------------------------------------
# Arguments
# ------------------------------------------------------------

parser = argparse.ArgumentParser()

parser.add_argument(
    "--marker-size",
    type=float,
    default=0.20,
    help="Physical ArUco black-square side length in metres"
)

parser.add_argument(
    "--display",
    action="store_true",
    help="Open an OpenCV preview window"
)

parser.add_argument(
    "--save",
    default="aruco_latest.jpg",
    help="Continuously update this annotated image"
)

parser.add_argument(
    "--high-depth",
    action="store_true",
    help="Try 1280x720 depth instead of 848x480"
)

args = parser.parse_args()


# ------------------------------------------------------------
# ArUco setup
# ------------------------------------------------------------

aruco = cv2.aruco

dictionary = aruco.getPredefinedDictionary(
    aruco.DICT_6X6_250
)

parameters = aruco.DetectorParameters()

# Subpixel corner refinement matters for pose estimation
if hasattr(aruco, "CORNER_REFINE_SUBPIX"):
    parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX


# Support both modern and older OpenCV
if hasattr(aruco, "ArucoDetector"):
    detector = aruco.ArucoDetector(dictionary, parameters)

    def detect_markers(image):
        return detector.detectMarkers(image)
else:
    def detect_markers(image):
        return aruco.detectMarkers(
            image,
            dictionary,
            parameters=parameters
        )


# ------------------------------------------------------------
# RealSense startup
# ------------------------------------------------------------

COLOR_W = 1280
COLOR_H = 720
FPS = 30

if args.high_depth:
    requested_depth_modes = [
        (1280, 720),
        (848, 480),
        (640, 480)
    ]
else:
    requested_depth_modes = [
        (848, 480),
        (1280, 720),
        (640, 480)
    ]


def start_camera():
    """
    Try sensible depth modes in order.
    Keep RGB at 1280x720.
    """

    last_error = None

    for dw, dh in requested_depth_modes:

        pipeline = rs.pipeline()
        config = rs.config()

        config.enable_stream(
            rs.stream.color,
            COLOR_W,
            COLOR_H,
            rs.format.bgr8,
            FPS
        )

        config.enable_stream(
            rs.stream.depth,
            dw,
            dh,
            rs.format.z16,
            FPS
        )

        try:
            profile = pipeline.start(config)

            print(
                f"Started:"
                f" RGB {COLOR_W}x{COLOR_H}@{FPS},"
                f" depth {dw}x{dh}@{FPS}"
            )

            return pipeline, profile

        except RuntimeError as e:
            last_error = e
            print(
                f"Depth mode {dw}x{dh}@{FPS} unavailable,"
                " trying next..."
            )

    raise RuntimeError(
        f"Could not start RealSense: {last_error}"
    )


pipeline, profile = start_camera()


# ------------------------------------------------------------
# Calibration data
# ------------------------------------------------------------

color_profile = (
    profile
    .get_stream(rs.stream.color)
    .as_video_stream_profile()
)

intr = color_profile.get_intrinsics()


K = np.array([
    [intr.fx, 0.0,     intr.ppx],
    [0.0,     intr.fy, intr.ppy],
    [0.0,     0.0,     1.0]
], dtype=np.float64)


dist_coeffs = np.array(
    intr.coeffs,
    dtype=np.float64
)


print("\nRGB intrinsics:")
print(K)

print("Distortion model:", intr.model)
print("Distortion coefficients:", dist_coeffs)


depth_sensor = (
    profile
    .get_device()
    .first_depth_sensor()
)

depth_scale = depth_sensor.get_depth_scale()

print("Depth scale:", depth_scale)


# Align depth image onto RGB coordinates
align = rs.align(rs.stream.color)


# ------------------------------------------------------------
# Marker geometry
#
# OpenCV's ArUco order:
#
#    0 -------- 1
#    |          |
#    |          |
#    3 -------- 2
#
# Marker coordinate system is centered on marker.
# ------------------------------------------------------------

s = args.marker_size

object_points = np.array([
    [-s / 2,  s / 2, 0.0],
    [ s / 2,  s / 2, 0.0],
    [ s / 2, -s / 2, 0.0],
    [-s / 2, -s / 2, 0.0]
], dtype=np.float32)


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def marker_depth(depth_image, corners):
    """
    Median depth from an inner polygon of the detected marker.

    Using the whole marker rather than one center pixel is much
    more robust to depth holes and individual bad pixels.
    """

    pts = corners.reshape(4, 2)

    center = pts.mean(axis=0)

    # Use central ~60% of marker so we do not mix background
    inner = center + 0.60 * (pts - center)

    inner = np.round(inner).astype(np.int32)

    mask = np.zeros(
        depth_image.shape,
        dtype=np.uint8
    )

    cv2.fillConvexPoly(
        mask,
        inner,
        255
    )

    values = depth_image[mask > 0]

    # Zero = invalid RealSense depth
    values = values[values > 0]

    if values.size < 10:
        return np.nan

    return np.median(values) * depth_scale


def reprojection_error(rvec, tvec, corners):

    projected, _ = cv2.projectPoints(
        object_points,
        rvec,
        tvec,
        K,
        dist_coeffs
    )

    projected = projected.reshape(4, 2)
    observed = corners.reshape(4, 2)

    error = np.linalg.norm(
        projected - observed,
        axis=1
    )

    return float(np.mean(error))


def camera_to_body_front(tvec):
    """
    Assumption:

      Front camera optical axis -> drone forward
      Image right               -> drone right
      Image down                -> drone down

    OpenCV camera coordinates:

      X = image right
      Y = image down
      Z = camera forward

    Drone FRD:

      X = forward
      Y = right
      Z = down
    """

    x_cam, y_cam, z_cam = tvec.reshape(3)

    return np.array([
        z_cam,   # forward
        x_cam,   # right
        y_cam    # down
    ])


# ------------------------------------------------------------
# Main loop
# ------------------------------------------------------------

last_save = 0
frame_number = 0

try:

    # Give auto-exposure some frames to stabilize
    print("\nWarming camera up...")

    for _ in range(30):
        pipeline.wait_for_frames()

    print("Running.\n")

    while True:

        frames = pipeline.wait_for_frames()

        aligned = align.process(frames)

        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()

        if not color_frame or not depth_frame:
            continue

        color = np.asanyarray(
            color_frame.get_data()
        )

        depth = np.asanyarray(
            depth_frame.get_data()
        )

        output = color.copy()

        # Grayscale is cheaper and sufficient for ArUco
        gray = cv2.cvtColor(
            color,
            cv2.COLOR_BGR2GRAY
        )

        corners_list, ids, rejected = detect_markers(gray)


        if ids is not None:

            aruco.drawDetectedMarkers(
                output,
                corners_list,
                ids
            )

            for corners, marker_id in zip(
                corners_list,
                ids.flatten()
            ):

                corners = corners.astype(np.float32)

                # Square-specific pose solver.
                # Very appropriate for ArUco.
                success, rvec, tvec = cv2.solvePnP(
                    object_points,
                    corners,
                    K,
                    dist_coeffs,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE
                )

                if not success:
                    continue


                # ------------------------------
                # Depth measurement
                # ------------------------------

                z_depth = marker_depth(
                    depth,
                    corners
                )


                # ------------------------------
                # Pose quality
                # ------------------------------

                reproj = reprojection_error(
                    rvec,
                    tvec,
                    corners
                )


                x_cam, y_cam, z_pnp = (
                    tvec.reshape(3)
                )


                body = camera_to_body_front(
                    tvec
                )

                forward, right, down = body


                # ------------------------------
                # Difference between independent
                # Z estimates
                # ------------------------------

                if np.isfinite(z_depth):
                    dz = z_depth - z_pnp
                else:
                    dz = np.nan


                # ------------------------------
                # Draw 3-D axes
                # ------------------------------

                cv2.drawFrameAxes(
                    output,
                    K,
                    dist_coeffs,
                    rvec,
                    tvec,
                    args.marker_size * 0.6,
                    3
                )


                # Marker center
                center = corners.reshape(
                    4, 2
                ).mean(axis=0)

                cx, cy = np.round(
                    center
                ).astype(int)


                cv2.circle(
                    output,
                    (cx, cy),
                    6,
                    (255, 255, 255),
                    -1
                )


                # ------------------------------
                # Overlay
                # ------------------------------

                lines = [
                    f"ID {marker_id}",
                    (
                        f"cam XYZ "
                        f"{x_cam:+.3f} "
                        f"{y_cam:+.3f} "
                        f"{z_pnp:+.3f} m"
                    ),
                    (
                        f"body F/R/D "
                        f"{forward:+.3f} "
                        f"{right:+.3f} "
                        f"{down:+.3f} m"
                    ),
                    (
                        f"PnP Z {z_pnp:.3f} m"
                    ),
                    (
                        f"depth {z_depth:.3f} m"
                        if np.isfinite(z_depth)
                        else "depth INVALID"
                    ),
                    (
                        f"dZ {dz:+.3f} m"
                        if np.isfinite(dz)
                        else "dZ ---"
                    ),
                    (
                        f"reproj {reproj:.2f} px"
                    )
                ]


                tx = max(
                    10,
                    min(cx + 20, COLOR_W - 460)
                )

                ty = max(
                    30,
                    min(cy, COLOR_H - 150)
                )


                for j, line in enumerate(lines):

                    cv2.putText(
                        output,
                        line,
                        (tx, ty + j * 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA
                    )


                # ------------------------------
                # Terminal output
                # ------------------------------

                if frame_number % 10 == 0:

                    depth_text = (
                        f"{z_depth:6.3f}"
                        if np.isfinite(z_depth)
                        else "  --- "
                    )

                    dz_text = (
                        f"{dz:+6.3f}"
                        if np.isfinite(dz)
                        else "  --- "
                    )

                    print(
                        f"ID={marker_id:3d} | "
                        f"F={forward:+6.3f} "
                        f"R={right:+6.3f} "
                        f"D={down:+6.3f} m | "
                        f"PnP={z_pnp:6.3f} "
                        f"Depth={depth_text} "
                        f"dZ={dz_text} | "
                        f"err={reproj:4.2f}px"
                    )


        # ------------------------------------------------
        # Continuously save latest annotated frame.
        # Useful over SSH/mosh.
        # ------------------------------------------------

        now = time.monotonic()

        if now - last_save >= 1.0:

            cv2.imwrite(
                args.save,
                output,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    92
                ]
            )

            last_save = now


        # ------------------------------------------------
        # Optional GUI
        # ------------------------------------------------

        if args.display:

            # Keep full high resolution.
            cv2.imshow(
                "RealSense front ArUco",
                output
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                break


        frame_number += 1


except KeyboardInterrupt:
    pass


finally:
    pipeline.stop()

    if args.display:
        cv2.destroyAllWindows()
