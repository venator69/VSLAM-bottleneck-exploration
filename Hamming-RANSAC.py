import cv2 as cv
import time
import numpy as np


def ORB_camera_PnP():
    cap = cv.VideoCapture(0)

    orb = cv.ORB_create(nfeatures=1000)

    # --- FLANN parameters for ORB ---
    FLANN_INDEX_LSH = 6
    index_params = dict(
        algorithm=FLANN_INDEX_LSH,
        table_number=6,
        key_size=12,
        multi_probe_level=1
    )
    search_params = dict(checks=50)
    flann = cv.FlannBasedMatcher(index_params, search_params)

    # --- Camera intrinsics ---
    fx, fy = 800, 800
    cx, cy = 320, 240
    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0,  0,  1]
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))

    # --- Trajectory canvas ---
    traj = np.zeros((600, 600, 3), dtype=np.uint8)

    prev_kp = None
    prev_desc = None
    prev_gray = None
    prev_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        kp, desc = orb.detectAndCompute(gray, None)
        output = frame.copy()

        if prev_desc is not None and desc is not None and len(desc) > 10:
            desc = np.uint8(desc)
            prev_desc = np.uint8(prev_desc)

            matches = flann.knnMatch(prev_desc, desc, k=2)

            # --- Lowe ratio test (SAFE) ---
            good_matches = []
            for pair in matches:
                if len(pair) < 2:
                    continue
                m, n = pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

            if len(good_matches) > 8:
                pts_prev = np.float32(
                    [prev_kp[m.queryIdx].pt for m in good_matches]
                )
                pts_curr = np.float32(
                    [kp[m.trainIdx].pt for m in good_matches]
                )

                # --- Fake 3D points (monocular toy depth) ---
                Z = 1.0
                points_3d = []
                for u, v in pts_prev:
                    X = (u - cx) * Z / fx
                    Y = (v - cy) * Z / fy
                    points_3d.append([X, Y, Z])

                points_3d = np.array(points_3d, dtype=np.float64)
                points_2d = pts_curr.astype(np.float64)

                # --- PnP ---
                success, rvec, tvec, inliers = cv.solvePnPRansac(
                    points_3d,
                    points_2d,
                    K,
                    dist_coeffs,
                    reprojectionError=8.0,
                    confidence=0.99,
                    flags=cv.SOLVEPNP_ITERATIVE
                )

                if success:
                    # ---- Draw camera axes ----
                    axis = np.float32([
                        [0, 0, 0],
                        [0.1, 0, 0],
                        [0, 0.1, 0],
                        [0, 0, 0.1]
                    ])

                    imgpts, _ = cv.projectPoints(
                        axis, rvec, tvec, K, dist_coeffs
                    )

                    o = tuple(imgpts[0].ravel().astype(int))
                    x = tuple(imgpts[1].ravel().astype(int))
                    y = tuple(imgpts[2].ravel().astype(int))
                    z = tuple(imgpts[3].ravel().astype(int))

                    cv.line(output, o, x, (0, 0, 255), 3)
                    cv.line(output, o, y, (0, 255, 0), 3)
                    cv.line(output, o, z, (255, 0, 0), 3)

                    # ---- Plot trajectory (X–Z) ----
                    scale = 50
                    tx = int(tvec[0] * scale + 300)
                    tz = int(tvec[2] * scale + 300)

                    if 0 <= tx < 600 and 0 <= tz < 600:
                        cv.circle(traj, (tx, tz), 2, (0, 255, 0), -1)

        # --- FPS ---
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time

        cv.putText(
            output, f"FPS: {int(fps)}",
            (20, 40),
            cv.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv.imshow("Camera View (PnP Pose)", output)
        cv.imshow("Camera Trajectory (X-Z)", traj)

        prev_kp = kp
        prev_desc = desc
        prev_gray = gray

        if cv.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    ORB_camera_PnP()
