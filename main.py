import cv2
import time
import math

# -----------------------------
# CAMERA SETUP
# -----------------------------

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Could not access camera.")
    exit()


# -----------------------------
# CONFIGURATION
# -----------------------------

MIN_AREA = 500
ALPHA = 0.2
MAX_PATH_LENGTH = 50

kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (5, 5)
)


# -----------------------------
# TRACKING VARIABLES
# -----------------------------

smoothed_x = None
smoothed_y = None

previous_x = None
previous_y = None

previous_time = None

path = []


# -----------------------------
# MAIN LOOP
# -----------------------------

while True:

    success, frame = camera.read()

    if not success:
        print("Could not read camera frame.")
        break

    current_time = time.perf_counter()

    # -------------------------
    # 1. COLOUR DETECTION
    # -------------------------

    hsv = cv2.cvtColor(
        frame, cv2.COLOR_BGR2HSV
    )

    lower_red1 = (0, 100, 100)
    upper_red1 = (10, 255, 255)

    lower_red2 = (170, 100, 100)
    upper_red2 = (179, 255, 255)

    mask1 = cv2.inRange(
        hsv, lower_red1, upper_red1
    )

    mask2 = cv2.inRange(
        hsv, lower_red2, upper_red2
    )

    mask = cv2.bitwise_or(mask1, mask2)

    # -------------------------
    # 2. NOISE REMOVAL
    # -------------------------

    cleaned = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    cleaned = cv2.morphologyEx(
        cleaned, cv2.MORPH_CLOSE, kernel
    )

    # -------------------------
    # 3. CONTOUR DETECTION
    # -------------------------

    contours, hierarchy = cv2.findContours(
        cleaned,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    valid_contours = [
        c for c in contours
        if cv2.contourArea(c) >= MIN_AREA
    ]

    result = frame.copy()

    height, width = frame.shape[:2]

    image_cx = width // 2
    image_cy = height // 2

    # Draw image centre
    cv2.drawMarker(
        result,
        (image_cx, image_cy),
        (255, 255, 0),
        cv2.MARKER_CROSS,
        20,
        2
    )

    # -------------------------
    # 4. OBJECT DETECTION
    # -------------------------

    if valid_contours:

        contour = max(
            valid_contours,
            key=cv2.contourArea
        )

        x, y, w, h = cv2.boundingRect(contour)

        M = cv2.moments(contour)

        if M["m00"] != 0:

            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            # ---------------------
            # 5. POSITION SMOOTHING
            # ---------------------

            if smoothed_x is None:

                smoothed_x = float(cx)
                smoothed_y = float(cy)

            else:

                smoothed_x = (
                    ALPHA * cx
                    + (1 - ALPHA) * smoothed_x
                )

                smoothed_y = (
                    ALPHA * cy
                    + (1 - ALPHA) * smoothed_y
                )

            sx = int(smoothed_x)
            sy = int(smoothed_y)

            # ---------------------
            # 6. MOTION ESTIMATION
            # ---------------------

            speed = 0.0

            if previous_time is not None:

                dt = current_time - previous_time

                if dt > 0:

                    dx = smoothed_x - previous_x
                    dy = smoothed_y - previous_y

                    distance = math.sqrt(
                        dx**2 + dy**2
                    )

                    speed = distance / dt

            # Save current position and time
            previous_x = smoothed_x
            previous_y = smoothed_y
            previous_time = current_time

            # ---------------------
            # 7. TRAJECTORY TRACKING
            # ---------------------

            path.append((sx, sy))

            path = path[-MAX_PATH_LENGTH:]

            for i in range(1, len(path)):

                cv2.line(
                    result,
                    path[i - 1],
                    path[i],
                    (255, 0, 255),
                    2
                )

            # ---------------------
            # 8. POSITION ERRORS
            # ---------------------

            error_x = sx - image_cx
            error_y = sy - image_cy

            # ---------------------
            # 9. DISPLAY RESULTS
            # ---------------------

            cv2.rectangle(
                result,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            # Raw centroid
            cv2.circle(
                result,
                (cx, cy),
                4,
                (255, 0, 0),
                -1
            )

            # Smoothed centroid
            cv2.circle(
                result,
                (sx, sy),
                6,
                (0, 255, 255),
                -1
            )

            cv2.putText(
                result,
                f"Position: ({sx}, {sy})",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                result,
                f"Error: ({error_x}, {error_y})",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                result,
                f"Speed: {speed:.1f} pixels/sec",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    else:

        # -------------------------
        # 10. OBJECT DISAPPEARED
        # -------------------------

        smoothed_x = None
        smoothed_y = None

        previous_x = None
        previous_y = None

        previous_time = None

        path.clear()

        cv2.putText(
            result,
            "No red object detected",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    # -----------------------------
    # DISPLAY WINDOWS
    # -----------------------------

    cv2.imshow("Original Camera", frame)
    cv2.imshow("Red Detection Mask", cleaned)
    cv2.imshow("Robot Vision Analyzer", result)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# -----------------------------
# RELEASE RESOURCES
# -----------------------------

camera.release()
cv2.destroyAllWindows()

print("Robot Vision Analyzer stopped.")