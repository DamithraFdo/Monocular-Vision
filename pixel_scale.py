import cv2

# ===============================
# CONFIGURATION
# ===============================
KNOWN_DISTANCE = 50.0   # cm (distance at which reference image was taken)
KNOWN_WIDTH = 8.5       # cm (real-world object width, e.g. credit card)

# Reference pixel width of the object (measured once from reference image)
REF_PIXEL_WIDTH = 120   # <-- update this value after measuring in reference image

def find_object_width(image):
    """
    Detect object and return bounding box width in pixels.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)

    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None

    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)

    return w, (x, y, w, h)

def distance_pixel_scaling(ref_pixel_width, ref_distance, current_pixel_width):
    """
    Distance estimation using direct pixel scaling:
    D = (Ref Distance * Ref Pixel Width) / Current Pixel Width
    """
    return (ref_distance * ref_pixel_width) / current_pixel_width

# ===============================
# MAIN PROGRAM
# ===============================
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    result = find_object_width(frame)

    if result:
        pixel_width, (x, y, w, h) = result

        # Estimate distance
        distance = distance_pixel_scaling(REF_PIXEL_WIDTH, KNOWN_DISTANCE, pixel_width)

        # Draw on frame
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f"PixelScaling Dist: {distance:.2f} cm", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow("Pixel Scaling Depth Estimation", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
