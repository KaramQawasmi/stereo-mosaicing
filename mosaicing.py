import cv2
import numpy as np
from PIL import Image
import os
import shutil

def get_pairwise_alignment(prev_frame, curr_frame):
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
    h, w = prev_gray.shape

    # 1. Detect Features
    p0 = cv2.goodFeaturesToTrack(prev_gray, mask=None, maxCorners=500,
                                 qualityLevel=0.01, minDistance=30, blockSize=7)
    if p0 is None: return np.eye(3)

    # 2. LK Optical Flow
    p1, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None, winSize=(21, 21), maxLevel=3)

    # 3. Filter Good Points
    if p1 is None or len(p1) == 0: return np.eye(3)

    status = status.reshape(-1)
    good_new = p1[status == 1].reshape(-1, 2)
    good_old = p0[status == 1].reshape(-1, 2)

    if len(good_new) < 4: return np.eye(3)

    shifts = good_new - good_old

    # --- Constraint: Movement <= 10% of frame size ---
    valid_indices = []
    limit_x = 0.1 * w
    limit_y = 0.1 * h

    for i, (sx, sy) in enumerate(shifts):
        if abs(sx) < limit_x and abs(sy) < limit_y:
            valid_indices.append(i)

    if len(valid_indices) < 4: return np.eye(3)

    valid_shifts = shifts[valid_indices]

    dx = np.median(valid_shifts[:, 0])
    dy = np.median(valid_shifts[:, 1])

    T = np.eye(3)
    T[0, 2] = dx
    T[1, 2] = dy
    return T


def compute_global_transformations(frames):
    num_frames = len(frames)
    global_transforms = [np.eye(3)]
    current_global = np.eye(3)

    for i in range(1, num_frames):
        T = get_pairwise_alignment(frames[i - 1], frames[i])
        current_global = current_global @ T
        global_transforms.append(current_global)

    return global_transforms


def crop_to_content(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Find all non-zero points (pixels that are not black)
    coords = cv2.findNonZero(gray)

    # If the image is completely black, return original
    if coords is None:
        return None

    # Get the bounding rect of those points
    x, y, w, h = cv2.boundingRect(coords)

    # Crop the image to that rect
    return img[y:y + h, x:x + w]


def crop_black_edges(img):
    """
    Scans the image row-by-row to find the content area and crops black borders.
    """
    if img is None: return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Threshold to find non-black pixels (allow for minor compression noise)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

    # Find all non-zero points
    coords = cv2.findNonZero(thresh)

    if coords is None:
        return None

    # Get bounding box
    x, y, w, h = cv2.boundingRect(coords)

    # Additional Safety: If the detected content is tiny (noise), return None
    if w < 50 or h < 50:
        return None

    return img[y:y + h, x:x + w]


def generate_panorama(input_frames_path, n_out_frames):
    # --- 1. Load Frames ---
    frames = []
    files = sorted([f for f in os.listdir(input_frames_path) if f.endswith('.jpg') or f.endswith('.png')])

    for filename in files:
        filepath = os.path.join(input_frames_path, filename)
        img = cv2.imread(filepath)
        if img is not None:
            frames.append(img)

    if not frames:
        print("No frames found.")
        return []

    # --- 2. Align Frames ---
    global_transforms = compute_global_transformations(frames)

    h_img, w_img = frames[0].shape[:2]
    n = len(frames)

    x = np.array([global_transforms[i][0, 2] for i in range(n)], dtype=np.float32)
    y = np.array([global_transforms[i][1, 2] for i in range(n)], dtype=np.float32)

    # Direction Correction
    is_right_to_left_pan = np.mean(np.diff(x)) > 0
    if not is_right_to_left_pan:
        x = -x
        x -= x.min()
    else:
        x = x.max() - x

    # Vertical Stabilization
    shift_y = -y
    min_shift = np.floor(shift_y.min())
    max_shift = np.ceil(shift_y.max())
    total_height = h_img + int(max_shift - min_shift) + 200
    y_buffer_offset = 100

    # Strip Widths
    dx_steps = np.abs(np.diff(x))
    dx_steps = np.maximum(dx_steps, 0.0)
    strip_ws = np.ceil(dx_steps * 1.5).astype(int) + 30
    strip_ws = np.maximum(strip_ws, 10)
    strip_ws = np.concatenate([strip_ws, strip_ws[-1:]])

    # --- RESTRICT SCAN AREA ---
    start_slit = w_img * 0.2
    end_slit = w_img * 0.8

    # Oversample
    candidate_count = n_out_frames + 4
    slit_positions = np.linspace(start_slit, end_slit, candidate_count)

    scene_width = int(np.ceil(x.max() + w_img))
    max_sliding_shift = int(end_slit - start_slit)
    canvas_width = scene_width + max_sliding_shift + 2000

    valid_panoramas_cv = []

    for slit_x_float in slit_positions:
        slit_x = int(slit_x_float)

        accum = np.zeros((total_height, canvas_width, 3), dtype=np.float32)
        wsum = np.zeros((total_height, canvas_width, 1), dtype=np.float32)

        for i in range(n):
            strip_w = int(strip_ws[i])
            start_c = max(0, slit_x - strip_w // 2)
            end_c = min(w_img, start_c + strip_w)
            paste_w = end_c - start_c
            if paste_w <= 0: continue

            strip = frames[i][:, start_c:end_c].astype(np.float32)

            center_x_canvas = x[i] + slit_x
            start_x_pano = int(np.round(center_x_canvas - paste_w / 2.0))
            end_x_pano = start_x_pano + paste_w

            # Vertical
            start_y_pano = int(shift_y[i] - min_shift) + y_buffer_offset
            end_y_pano = start_y_pano + h_img

            # Bounds Checks
            src_x_start = 0
            if start_x_pano < 0:
                src_x_start = -start_x_pano
                start_x_pano = 0
            if end_x_pano > canvas_width:
                end_x_pano = canvas_width
            dst_w = end_x_pano - start_x_pano
            if dst_w <= 0: continue

            strip = strip[:, src_x_start: src_x_start + dst_w]
            if start_y_pano < 0 or end_y_pano > total_height: continue

            # Blend
            t = np.linspace(0, 1, dst_w, dtype=np.float32)
            win = np.ones_like(t)
            fade = min(10, dst_w // 2)
            if fade > 0:
                win[:fade] = np.linspace(0, 1, fade)
                win[-fade:] = np.linspace(1, 0, fade)
            win = win[None, :, None]

            accum[start_y_pano:end_y_pano, start_x_pano:end_x_pano] += strip * win
            wsum[start_y_pano:end_y_pano, start_x_pano:end_x_pano] += win

        # Normalize
        mask = wsum[..., 0] > 1e-6
        raw_pano = np.zeros((total_height, canvas_width, 3), dtype=np.uint8)
        raw_pano[mask] = np.clip(accum[mask] / wsum[mask], 0, 255).astype(np.uint8)

        # --- TRIM BLACK EDGES ---
        trimmed = crop_black_edges(raw_pano)
        if trimmed is not None:
            valid_panoramas_cv.append(trimmed)

    # --- RESIZE & SELECT (FIXED) ---
    if not valid_panoramas_cv:
        print("Error: All frames were invalid.")
        return []

    # 1. Determine standard Height AND Width based on median
    heights = [p.shape[0] for p in valid_panoramas_cv]
    widths = [p.shape[1] for p in valid_panoramas_cv]

    target_h = int(np.median(heights))

    # Calculate target width based on the median aspect ratio
    median_w = np.median(widths)
    median_h = np.median(heights)

    scale_factor = target_h / median_h
    target_w = int(median_w * scale_factor)

    # 2. Pick indices
    indices = np.linspace(0, len(valid_panoramas_cv) - 1, n_out_frames)
    indices = np.round(indices).astype(int)

    final_pil_images = []

    for idx in indices:
        img_cv = valid_panoramas_cv[idx]

        # 3. Force Resize to exactly (target_w, target_h)
        img_resized = cv2.resize(img_cv, (target_w, target_h), interpolation=cv2.INTER_AREA)

        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        final_pil_images.append(Image.fromarray(img_rgb))

    return final_pil_images




def extract_frames_from_video(video_path, output_dir):
    """
    Helper: Extracts frames from an MP4 to a directory
    so they match the API requirement.
    """
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

    cap = cv2.VideoCapture(video_path)
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        filename = f"frame_{count:05d}.jpg"
        cv2.imwrite(os.path.join(output_dir, filename), frame)
        count += 1
    cap.release()
    print(f"Extracted {count} frames to {output_dir}")


def create_stereo_video(panoramas, output_path, fps=10):
    """
    Creates a '3D Effect' video by looping the panoramas forth and back.
    Handles varying panorama sizes by centering them on a common canvas.
    """
    if not panoramas:
        print("No panoramas to animate.")
        return

    # 1. Determine Max Dimensions
    max_w = 0
    max_h = 0
    for p in panoramas:
        w, h = p.size
        if w > max_w: max_w = w
        if h > max_h: max_h = h

    # Ensure even dimensions for video codecs
    if max_w % 2 != 0: max_w += 1
    if max_h % 2 != 0: max_h += 1

    print(f"Video Canvas Size: {max_w}x{max_h}")

    # 2. Prepare Frames (Center on Canvas)
    video_frames = []

    # Convert PIL -> OpenCV BGR
    cv_frames = []
    for p in panoramas:
        # Create black canvas
        canvas = np.zeros((max_h, max_w, 3), dtype=np.uint8)

        # Convert PIL to Numpy
        img_np = np.array(p)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        h, w = img_bgr.shape[:2]

        # Calculate center offset
        x_off = (max_w - w) // 2
        y_off = (max_h - h) // 2

        # Paste
        canvas[y_off:y_off + h, x_off:x_off + w] = img_bgr
        cv_frames.append(canvas)

    # 3. Create Sequence (Forth and Back)
    # 0, 1, 2, ..., N-1, N-2, ..., 1
    sequence = cv_frames + cv_frames[-2:0:-1]

    # 4. Save Video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (max_w, max_h))

    for frame in sequence:
        out.write(frame)

    out.release()
    print(f"Stereo video saved to {output_path}")


# if __name__ == "__main__":
#     input_video = "Inputs/House.mp4"
#     frames_dir = "temp_frames_test"

    # 2. Extract frames (Simulating the test environment)
    # extract_frames_from_video(input_video, frames_dir)

    # try:
    #     panoramas = generate_panorama(frames_dir, n_out_frames=10)
    #
    #     print(f"Generated {len(panoramas)} panorama frames.")
    #
    #
    #     if panoramas:
    #         for i in range(len(panoramas)):
    #             panoramas[i].save(f"test_result_{i}.jpg")
    #             print(f"Saved test_result_{i}.jpg")
    #
    #     if panoramas:
    #         create_stereo_video(panoramas, "stereo_video_mega_bad.mp4", fps=10)
    #
    # except Exception as e:
    #     print(f"Error running generate_panorama: {e}")

