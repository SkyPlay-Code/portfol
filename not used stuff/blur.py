import cv2
import mediapipe as mp
import numpy as np
import sys

# --- CONFIGURATION ---
INPUT_FILE = "terminator_demo.gif"  # <--- REPLACE THIS WITH YOUR FILE NAME
OUTPUT_FILE = "terminator_demo.gif"

# EFFECT SETTINGS
PIXEL_SIZE = 25       # Higher = More blocky/private
DARKNESS_LEVEL = 0.5  # 0.0 = Pitch Black Face, 1.0 = Normal
GLITCH_OFFSET = 15    # RGB Split distance

# COLORS
NEON_CYAN = (255, 255, 0) # Open CV uses BGR, so this is Cyan
NEON_RED = (0, 0, 255)

class VideoPhantom:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        # Face Oval indices
        self.FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

    def pixelate_region(self, image):
        h, w = image.shape[:2]
        if h <= 0 or w <= 0: return image
        small = cv2.resize(image, (max(1, w // PIXEL_SIZE), max(1, h // PIXEL_SIZE)), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    def apply_glitch(self, image):
        b, g, r = cv2.split(image)
        b_shifted = np.roll(b, GLITCH_OFFSET, axis=1)
        r_shifted = np.roll(r, -GLITCH_OFFSET, axis=1)
        b_shifted[:, :GLITCH_OFFSET] = 0
        r_shifted[:, -GLITCH_OFFSET:] = 0
        return cv2.merge((b_shifted, g, r_shifted))

    def process_video(self):
        # 1. Load Video
        cap = cv2.VideoCapture(INPUT_FILE)
        if not cap.isOpened():
            print(f"Error: Could not open {INPUT_FILE}. Check the filename.")
            return

        # 2. Get Video Properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Processing: {width}x{height} @ {fps}fps ({total_frames} frames)")
        print("Please wait...")

        # 3. Setup Video Writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Standard MP4 codec
        out = cv2.VideoWriter(OUTPUT_FILE, fourcc, fps, (width, height))

        frame_count = 0

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            frame_count += 1
            # Progress Bar in Terminal
            sys.stdout.write(f"\rFrame {frame_count}/{total_frames} ({int(frame_count/total_frames*100)}%)")
            sys.stdout.flush()

            # --- PROCESS FRAME ---
            # NOTE: We do NOT flip the frame for pre-recorded video usually
            # unless you recorded it mirrored. If it's mirrored, uncomment line below:
            # frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_frame)
            output = frame.copy()

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    h, w, _ = frame.shape
                    
                    # 1. Create Mask
                    landmarks_pts = [(int(face_landmarks.landmark[idx].x * w), int(face_landmarks.landmark[idx].y * h)) for idx in self.FACE_OVAL]
                    mask_poly = np.array(landmarks_pts, np.int32)
                    
                    mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillConvexPoly(mask, mask_poly, 255)
                    mask = cv2.dilate(mask, np.ones((30, 30), np.uint8), iterations=1) # Bigger dilation for privacy

                    # 2. Extract & Anonymize
                    x, y, fw, fh = cv2.boundingRect(mask_poly)
                    pad = 40
                    x, y = max(0, x-pad), max(0, y-pad)
                    fw, fh = min(w-x, fw+pad*2), min(h-y, fh+pad*2)
                    
                    face_roi = output[y:y+fh, x:x+fw]
                    
                    if face_roi.size > 0:
                        anon_face = self.pixelate_region(face_roi)
                        anon_face = self.apply_glitch(anon_face)
                        anon_face = (anon_face * DARKNESS_LEVEL).astype(np.uint8)
                        
                        # Blend back
                        roi_mask = mask[y:y+fh, x:x+fw]
                        roi_mask_3 = cv2.merge([roi_mask, roi_mask, roi_mask])
                        
                        fg = anon_face.astype(float)
                        bg = face_roi.astype(float)
                        alpha = roi_mask_3.astype(float) / 255.0
                        combined = cv2.add(fg * alpha, bg * (1.0 - alpha))
                        output[y:y+fh, x:x+fw] = combined.astype(np.uint8)

                    # 3. Draw Tech Overlay
                    cv2.rectangle(output, (x, y), (x+fw, y+fh), NEON_CYAN, 2)
                    # Label
                    cv2.rectangle(output, (x, y-30), (x+150, y), NEON_CYAN, -1)
                    cv2.putText(output, "SUBJ: UNKNOWN", (x+5, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)

            # 4. Write to file
            out.write(output)

        # Cleanup
        cap.release()
        out.release()
        print(f"\nDone! Saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    app = VideoPhantom()
    app.process_video()