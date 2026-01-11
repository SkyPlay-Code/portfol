import cv2
import mediapipe as mp
import numpy as np

class CyberCloak:
    def __init__(self):
        # --- MediaPipe Setup ---
        self.mp_selfie = mp.solutions.selfie_segmentation
        self.mp_face_mesh = mp.solutions.face_mesh
        
        # --- Configuration ---
        # Aesthetic Settings (The "Vogue/Anonymous" Look)
        self.PIXEL_SIZE = 20          
        self.POSTERIZE_LEVELS = 6     
        self.MASK_SOFTNESS = 45       
        self.EYE_COVERAGE = 12        
        
        # Cloak Settings (The "Predator" Logic)
        self.DISTORTION_STRENGTH = 15
        self.LIP_THRESHOLD = 1.8      # Sensitivity for closing mouth (Lower = harder to trigger)
        
        # State
        self.background_buffer = None
        
        # Camera
        address = "http://192.0.0.4:8080/video"
        self.cap = cv2.VideoCapture(address)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # Pre-calculated indices for face mesh
        self.FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                          397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                          172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
        self.LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

    # --- HELPER: Destroy Face Details (Grayscale/Posterize) ---
    def generate_anon_texture(self, image):
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (15, 15), 0)
        
        # Pixelate
        small = cv2.resize(blurred, (w // self.PIXEL_SIZE, h // self.PIXEL_SIZE), interpolation=cv2.INTER_LINEAR)
        pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        
        # Posterize
        indices = np.arange(0, 256)
        divider = np.linspace(0, 255, self.POSTERIZE_LEVELS + 1)[1]
        quantiz = np.int32(np.int32(indices / divider) * divider)
        posterized = quantiz[pixelated]
        
        return cv2.cvtColor(np.uint8(posterized), cv2.COLOR_GRAY2BGR)

    # --- HELPER: Expand Landmarks for Eye Blocking ---
    def expand_poly(self, landmarks, w, h, padding):
        pts = np.array([(lm.x * w, lm.y * h) for lm in landmarks]).astype(np.int32)
        M = cv2.moments(pts)
        if M['m00'] != 0:
            cx, cy = int(M['m10'] / M['m00']), int(M['m01'] / M['m00'])
            result = []
            for pt in pts:
                vec = np.array([pt[0] - cx, pt[1] - cy])
                norm = np.linalg.norm(vec)
                result.append(pt + (vec / norm) * padding if norm > 0 else pt)
            return np.array(result, dtype=np.int32)
        return pts

    # --- HELPER: Calculate Lip Seal ---
    def check_lip_seal(self, landmarks, w, h):
        u_pos = np.array([landmarks[13].x * w, landmarks[13].y * h])
        l_pos = np.array([landmarks[14].x * w, landmarks[14].y * h])
        
        face_h = (landmarks[152].y * h) - (landmarks[10].y * h)
        dist = np.linalg.norm(u_pos - l_pos)
        
        return (dist / face_h) * 100 if face_h > 0 else 100

    # --- HELPER: The Invisible Shader ---
    def apply_invisibility(self, bg, user, mask):
        h, w = bg.shape[:2]
        gray_user = cv2.cvtColor(user, cv2.COLOR_BGR2GRAY)
        
        # Calculate distortion
        flow_x = cv2.Sobel(gray_user, cv2.CV_32F, 1, 0, ksize=3)
        flow_y = cv2.Sobel(gray_user, cv2.CV_32F, 0, 1, ksize=3)
        
        # Add shimmer noise
        noise = np.random.normal(0, 2, (h, w)).astype(np.float32)
        
        grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
        map_x, map_y = grid_x.astype(np.float32), grid_y.astype(np.float32)
        
        # Apply only where mask exists
        binary_mask = mask > 0.1 # Low threshold to catch edges
        offset_x = (flow_x / 255.0) * self.DISTORTION_STRENGTH + noise
        offset_y = (flow_y / 255.0) * self.DISTORTION_STRENGTH + noise
        
        map_x[binary_mask] += offset_x[binary_mask]
        map_y[binary_mask] += offset_y[binary_mask]
        
        return cv2.remap(bg, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def run(self):
        print("Starting CyberCloak...")
        print("[R] Reset Background | [Q] Quit")
        
        with self.mp_selfie.SelfieSegmentation(model_selection=1) as selfie_seg, \
             self.mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True) as face_mesh:
            
            while self.cap.isOpened():
                success, frame = self.cap.read()
                if not success: break

                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # --- 1. Handle Background ---
                key = cv2.waitKey(1) & 0xFF
                if key == ord('r') or self.background_buffer is None:
                    self.background_buffer = frame.copy()
                    print("BG Captured")
                    continue
                if key == ord('q'): break

                # --- 2. Process Logic ---
                face_results = face_mesh.process(rgb_frame)
                is_invisible = False
                
                # Check for "Lip Seal" to trigger invisibility
                if face_results.multi_face_landmarks:
                    for lms in face_results.multi_face_landmarks:
                        score = self.check_lip_seal(lms.landmark, w, h)
                        if score < self.LIP_THRESHOLD:
                            is_invisible = True

                # --- 3. Render Pipeline ---
                
                if is_invisible:
                    # == MODE A: INVISIBLE ==
                    # We segment the user out and apply the refraction shader
                    seg_results = selfie_seg.process(rgb_frame)
                    mask = seg_results.segmentation_mask
                    mask = cv2.GaussianBlur(mask, (13, 13), 0)
                    
                    distorted_layer = self.apply_invisibility(self.background_buffer, frame, mask)
                    
                    mask_3d = np.stack((mask,) * 3, axis=-1)
                    # Blend distorted user with clean background
                    final_frame = (distorted_layer * mask_3d) + (self.background_buffer * (1.0 - mask_3d))
                    
                    cv2.putText(final_frame, ":: CLOAK ACTIVE ::", (50, 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                
                else:
                    # == MODE B: ANONYMOUS VISIBILITY ==
                    # User is visible, but we apply the Face Destruction Filter
                    
                    # Start with the raw camera frame
                    final_frame = frame.copy()
                    
                    if face_results.multi_face_landmarks:
                        lms = face_results.multi_face_landmarks[0].landmark
                        
                        # A. Generate the Destroyed Texture
                        anon_texture = self.generate_anon_texture(frame)
                        
                        # B. Create Soft Face Mask
                        mask = np.zeros((h, w), dtype=np.uint8)
                        face_pts = np.array([(lms[i].x * w, lms[i].y * h) for i in self.FACE_OVAL]).astype(np.int32)
                        cv2.fillPoly(mask, [cv2.convexHull(face_pts)], 255)
                        mask_blur = cv2.GaussianBlur(mask, (self.MASK_SOFTNESS, self.MASK_SOFTNESS), 0)
                        
                        # Blend Texture onto Face
                        mask_norm = np.repeat((mask_blur.astype(float) / 255.0)[:, :, np.newaxis], 3, axis=2)
                        final_frame = (anon_texture * mask_norm + final_frame * (1.0 - mask_norm)).astype(np.uint8)
                        
                        # C. Apply Void Eyes (Draw ON TOP of the blended frame)
                        left_eye_lms = [lms[i] for i in self.LEFT_EYE]
                        right_eye_lms = [lms[i] for i in self.RIGHT_EYE]
                        
                        l_poly = self.expand_poly(left_eye_lms, w, h, self.EYE_COVERAGE)
                        r_poly = self.expand_poly(right_eye_lms, w, h, self.EYE_COVERAGE)
                        
                        cv2.fillPoly(final_frame, [cv2.convexHull(l_poly)], (0, 0, 0))
                        cv2.fillPoly(final_frame, [cv2.convexHull(r_poly)], (0, 0, 0))
                    
                    cv2.putText(final_frame, ":: IDENTITY SECURED ::", (50, 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                cv2.imshow('CyberCloak', final_frame.astype(np.uint8))

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = CyberCloak()
    app.run()