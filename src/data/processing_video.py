
#processing the video as per frames (32 frames).
#performing alignments (normalized) of the faces to get "clean" visual data.
#saving the base video extracted files and the mediapipe face gemetrical landmark files.
#saving as .npy files

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import argparse
import mediapipe as mp #Google Mediapipe Face Mesh Topology

#we need to perform frame resampling and synchronization so that the face pixels and attributes are confined to one particular region.

#visual input for ViT (target): (32, 224, 224, 3)
# we are extracting 32 equi-spaced frames per video sample since that is what Vivit takes in as a standard.

class VideoProcessor():
    def __init__(self, target_size = (224,224), num_frames = 32):
        self.target_size = target_size
        self.num_frames = num_frames
        self.num_landmarks = 478
        
        #AFFINE ALIGNMENT:
        #initializing MediaPipe Face Mesh:
        
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False, #video: 15 frames
            max_num_faces=1, #one face in a frame
            refine_landmarks=True, # Critical for accurate eye/iris tracking
            min_detection_confidence=0.5
        )

    def align_and_crop(self, frame, landmarks, return_transform=False):
        """
        Rotates and scales the image so eyes are perfectly horizontal and centered.
        This removes head tilt/pose, leaving only the emotion.
        """
        # Get coordinates for Left and Right eyes (Average of corners for stability)
        left_eye = np.mean(landmarks[[33, 133]], axis=0)
        right_eye = np.mean(landmarks[[362, 263]], axis=0)
        
        # 1. Calculate Angle to rotate (Level the eyes)
        dY = right_eye[1] - left_eye[1]
        dX = right_eye[0] - left_eye[0]
        angle = np.degrees(np.arctan2(dY, dX)) #theta
        
        # 2. Calculate Scale (Normalize distance to camera)
        current_dist = np.sqrt(dX**2 + dY**2)
        desired_dist = self.target_size[0] * 0.35 # Eyes always 35% of image width apart
        scale = desired_dist / (current_dist + 1e-6) #S
        
        # 3. Get Rotation Matrix
        eyes_center = ((left_eye[0] + right_eye[0]) / 2, (left_eye[1] + right_eye[1]) / 2) #C
        M = cv2.getRotationMatrix2D(eyes_center, angle, scale) #shape: M(2x3)
        
        # 4. Adjust Translation (Center the face in the frame)
        # Move eyes to: X=50%*height of the image, Y=35%*width of the image
        #standards used in a lot of models: VGGFace, ArcFace
        
        t_x = self.target_size[0] * 0.5 #standard
        t_y = self.target_size[1] * 0.35 #standard
        M[0, 2] += (t_x - eyes_center[0]) #t_x - c_x
        M[1, 2] += (t_y - eyes_center[1]) #t_Y - c_y
        
        # Apply Affine Transform
        aligned_face = cv2.warpAffine(frame, M, self.target_size, flags=cv2.INTER_CUBIC)
        if return_transform:
            return aligned_face, M.astype(np.float32)
        return aligned_face

    def transform_landmarks(self, landmarks_xy, transform_matrix):
        """
        Apply the same affine transform used for frame alignment to landmarks.
        landmarks_xy: (N, 2) in pixel space.
        transform_matrix: (2, 3) affine matrix from OpenCV.
        """
        ones = np.ones((landmarks_xy.shape[0], 1), dtype=np.float32)
        xy_h = np.concatenate([landmarks_xy.astype(np.float32), ones], axis=1)
        transformed_xy = xy_h @ transform_matrix.T
        return transformed_xy

    def process_video(self, video_path):
        #streaming the video frame by frame
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames <= 0: 
            cap.release() #empties the video
            return None

        # Sample exactly 'num_frames' indices evenly spaced in the total frames.
        indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        
        frames_out = []
        landmarks_out = []
        last_valid_frame = None
        last_valid_landmarks = None
        current_frame_idx = 0
        
        #writing a loop to find the 
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            if current_frame_idx in indices:
                
                # Convert BGR (OpenCV) to RGB (ViT Standard)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                #getting back the 468 points/indices/landmarks
                results = self.face_mesh.process(frame_rgb) 
                
                if results.multi_face_landmarks:
                    h, w, _ = frame.shape # (h,w,channel)
                    
                    # Extract landmarks as (x, y) coordinates
                    lms_3d = results.multi_face_landmarks[0].landmark
                    lms_2d = np.array([(lm.x * w, lm.y * h) for lm in lms_3d], dtype=np.float32)
                    lms_z = np.array([lm.z for lm in lms_3d], dtype=np.float32)
                    
                    # Extracting aligned/cropped image + affine transform used.
                    aligned_img, transform_matrix = self.align_and_crop(
                        frame_rgb,
                        lms_2d,
                        return_transform=True
                    )

                    # Transform landmarks into aligned frame coordinates.
                    aligned_xy = self.transform_landmarks(lms_2d, transform_matrix)
                    target_w, target_h = self.target_size

                    aligned_xy[:, 0] = np.clip(aligned_xy[:, 0], 0.0, max(float(target_w - 1), 1.0))
                    aligned_xy[:, 1] = np.clip(aligned_xy[:, 1], 0.0, max(float(target_h - 1), 1.0))

                    # Normalize x/y to [0, 1], keep z as MediaPipe-relative depth.
                    norm_x = aligned_xy[:, 0] / max(float(target_w - 1), 1.0)
                    norm_y = aligned_xy[:, 1] / max(float(target_h - 1), 1.0)
                    aligned_landmarks = np.stack([norm_x, norm_y, lms_z], axis=1).astype(np.float32)
                    
                    frames_out.append(aligned_img)
                    landmarks_out.append(aligned_landmarks)
                    last_valid_frame = aligned_img
                    last_valid_landmarks = aligned_landmarks
                    
                elif last_valid_frame is not None:
                    # Face lost? Forward Fill
                    frames_out.append(last_valid_frame)
                    landmarks_out.append(last_valid_landmarks)
                else:
                    # Start of video and no face? Black frame (rare)
                    black_frame = np.zeros((self.target_size[1], self.target_size[0], 3), dtype=np.uint8)
                    black_landmarks = np.zeros((self.num_landmarks, 3), dtype=np.float32)
                    frames_out.append(black_frame)
                    landmarks_out.append(black_landmarks)
                    last_valid_frame = black_frame
                    last_valid_landmarks = black_landmarks
            
            current_frame_idx += 1
            if len(frames_out) == self.num_frames:
                break
                
        cap.release()
        
        # Pad if video ended too early
        if len(frames_out) < self.num_frames:
            while len(frames_out) < self.num_frames:
                if last_valid_frame is not None:
                    frames_out.append(last_valid_frame)
                    landmarks_out.append(last_valid_landmarks)
                else:
                    return None 

        video_array = np.array(frames_out, dtype=np.uint8)
        landmark_array = np.array(landmarks_out, dtype=np.float32)
        return video_array, landmark_array

def main():
    #creating a parser:
    parser = argparse.ArgumentParser(description="Pure Video Processing")
    parser.add_argument(
        "--input_csv", 
        type=str, 
        default="data/interim/metadata.csv"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="data/processed/video"
    )
    parser.add_argument(
        "--landmark_output_dir",
        type=str,
        default="data/processed/landmarks"
    )
    args = parser.parse_args()
    
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True) 
    landmark_output_path = Path(args.landmark_output_dir)
    landmark_output_path.mkdir(parents=True, exist_ok=True)
    #checks whether there is still the output path else creates one.
    
    df = pd.read_csv(args.input_csv)
    
    #creating a video-only dataset out of the complete metadata.
    # video_df = df[df['Sample_path'].str.endswith('.mp4')].copy()
    
    video_df = df[df['Sample_path'].astype(str).str.split('/').str[-1].str.match(r'^01-.*\.mp4$')].copy()
    
    #initializing the processor.
    processor = VideoProcessor(num_frames=32)
    processed_paths = []
    landmark_paths = []
    
    print(f"Processing {len(video_df)} videos...")
    
    #creating a progress bar:
    for _, row in tqdm(video_df.iterrows(), total=len(video_df)):
        raw_file = Path(row['Sample_path'])
        video_save_path = output_path / f"{raw_file.stem}.npy"
        landmark_save_path = landmark_output_path / f"{raw_file.stem}.npy"
        
        try:
            processed = processor.process_video(raw_file)
            
            if processed is not None:
                video_tensor, landmark_tensor = processed
                # Save as standard NumPy arrays with identical stems.
                np.save(video_save_path, video_tensor)
                np.save(landmark_save_path, landmark_tensor)
                processed_paths.append(str(video_save_path))
                landmark_paths.append(str(landmark_save_path))
            else:
                processed_paths.append(None)
                landmark_paths.append(None)
                
        except Exception as e:
            print(f"Error processing {raw_file.name}: {e}")
            processed_paths.append(None)
            landmark_paths.append(None)
            
    video_df['video_processed_path'] = processed_paths
    video_df['landmark_processed_path'] = landmark_paths
    video_df.to_csv("data/interim/video_metadata.csv", index=False)
    print(f"Processing Complete. Video saved to {args.output_dir}")
    print(f"Processing Complete. Landmarks saved to {args.landmark_output_dir}")

if __name__ == "__main__":
    main()