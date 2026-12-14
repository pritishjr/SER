"""Extract 32 face-aligned RGB frames per RAVDESS video and save as .npy arrays."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm


class VideoProcessor:
    def __init__(self, target_size=(224, 224), num_frames=32):
        self.target_size = target_size
        self.num_frames = num_frames

        # static_image_mode=True avoids leaking MediaPipe tracking state across clips.
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )

    def align_and_crop(self, frame, landmarks):
        """Rotate and scale frame so eyes are horizontal and centered."""
        left_eye = np.mean(landmarks[[33, 133]], axis=0)
        right_eye = np.mean(landmarks[[362, 263]], axis=0)

        dY = right_eye[1] - left_eye[1]
        dX = right_eye[0] - left_eye[0]
        angle = np.degrees(np.arctan2(dY, dX))

        current_dist = np.sqrt(dX**2 + dY**2)
        desired_dist = self.target_size[0] * 0.35
        scale = desired_dist / (current_dist + 1e-6)

        eyes_center = ((left_eye[0] + right_eye[0]) / 2, (left_eye[1] + right_eye[1]) / 2)
        M = cv2.getRotationMatrix2D(eyes_center, angle, scale)
        M[0, 2] += self.target_size[0] * 0.5 - eyes_center[0]
        M[1, 2] += self.target_size[1] * 0.35 - eyes_center[1]

        return cv2.warpAffine(frame, M, self.target_size, flags=cv2.INTER_CUBIC)

    def process_video(self, video_path):
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            return None

        indices = set(np.linspace(0, total_frames - 1, self.num_frames, dtype=int).tolist())
        frames_out = []
        last_valid_frame = None
        current_frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if current_frame_idx in indices:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.face_mesh.process(frame_rgb)

                if results.multi_face_landmarks:
                    h, w, _ = frame.shape
                    lms_3d = results.multi_face_landmarks[0].landmark
                    lms_2d = np.array([(lm.x * w, lm.y * h) for lm in lms_3d], dtype=np.float32)
                    aligned_img = self.align_and_crop(frame_rgb, lms_2d)
                    frames_out.append(aligned_img)
                    last_valid_frame = aligned_img
                elif last_valid_frame is not None:
                    frames_out.append(last_valid_frame)
                else:
                    black_frame = np.zeros((self.target_size[1], self.target_size[0], 3), dtype=np.uint8)
                    frames_out.append(black_frame)
                    last_valid_frame = black_frame

            current_frame_idx += 1
            if len(frames_out) == self.num_frames:
                break

        cap.release()

        while len(frames_out) < self.num_frames:
            if last_valid_frame is None:
                return None
            frames_out.append(last_valid_frame)

        return np.array(frames_out, dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Face-aligned RAVDESS video preprocessing")
    parser.add_argument("--input_csv", type=str, default="data/interim/metadata.csv")
    parser.add_argument("--output_dir", type=str, default="data/processed/video")
    args = parser.parse_args()

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input_csv)
    video_df = df[df["Sample_path"].astype(str).str.split("/").str[-1].str.match(r"^01-.*\.mp4$")].copy()

    processor = VideoProcessor(num_frames=32)
    processed_paths = []

    print(f"Processing {len(video_df)} videos...")
    for _, row in tqdm(video_df.iterrows(), total=len(video_df)):
        raw_file = Path(row["Sample_path"])
        video_save_path = output_path / f"{raw_file.stem}.npy"
        try:
            video_tensor = processor.process_video(raw_file)
            if video_tensor is not None:
                np.save(video_save_path, video_tensor)
                processed_paths.append(str(video_save_path))
            else:
                processed_paths.append(None)
        except Exception as e:
            print(f"Error processing {raw_file.name}: {e}")
            processed_paths.append(None)

    video_df["video_processed_path"] = processed_paths
    meta_out = Path("data/interim/video_metadata.csv")
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    video_df.to_csv(meta_out, index=False)
    print(f"Processing complete. Video saved to {args.output_dir}")


if __name__ == "__main__":
    main()
