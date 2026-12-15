import cv2
import mediapipe as mp
import time


class HandTracking:

    def __init__(self):

        self.model_path = "models/hand_landmarker.task"

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=self.model_path
            ),
            running_mode=RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )

        self.detector = HandLandmarker.create_from_options(options)

        self.mp_draw = mp.tasks.vision

        self.start_time = time.time()

    def detect_hands(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int((time.time() - self.start_time) * 1000)

        result = self.detector.detect_for_video(
            mp_image,
            timestamp
        )

        if result.hand_landmarks:

            for hand in result.hand_landmarks:

                for landmark in hand:

                    h, w, _ = frame.shape

                    x = int(landmark.x * w)
                    y = int(landmark.y * h)

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 255, 0),
                        -1
                    )

        return frame

    def close(self):

        self.detector.close()
