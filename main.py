import cv2

from modules.vision.hand_tracking import HandTracking


class SilentSignal:

    def __init__(self):

        self.camera = cv2.VideoCapture(0)

        self.hand_tracker = HandTracking()

    def start(self):

        if not self.camera.isOpened():

            print("Camera not connected")
            return

        print("SILENT SIGNAL STARTED")
        print("Hand tracking active")
        print("Press Q to exit")

        try:

            while True:

                success, frame = self.camera.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)

                frame = self.hand_tracker.detect_hands(frame)

                cv2.imshow(
                    "SILENT SIGNAL - HAND INTELLIGENCE",
                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        finally:

            self.camera.release()
            self.hand_tracker.close()
            cv2.destroyAllWindows()


if __name__ == "__main__":

    app = SilentSignal()

    app.start()
