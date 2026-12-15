import sounddevice as sd
import numpy as np
import time

class SilentSignalMicrophone:

    def __init__(self):
        self.samplerate = 44100
        self.channels = 1
        self.running = False
        self.audio_level = 0

    def detect_microphone(self):

        print("\n[SYSTEM] Detecting microphones...")

        devices = sd.query_devices()

        for i, device in enumerate(devices):

            if device['max_input_channels'] > 0:
                print(f"[AVAILABLE] {i}: {device['name']}")

        return devices

    def audio_callback(self, indata, frames, time_info, status):

        if status:
            print("[WARNING]", status)

        self.audio_level = np.sqrt(
            np.mean(indata ** 2)
        )

    def start(self):

        self.detect_microphone()

        try:
            print("\n[SYSTEM] Starting microphone...")

            with sd.InputStream(
                samplerate=self.samplerate,
                channels=self.channels,
                callback=self.audio_callback
            ):

                self.running = True

                print("[SUCCESS] Microphone connected")
                print("[SYSTEM] Audio monitoring active")
                print("[SYSTEM] Press CTRL+C to stop\n")

                while self.running:

                    level = min(self.audio_level * 1000, 100)

                    bars = int(level / 2)

                    print(
                        f"\rAudio Level: "
                        f"[{'#' * bars}{' ' * (50-bars)}] "
                        f"{level:.2f}%",
                        end=""
                    )

                    time.sleep(0.1)

        except KeyboardInterrupt:

            print("\n[SYSTEM] Microphone stopped")

        except Exception as error:

            print("\n[ERROR]", error)

        finally:

            self.running = False
            print("[SYSTEM] Microphone monitoring closed")


if __name__ == "__main__":

    microphone = SilentSignalMicrophone()

    microphone.start()
