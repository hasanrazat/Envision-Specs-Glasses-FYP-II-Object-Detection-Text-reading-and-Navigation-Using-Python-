#Object_detection.py
import cv2
import numpy as np
import platform
import subprocess
import threading
import queue
import time
import serial

class ObjectDetection:
    def __init__(self, camera_id=1, serial_port='COM6'):
        self.current_platform = platform.system()
        
        if self.current_platform == 'Windows':
            import pyttsx3
            self.speak_engine = pyttsx3.init()
        else:
            self.speak_engine = None

        self.speak_queue = queue.Queue()
        self.camera_id = camera_id
        self.serial_port = serial_port
        self.camera = cv2.VideoCapture(camera_id)
        self.ser = serial.Serial(serial_port, 9600)

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self._load_model()

        self.speak_thread = threading.Thread(target=self._process_speak_queue, daemon=True)
        self.speak_thread.start()

        self.frame_count = 0
        self.last_detected_object = None
        self.last_detection_time = 0
        self.detection_delay = 30  
        self.last_bbox = None
        self.keep_box_duration = 10
        self.frame_since_detection = 0

    def _load_model(self):
        self.classNames = []
        classFile = 'coco.names'
        with open(classFile, 'rt') as f:
            self.classNames = f.read().rstrip('\n').split('\n')

        configPath = 'ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt'
        weightsPath = 'frozen_inference_graph.pb'
        self.net = cv2.dnn_DetectionModel(weightsPath, configPath)
        self.net.setInputSize(320, 320)
        self.net.setInputScale(1.0 / 100)
        self.net.setInputMean((100, 100, 100))
        self.net.setInputSwapRB(True)

    def _process_speak_queue(self):
        while True:
            text = self.speak_queue.get()
            if text is None:
                break
            if self.current_platform == 'Windows':
                self.speak_engine.say(text)
                self.speak_engine.runAndWait()
            else:
                subprocess.run(['espeak', text])
            self.speak_queue.task_done()

    def _get_distance(self):
        self.ser.write(b'1')
        time.sleep(0.1)
        if self.ser.in_waiting > 0:
            distance = self.ser.readline().decode('utf-8').strip()
            return float(distance) if distance else None
        return None

    def detect_objects(self):
        if not self.camera.isOpened():
            self.speak_queue.put('Error: Could not open camera.')
            return

        self.speak_queue.put('Hello User. Please wait while connecting.')

        while True:
            ret, img = self.camera.read()
            if not ret:
                self.speak_queue.put('Error: Failed to capture image.')
                break

            distance = self._get_distance()
            if distance is not None and distance < 50:
                self.speak_queue.put("Warning! An object is too close.")

            self.frame_count += 1
            if self.frame_count % 2 == 0:
                classIds, confs, bbox = self.net.detect(img, confThreshold=0.6)
                detected_objects = [self.classNames[classId - 1] for classId in classIds.flatten()] if len(classIds) != 0 else []

                if detected_objects:
                    current_object = detected_objects[0]
                    self.last_bbox = bbox[0]
                    cv2.rectangle(img, self.last_bbox, color=(0, 255, 0), thickness=3)
                    cv2.putText(img, current_object, (self.last_bbox[0] + 10, self.last_bbox[1] + 30), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2)

                    current_time = time.time()
                    if current_object != self.last_detected_object or (current_time - self.last_detection_time) >= self.detection_delay:
                        self.speak_queue.put(f"There is a {current_object} in front of you.")
                        self.last_detected_object = current_object
                        self.last_detection_time = current_time
                        self.frame_since_detection = 0

                self.frame_since_detection += 1

                if self.last_bbox is not None and self.frame_since_detection < self.keep_box_duration:
                    cv2.rectangle(img, self.last_bbox, color=(0, 255, 0), thickness=3)
                    cv2.putText(img, self.last_detected_object, (self.last_bbox[0] + 10, self.last_bbox[1] + 30), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow('USB Camera', img)
            time.sleep(0.1)

            if cv2.waitKey(5) & 0xFF == 27:
                break

        self.cleanup()

    def close_camera(self):
        """Close the camera and destroy all OpenCV windows."""
        if self.camera.isOpened():
            self.camera.release()
        cv2.destroyAllWindows()

    def cleanup(self):
        """Cleanup resources after detection."""
        self.speak_queue.put(None)
        self.close_camera()  # Close the camera and windows
        self.ser.close()

if __name__ == "__main__":
    detector = ObjectDetection()
    detector.detect_objects()
    detector.kill_camera()
