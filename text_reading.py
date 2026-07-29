#text_reading.py
import cv2
import pytesseract
import pyttsx3

class TextReading:
    def __init__(self, camera_id):
        self.camera_id = camera_id
        self.speak_engine = pyttsx3.init()
        pytesseract.pytesseract.tesseract_cmd = 'C:/Program Files/Tesseract-OCR/tesseract.exe'

    def detect_text(self, frame):
        data = pytesseract.image_to_data(frame, output_type=pytesseract.Output.DICT)
        return data

    def draw_boxes(self, frame, data):
        for i in range(len(data['text'])):
            if int(data['conf'][i]) > 60:  # Confidence threshold
                (x, y, w, h) = (data['left'][i], data['top'][i], data['width'][i], data['height'][i])
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    def speak_message(self, message):
        try:
            if message and isinstance(message, str):
                sentences = message.split('.')
                for sentence in sentences:
                    sentence = sentence.strip()
                    if sentence:
                        self.speak_engine.say(sentence)
                        self.speak_engine.runAndWait()
        except Exception as e:
            print(f"Error speaking message: {e}")

    def close_camera(self, cap):
        """Close the camera and destroy all OpenCV windows."""
        if cap.isOpened():
            cap.release()
        cv2.destroyAllWindows()

    def run(self):
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            self.speak_message("Unable to access camera.")
            return

        while True:
            ret, frame = cap.read()
            if not ret:
                self.speak_message("Failed to grab frame.")
                break

            # Process each frame for text detection
            data = self.detect_text(frame)
            recognized_text = ' '.join(data['text']).strip()  # Join all recognized text

            # Draw boxes around detected text
            self.draw_boxes(frame, data)

            # Speak recognized text if available
            if recognized_text:
                self.speak_message(recognized_text)  # Read detected text sentence by sentence

            # Display the frame with detected text and bounding boxes
            cv2.imshow("Text Reading", frame)

            # Check for the 'q' key to exit the loop
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.speak_message("Exiting text reading mode.")
                break

        self.close_camera(cap)  # Close the camera and windows

if __name__ == "__main__":
    reader = TextReading(camera_id=1)
    reader.run()
