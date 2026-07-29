#main.py
import pyttsx3
import speech_recognition as sr
import threading
import time
from text_reading import TextReading  # Importing TextReading from text_reading.py
from object_detection import ObjectDetection  # Importing ObjectDetection from object_detection.py

# Global flag to control program flow
feature_running = False

# Function to speak text using pyttsx3
def speak(text):
    try:
        engine = pyttsx3.init()  # Reinitialize engine each time to avoid conflicts
        engine.say(text)
        engine.runAndWait()
    except RuntimeError as e:
        if 'run loop already started' in str(e):
            pass  # Handle if engine already running

# Listen for voice commands
def listen_for_command(silent=False):
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening for command...")
        audio = recognizer.listen(source)

    try:
        command = recognizer.recognize_google(audio).lower()
        print(f"Command received: {command}")
        return command
    except sr.UnknownValueError:
        if not silent:
            speak("Sorry, I did not understand the command.")
        return None
    except sr.RequestError:
        if not silent:
            speak("Sorry, there was a problem with the speech recognition service.")
        return None

# Function to listen for "change mode"
def listen_for_mode_change():
    global feature_running
    while feature_running:
        command = listen_for_command(silent=True)
        if command and "change mode" in command:
            speak("Please wait while closing the feature.")  # Announce closure
            time.sleep(2)  # Small delay to allow the user to hear the announcement
            feature_running = False  # Signal the feature to stop
            break
        time.sleep(0.5)  # Short delay to keep checking for commands

# Start the text reading feature
def start_text_reading(camera_id=1):
    global feature_running
    feature_running = True
    text_reader = TextReading(camera_id)
    text_reader.run()  # This will block until text reading is complete
    feature_running = False
    text_reader.kill_camera()  # Kill the camera window when done  # Close the camera window when done

# Start the object detection feature
def start_object_detection(camera_id=1,serial_port='COM6'):
    global feature_running
    feature_running = True
    object_detector = ObjectDetection(camera_id, serial_port=serial_port)
    object_detector.detect_objects()  # This will block until object detection is complete
    feature_running = False
    object_detector.kill_camera()  # Kill the camera window when done  # Close the camera window when done

# Main loop to process commands
if __name__ == "__main__":
    speak("Welcome to Envision Specs Glasses Please Specify the mode object detection, text reading, navigation")
    while True:
        if not feature_running:
            command = listen_for_command()

            if command:
                if "text reading" in command:
                    speak("Starting text reading.")
                    feature_thread = threading.Thread(target=start_text_reading)
                    feature_thread.start()

                    # Start listening for mode change in a separate thread
                    mode_change_thread = threading.Thread(target=listen_for_mode_change)
                    mode_change_thread.start()

                elif "object detection" in command:
                    speak("Starting object detection.")
                    feature_thread = threading.Thread(target=start_object_detection)
                    feature_thread.start()

                    # Start listening for mode change in a separate thread
                    mode_change_thread = threading.Thread(target=listen_for_mode_change)
                    mode_change_thread.start()

                else:
                    speak("Sorry, I did not understand the command.")
            else:
                time.sleep(2)  # Retry listening after a short delay if command is unrecognized
        else:
            time.sleep(2)  # Sleep while a feature is running
