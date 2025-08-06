import cv2
import numpy as np
from keras.models import load_model
from utils import preprocess_face, draw_emotion

class EmotionDetector:
    def __init__(self):
        """
        Initializes emotion detection system with face detection and 
        emotion classification capabilities.
        """
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.model = load_model('models/emotion_model.h5')
        self.emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    def detect_emotion(self, frame):
        """
        Processes video frame for face detection and emotion classification.
        
        Args:
            frame: Input video frame
            
        Returns:
            Frame with detected faces and emotion labels
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        # Process each detected face
        for (x, y, w, h) in faces:
            # Extract and preprocess the face region
            face_roi = frame[y:y + h, x:x + w]
            processed_face = preprocess_face(face_roi)
            
            # Predict emotion
            predictions = self.model.predict(processed_face)[0]
            emotion_idx = np.argmax(predictions)
            probability = predictions[emotion_idx] * 100
            
            # Draw the results
            draw_emotion(frame, (x, y, w, h), 
                        self.emotions[emotion_idx], 
                        probability)
        
        return frame

def main():
    """
    Main execution function for real-time emotion detection.
    Initializes webcam and processes video stream until user exits.
    """
    detector = EmotionDetector()
    cap = cv2.VideoCapture(0)
    
    print("Emotion detection initialized. Press 'q' to exit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture video frame.")
            break
            
        frame = detector.detect_emotion(frame)
        cv2.imshow('Emotion Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
