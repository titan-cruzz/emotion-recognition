import cv2
import numpy as np
from tensorflow.keras.models import load_model
from utils import preprocess_face, draw_emotion

class EmotionDetector:
    def __init__(self):
        # Initialize the face detector
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Load the pre-trained emotion detection model
        # Note: You'll need to download or train a model and place it in the models directory
        self.model = load_model('models/emotion_model.h5')
        
        # Define emotion labels
        self.emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    def detect_emotion(self, frame):
        """
        Detect faces and emotions in a frame.
        
        Args:
            frame: Input frame from webcam
            
        Returns:
            Processed frame with emotion detection visualization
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
    # Initialize the detector
    detector = EmotionDetector()
    
    # Start video capture
    cap = cv2.VideoCapture(0)
    
    print("Starting emotion detection. Press 'q' to quit.")
    
    while True:
        # Read frame
        ret, frame = cap.read()
        if not ret:
            print("Error: Couldn't read frame.")
            break
            
        # Process frame
        processed_frame = detector.detect_emotion(frame)
        
        # Display result
        cv2.imshow('Emotion Detection', processed_frame)
        
        # Check for quit command
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Clean up
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
