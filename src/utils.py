import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import img_to_array

def preprocess_face(face_img, target_size=(48, 48)):
    """
    Preprocess the face image for emotion detection.
    
    Args:
        face_img: Input face image
        target_size: Required size for the model input
        
    Returns:
        Preprocessed image ready for model prediction
    """
    # Convert to grayscale
    if len(face_img.shape) > 2:
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_img
        
    # Resize to target size
    resized = cv2.resize(gray, target_size)
    
    # Prepare for model
    processed = resized.astype("float") / 255.0
    processed = img_to_array(processed)
    processed = np.expand_dims(processed, axis=0)
    
    return processed

def draw_emotion(frame, face_coords, emotion, probability):
    """
    Draw bounding box and emotion label on the frame.
    
    Args:
        frame: Input frame
        face_coords: Coordinates of detected face (x, y, w, h)
        emotion: Predicted emotion
        probability: Prediction probability
    """
    (x, y, w, h) = face_coords
    
    # Draw bounding box
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # Prepare label with emotion and probability
    label = f"{emotion}: {probability:.2f}%"
    
    # Calculate label position
    label_y = max(y - 10, 10)
    
    # Draw label background
    cv2.rectangle(frame, (x, label_y - 20), (x + w, label_y + 10), (0, 255, 0), -1)
    
    # Add text
    cv2.putText(frame, label, (x + 5, label_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
