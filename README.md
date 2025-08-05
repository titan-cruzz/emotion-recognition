# Real-time Facial Emotion Recognition

This project implements a real-time facial emotion recognition system using Python, OpenCV, and deep learning. The system can detect faces in a webcam feed and classify emotions in real-time.

## Features
- Real-time face detection
- Emotion classification (7 emotions: angry, disgust, fear, happy, sad, surprise, neutral)
- Webcam integration
- Live emotion prediction display

## Training the Model

1. Prepare the dataset:
```bash
python src/prepare_dataset.py
```

2. Train the model:
```bash
python src/train_model.py
```

3. Evaluate the model:
```bash
python src/evaluate_model.py
```

This will generate a classification report and confusion matrix in the models directory.

## Model Performance
The model will be evaluated on the test set and generate:
- Classification report with precision, recall, and F1-score
- Confusion matrix visualization
- Best model weights saved during training

## Project Structure
```
emotion_detection/
│
├── src/
│   ├── emotion_detector.py    # Main emotion detection implementation
│   ├── prepare_dataset.py     # Dataset preparation
│   ├── train_model.py         # Model training
│   ├── evaluate_model.py      # Model evaluation
│   └── utils.py              # Utility functions
│
├── models/                    # Directory for storing trained models
│   ├── emotion_model.h5      # Trained model
│   ├── emotion_model_best.h5 # Best model checkpoint
│   ├── confusion_matrix.png  # Evaluation results
│   └── fer2013.npz          # Processed dataset
│
├── requirements.txt          # Project dependencies
└── README.md                # Project documentation
```

## Setup and Installation

1. Clone this repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the application:
   ```bash
   python src/emotion_detector.py
   ```

## Usage
- Press 'q' to quit the application
- The application will show the detected face with a bounding box and the predicted emotion

## Dependencies
- Python 3.7+
- OpenCV
- TensorFlow
- Keras
- NumPy
- Pillow

## License
MIT License
