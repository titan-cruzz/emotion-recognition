import numpy as np
import tensorflow as tf
from keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from train_model import load_fer2013

def evaluate_model():
    """
    Evaluates model performance using test dataset.
    Generates classification report and confusion matrix visualization.
    """
    (_, _), (x_test, y_test) = load_fer2013()
    model = load_model('models/emotion_model.h5')
    
    predictions = model.predict(x_test)
    pred_classes = np.argmax(predictions, axis=1)
    true_classes = np.argmax(y_test, axis=1)
    
    emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    report = classification_report(true_classes, pred_classes, target_names=emotions)
    print("\nModel Performance Report:")
    print(report)
    
    # Visualization of results
    cm = confusion_matrix(true_classes, pred_classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=emotions, yticklabels=emotions)
    plt.title('Emotion Recognition Results')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig('models/confusion_matrix.png')
    plt.close()

if __name__ == "__main__":
    evaluate_model()