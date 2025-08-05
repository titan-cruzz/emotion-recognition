import numpy as np
import matplotlib.pyplot as plt
import os

def test_dataset():
    """
    Test if the dataset is loaded and processed correctly
    """
    # Check if the dataset file exists
    if not os.path.exists('models/fer2013.npz'):
        print("Error: Dataset file 'models/fer2013.npz' not found!")
        print("Please run prepare_dataset.py first to generate the dataset.")
        return False

    try:
        # Load the processed dataset
        print("Loading the processed dataset...")
        data = np.load('models/fer2013.npz')
        x_train, y_train = data['x_train'], data['y_train']
        x_test, y_test = data['x_test'], data['y_test']
        
        # Validate data shape and values
        if x_train.shape[1:] != (48, 48):
            raise ValueError(f"Unexpected image dimensions: {x_train.shape[1:]} (expected: (48, 48))")
        
        if not np.all(np.unique(y_train) == np.arange(7)):
            raise ValueError("Missing emotion labels. Expected labels 0-6")
        
        # Print dataset information
        print("\nDataset Statistics:")
        print(f"Training samples: {x_train.shape[0]}")
        print(f"Testing samples: {x_test.shape[0]}")
        print(f"Image dimensions: {x_train.shape[1]}x{x_train.shape[2]}")
        print(f"\nUnique emotions in training set: {np.unique(y_train)}")
        
        # Display some sample images
        emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        
        # Print emotion distribution
        print("\nEmotion Distribution in Training Set:")
        for i, emotion in enumerate(emotions):
            count = np.sum(y_train == i)
            percentage = (count / len(y_train)) * 100
            print(f"{emotion}: {count} ({percentage:.1f}%)")
        
        # Create sample visualization
        plt.figure(figsize=(12, 8))
        samples_per_emotion = {}
        
        # Try to show at least one example of each emotion
        for i in range(8):
            plt.subplot(2, 4, i+1)
            
            # Find index for underrepresented emotions first
            emotion_counts = [np.sum(y_train == j) for j in range(7)]
            target_emotion = np.argmin(emotion_counts)
            
            # Find first instance of target emotion not yet shown
            if target_emotion not in samples_per_emotion:
                idx = np.where(y_train == target_emotion)[0][0]
                samples_per_emotion[target_emotion] = 1
            else:
                # If we've shown all emotions, just take the next sample
                idx = i
            
            plt.imshow(x_train[idx], cmap='gray')
            plt.title(f'Emotion: {emotions[y_train[idx]]}')
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('models/sample_images.png')
        plt.close()
        
        print("\nSample images have been saved to 'models/sample_images.png'")
        print("\nDataset verification completed successfully!")
        return True
        
    except FileNotFoundError:
        print("Error: Processed dataset file 'fer2013.npz' not found!")
        print("Please run prepare_dataset.py first.")
        return False
    except Exception as e:
        print(f"Error during dataset verification: {e}")
        return False

if __name__ == "__main__":
    test_dataset()
