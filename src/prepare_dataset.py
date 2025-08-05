import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import requests
import os
from tqdm import tqdm

def download_fer2013():
    """
    Download the FER2013 dataset
    """
    # This is a sample dataset for testing. For the full dataset, please download from Kaggle
    url = "https://raw.githubusercontent.com/muxspace/facial_expressions/master/images/train_sample.csv"
    if not os.path.exists('models'):
        os.makedirs('models')
    
    target_path = 'models/fer2013.csv'
    
    if not os.path.exists(target_path):
        print("Downloading sample FER2013 dataset...")
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()  # Raise an exception for bad status codes
            total_size = int(response.headers.get('content-length', 0))
            
            with open(target_path, 'wb') as file, tqdm(
                desc=target_path,
                total=total_size,
                unit='iB',
                unit_scale=True,
                unit_divisor=1024,
            ) as progress_bar:
                for data in response.iter_content(chunk_size=1024):
                    size = file.write(data)
                    progress_bar.update(size)
            
            print("Dataset downloaded successfully!")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            print("\nIMPORTANT: Please download the full FER2013 dataset from Kaggle:")
            print("1. Visit: https://www.kaggle.com/datasets/deadskull7/fer2013")
            print("2. Download fer2013.csv")
            print("3. Place it in the 'models' folder")
            exit(1)

def prepare_data():
    """
    Prepare the FER2013 dataset
    """
    # Download the dataset if it doesn't exist
    download_fer2013()
    
    try:
        # Read the CSV file
        print("Reading CSV file...")
        data = pd.read_csv('models/fer2013.csv')
        
        if 'pixels' not in data.columns or 'emotion' not in data.columns:
            raise ValueError("CSV file does not contain required columns: 'pixels' and 'emotion'")
        
        # Extract pixels and labels
        print("Processing image data...")
        # Handle potential errors in pixel string format
        def parse_pixels(pixel_string):
            try:
                return [int(pixel) for pixel in pixel_string.split()]
            except (ValueError, AttributeError):
                print(f"Warning: Found invalid pixel data, replacing with zeros")
                return [0] * (48 * 48)  # Return a blank image
                
        pixels = data['pixels'].apply(parse_pixels)
        emotions = data['emotion']
    except pd.errors.ParserError as e:
        print(f"Error parsing CSV file: {e}")
        print("Please ensure the fer2013.csv file is in the correct format.")
        print("The file should have 'emotion' and 'pixels' columns.")
        exit(1)
    except ValueError as e:
        print(f"Error: {e}")
        print("Please ensure you have downloaded the correct FER2013 dataset.")
        exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}")
        exit(1)
    
    # Convert to numpy arrays
    X = np.array(pixels.tolist())
    y = np.array(emotions)
    
    # Reshape images to 48x48
    X = X.reshape(-1, 48, 48)
    
    # Split into train and test sets
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Save the processed data
    np.savez_compressed(
        'models/fer2013.npz',
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test
    )
    
    print("Dataset prepared and saved as fer2013.npz")

if __name__ == "__main__":
    prepare_data()
