import numpy as np
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from keras.optimizers import Adam
from keras.callbacks import ModelCheckpoint, EarlyStopping

def create_model(input_shape=(48, 48, 1), num_classes=7):
    """
    Constructs the CNN architecture for facial emotion recognition.
    
    The network consists of convolutional layers for feature extraction,
    followed by dense layers for classification. Architecture includes:
    - Convolutional layers with ReLU activation
    - Max pooling for spatial dimension reduction
    - Dropout layers to prevent overfitting
    - Dense layers for final classification
    """
    model = Sequential([
        # Feature extraction layers
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D(pool_size=(2, 2)),
        
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        
        # Classification layers
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

def load_fer2013():
    """
    Loads and preprocesses the FER2013 dataset for training.
    Returns normalized and reshaped training and testing sets.
    """
    data = np.load('models/fer2013.npz')
    x_train, y_train = data['x_train'], data['y_train']
    x_test, y_test = data['x_test'], data['y_test']

    x_train = x_train.astype('float32') / 255.
    x_test = x_test.astype('float32') / 255.

    x_train = x_train.reshape(x_train.shape[0], 48, 48, 1)
    x_test = x_test.reshape(x_test.shape[0], 48, 48, 1)

    y_train = tf.keras.utils.to_categorical(y_train, 7)
    y_test = tf.keras.utils.to_categorical(y_test, 7)

    return (x_train, y_train), (x_test, y_test)

def train_model():
    """
    Handles the model training process, including data preparation,
    model compilation, and training execution.
    """
    # Prepare training and test data
    data = np.load('models/fer2013.npz')
    x_train = data['x_train'].reshape(-1, 48, 48, 1) / 255.0
    x_test = data['x_test'].reshape(-1, 48, 48, 1) / 255.0
    
    # Convert to one-hot encoded labels
    y_train = tf.keras.utils.to_categorical(data['y_train'], 7)
    y_test = tf.keras.utils.to_categorical(data['y_test'], 7)
    
    # Initialize and compile model
    model = create_model()
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Model checkpointing configuration
    checkpoint = ModelCheckpoint(
        'models/emotion_model_best.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    # Early stopping to prevent overfitting
    early_stopping = EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True
    )
    
    print("Initiating model training...")
    model.fit(
        x_train, y_train,
        batch_size=32,
        epochs=20,
        validation_data=(x_test, y_test),
        callbacks=[checkpoint, early_stopping]
    )
    
    # Save trained model
    model.save('models/emotion_model.h5')
    print("Model training completed successfully")

if __name__ == "__main__":
    train_model()
