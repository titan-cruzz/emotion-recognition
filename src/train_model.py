import numpy as np
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D, BatchNormalization, RandomFlip, RandomRotation, RandomZoom
from keras.optimizers import Adam
from keras.callbacks import ModelCheckpoint, EarlyStopping

def create_model(input_shape=(48, 48, 1), num_classes=7):
    """
    Create a CNN model for emotion detection
    """
    model = Sequential([
        # First Convolution Block
        Conv2D(32, (3, 3), padding='same', activation='relu', input_shape=input_shape),
        BatchNormalization(),
        Conv2D(32, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Second Convolution Block
        Conv2D(64, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        Conv2D(64, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Third Convolution Block
        Conv2D(128, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        Conv2D(128, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Flatten and Dense Layers
        Flatten(),
        Dense(1024, activation='relu'),
        BatchNormalization(),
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
    Load and preprocess the FER2013 dataset
    """
    # Load the data
    data = np.load('models/fer2013.npz')
    x_train, y_train = data['x_train'], data['y_train']
    x_test, y_test = data['x_test'], data['y_test']

    # Normalize the data
    x_train = x_train.astype('float32') / 255.
    x_test = x_test.astype('float32') / 255.

    # Reshape for CNN input
    x_train = x_train.reshape(x_train.shape[0], 48, 48, 1)
    x_test = x_test.reshape(x_test.shape[0], 48, 48, 1)

    # Convert class vectors to binary class matrices
    y_train = tf.keras.utils.to_categorical(y_train, 7)
    y_test = tf.keras.utils.to_categorical(y_test, 7)

    return (x_train, y_train), (x_test, y_test)

def train_model():
    """
    Train the emotion detection model
    """
    # Load the processed data
    data = np.load('models/fer2013.npz')
    x_train, y_train = data['x_train'], data['y_train']
    x_test, y_test = data['x_test'], data['y_test']
    
    # Reshape for CNN input
    x_train = x_train.reshape(-1, 48, 48, 1)
    x_test = x_test.reshape(-1, 48, 48, 1)
    
    # Convert labels to categorical
    y_train = tf.keras.utils.to_categorical(y_train, num_classes=7)
    y_test = tf.keras.utils.to_categorical(y_test, num_classes=7)
    
    # Create and compile model
    model = create_model()
    
    # Create data augmentation layer
    data_augmentation = Sequential([
        RandomFlip("horizontal"),
        RandomRotation(0.2),
        RandomZoom(0.2),
    ])
    
    # Add augmentation to the model
    model_with_augmentation = Sequential([
        data_augmentation,
        model
    ])
    
    # Compile the model
    model_with_augmentation.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Train the model
    batch_size = 32
    epochs = 1
    
    # Callbacks
    checkpoint = ModelCheckpoint(
        'models/emotion_model_best.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stopping = EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True
    )
    
    # Train the model with data augmentation
    history = model_with_augmentation.fit(
        x_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(x_test, y_test),
        callbacks=[checkpoint, early_stopping]
    )
    
    # Save the final model
    model.save('models/emotion_model.h5')

if __name__ == "__main__":
    train_model()
