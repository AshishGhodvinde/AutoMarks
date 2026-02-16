import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import cv2
import os

class HandwrittenDigitRecognizer:
    def __init__(self, model_path=None):
        """
        Initialize the handwritten digit recognizer.
        
        Args:
            model_path: Path to saved model file
        """
        self.model = None
        self.model_path = model_path
        self.input_shape = (28, 28, 1)
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            self.build_model()
    
    def build_model(self):
        """
        Build the CNN model for digit recognition.
        """
        self.model = keras.Sequential([
            # Input layer
            layers.Input(shape=self.input_shape),
            
            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Flatten and dense layers
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Output layer (10 classes for digits 0-9)
            layers.Dense(10, activation='softmax')
        ])
        
        # Compile the model
        self.model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("Model built successfully!")
        self.model.summary()
    
    def train_model(self, x_train, y_train, x_val=None, y_val=None, epochs=20, batch_size=128):
        """
        Train the CNN model.
        
        Args:
            x_train: Training images
            y_train: Training labels (one-hot encoded)
            x_val: Validation images
            y_val: Validation labels (one-hot encoded)
            epochs: Number of training epochs
            batch_size: Batch size for training
        """
        # Data augmentation
        datagen = keras.preprocessing.image.ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            fill_mode='nearest'
        )
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5),
            keras.callbacks.ModelCheckpoint(
                self.model_path if self.model_path else 'model.h5',
                save_best_only=True
            )
        ]
        
        # Train the model
        history = self.model.fit(
            datagen.flow(x_train, y_train, batch_size=batch_size),
            epochs=epochs,
            validation_data=(x_val, y_val) if x_val is not None else None,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def save_model(self, path):
        """
        Save the trained model.
        
        Args:
            path: Path to save the model
        """
        self.model.save(path)
        print(f"Model saved to {path}")
    
    def load_model(self, path):
        """
        Load a trained model.
        
        Args:
            path: Path to the saved model
        """
        self.model = keras.models.load_model(path)
        print(f"Model loaded from {path}")
    
    def preprocess_digit(self, digit_image):
        """
        Preprocess a digit image for prediction.
        
        Args:
            digit_image: Image containing a single digit
            
        Returns:
            processed_image: Preprocessed image ready for prediction
        """
        # Ensure grayscale
        if len(digit_image.shape) == 3:
            digit_image = cv2.cvtColor(digit_image, cv2.COLOR_BGR2GRAY)
        
        # Resize to 28x28
        digit_image = cv2.resize(digit_image, (28, 28), interpolation=cv2.INTER_AREA)
        
        # Normalize pixel values
        digit_image = digit_image.astype('float32') / 255.0
        
        # Invert if needed (MNIST uses white digits on black background)
        if np.mean(digit_image) > 0.5:
            digit_image = 1 - digit_image
        
        # Add channel dimension
        digit_image = np.expand_dims(digit_image, axis=-1)
        
        # Add batch dimension
        digit_image = np.expand_dims(digit_image, axis=0)
        
        return digit_image
    
    def predict_digit(self, digit_image):
        """
        Predict the digit in the given image.
        
        Args:
            digit_image: Image containing a single digit
            
        Returns:
            prediction: Predicted digit (0-9)
            confidence: Prediction confidence
        """
        if self.model is None:
            raise ValueError("Model not loaded or built")
        
        # Preprocess the image
        processed_image = self.preprocess_digit(digit_image)
        
        # Make prediction
        predictions = self.model.predict(processed_image, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        return predicted_class, confidence
    
    def predict_multiple_digits(self, digit_images):
        """
        Predict multiple digits.
        
        Args:
            digit_images: List of digit images
            
        Returns:
            predictions: List of predicted digits
            confidences: List of prediction confidences
        """
        predictions = []
        confidences = []
        
        for digit_image in digit_images:
            pred, conf = self.predict_digit(digit_image)
            predictions.append(pred)
            confidences.append(conf)
        
        return predictions, confidences

def create_dummy_model():
    """
    Create a simple trained model for demonstration purposes.
    This creates a model that can recognize basic digit patterns.
    """
    recognizer = HandwrittenDigitRecognizer()
    
    # Create some dummy training data (in real use, you'd use MNIST or custom dataset)
    # For demo purposes, we'll create a simple model that can be trained later
    print("Created model skeleton. Train with actual digit data for best results.")
    
    return recognizer

def load_or_create_model(model_path='model/model.h5'):
    """
    Load existing model or create a new one.
    
    Args:
        model_path: Path to the model file
        
    Returns:
        recognizer: HandwrittenDigitRecognizer instance
    """
    if os.path.exists(model_path):
        print(f"Loading existing model from {model_path}")
        return HandwrittenDigitRecognizer(model_path)
    else:
        print(f"No model found at {model_path}. Creating new model.")
        print("Note: For best results, train the model with actual digit data.")
        return HandwrittenDigitRecognizer()
