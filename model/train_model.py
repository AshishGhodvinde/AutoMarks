import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
import os
from cnn_model import HandwrittenDigitRecognizer

def load_mnist_data():
    """
    Load and preprocess MNIST dataset for training.
    
    Returns:
        x_train, y_train, x_test, y_test: Preprocessed MNIST data
    """
    # Load MNIST dataset
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    
    # Preprocess the data
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # Add channel dimension
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)
    
    # Convert labels to categorical
    y_train = keras.utils.to_categorical(y_train, 10)
    y_test = keras.utils.to_categorical(y_test, 10)
    
    print(f"Training data shape: {x_train.shape}")
    print(f"Test data shape: {x_test.shape}")
    
    return x_train, y_train, x_test, y_test

def create_custom_digit_samples():
    """
    Create custom digit samples for demonstration.
    This generates simple synthetic digits for basic testing.
    
    Returns:
        samples: Generated digit samples
        labels: Corresponding labels
    """
    samples = []
    labels = []
    
    # Create simple synthetic digits
    for digit in range(10):
        for _ in range(100):  # 100 samples per digit
            # Create a blank image
            img = np.zeros((28, 28), dtype=np.float32)
            
            # Add simple digit patterns (very basic)
            if digit == 0:
                cv2.circle(img, (14, 14), 8, 1, -1)
                cv2.circle(img, (14, 14), 4, 0, -1)
            elif digit == 1:
                cv2.line(img, (14, 4), (14, 24), 1, 2)
                cv2.line(img, (10, 4), (14, 8), 1, 1)
            elif digit == 2:
                cv2.line(img, (4, 4), (24, 4), 1, 2)
                cv2.line(img, (24, 4), (24, 14), 1, 2)
                cv2.line(img, (24, 14), (4, 14), 1, 2)
                cv2.line(img, (4, 14), (4, 24), 1, 2)
                cv2.line(img, (4, 24), (24, 24), 1, 2)
            elif digit == 3:
                cv2.line(img, (4, 4), (24, 4), 1, 2)
                cv2.line(img, (24, 4), (24, 24), 1, 2)
                cv2.line(img, (4, 14), (24, 14), 1, 2)
                cv2.line(img, (4, 24), (24, 24), 1, 2)
            elif digit == 4:
                cv2.line(img, (4, 4), (4, 14), 1, 2)
                cv2.line(img, (4, 14), (24, 14), 1, 2)
                cv2.line(img, (24, 4), (24, 24), 1, 2)
            elif digit == 5:
                cv2.line(img, (24, 4), (4, 4), 1, 2)
                cv2.line(img, (4, 4), (4, 14), 1, 2)
                cv2.line(img, (4, 14), (24, 14), 1, 2)
                cv2.line(img, (24, 14), (24, 24), 1, 2)
                cv2.line(img, (24, 24), (4, 24), 1, 2)
            elif digit == 6:
                cv2.circle(img, (14, 14), 10, 1, 2)
                cv2.line(img, (14, 14), (14, 24), 1, 2)
            elif digit == 7:
                cv2.line(img, (4, 4), (24, 4), 1, 2)
                cv2.line(img, (24, 4), (14, 24), 1, 2)
            elif digit == 8:
                cv2.circle(img, (14, 10), 6, 1, 2)
                cv2.circle(img, (14, 18), 6, 1, 2)
            elif digit == 9:
                cv2.circle(img, (14, 14), 10, 1, 2)
                cv2.line(img, (14, 4), (14, 14), 1, 2)
            
            # Add some noise
            noise = np.random.normal(0, 0.1, img.shape)
            img = np.clip(img + noise, 0, 1)
            
            samples.append(img)
            labels.append(digit)
    
    samples = np.array(samples)
    labels = keras.utils.to_categorical(labels, 10)
    
    # Add channel dimension if missing
    if len(samples.shape) == 3:
        samples = np.expand_dims(samples, axis=-1)
    
    return samples, labels

def train_digit_model(use_mnist=True, model_save_path='model/model.h5'):
    """
    Train the digit recognition model.
    
    Args:
        use_mnist: Whether to use MNIST dataset or synthetic data
        model_save_path: Path to save the trained model
    """
    print("Starting digit recognition model training...")
    
    # Create recognizer
    recognizer = HandwrittenDigitRecognizer()
    recognizer.model_path = model_save_path
    
    # Load data
    if use_mnist:
        print("Using MNIST dataset...")
        x_train, y_train, x_test, y_test = load_mnist_data()
    else:
        print("Using synthetic digit data...")
        x_train, y_train = create_custom_digit_samples()
        # Split into train/test
        split_idx = int(0.8 * len(x_train))
        x_val = x_train[split_idx:]
        y_val = y_train[split_idx:]
        x_train = x_train[:split_idx]
        y_train = y_train[:split_idx]
    
    # Train the model
    print("Training model...")
    history = recognizer.model.fit(
        x_train, y_train,
        epochs=10,  # Reduced for faster training
        batch_size=128,
        validation_split=0.2,
        verbose=1
    )
    
    # Save the model
    recognizer.save_model(model_save_path)
    
    # Evaluate the model
    print("Evaluating model...")
    test_loss, test_acc = recognizer.model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")
    
    return recognizer, history

def quick_train_demo():
    """
    Quick training demo using MNIST data.
    """
    print("Running MNIST training...")
    
    # Create model directory if it doesn't exist
    os.makedirs('model', exist_ok=True)
    
    # Train with MNIST data (better accuracy)
    recognizer, history = train_digit_model(use_mnist=True)
    
    print("Training completed! Model saved to model/model.h5")
    return recognizer

if __name__ == "__main__":
    # Run training with MNIST
    recognizer = quick_train_demo()
    
    # Test with a sample
    print("\nTesting with a sample digit...")
    sample = np.random.rand(28, 28) * 255
    sample = sample.astype(np.uint8)
    
    try:
        prediction, confidence = recognizer.predict_digit(sample)
        print(f"Predicted digit: {prediction}, Confidence: {confidence:.4f}")
    except Exception as e:
        print(f"Prediction failed: {e}")
        print("Model needs proper training with real digit data.")
