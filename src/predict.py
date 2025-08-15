import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import os

def load_model(model_path='models/cat_dog_classifier.h5'):
    """Load the trained model"""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Please train the model first.")
    return tf.keras.models.load_model(model_path)

def preprocess_image(img_path, target_size=(150, 150)):
    """Load and preprocess the image for prediction"""
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0  # Normalize
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array, img

def predict_image(model, img_path):
    """Make prediction on a single image"""
    # Preprocess the image
    img_array, original_img = preprocess_image(img_path)
    
    # Make prediction
    prediction = model.predict(img_array)
    
    # Get class label and confidence
    class_label = 'Dog' if prediction[0][0] > 0.5 else 'Cat'
    confidence = prediction[0][0] if class_label == 'Dog' else 1 - prediction[0][0]
    
    # Display the image and prediction
    plt.figure(figsize=(6, 6))
    plt.imshow(original_img)
    plt.title(f'Prediction: {class_label} ({confidence:.2%} confidence)')
    plt.axis('off')
    plt.show()
    
    return class_label, confidence

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Predict cat or dog in an image')
    parser.add_argument('image_path', type=str, help='Path to the image file')
    parser.add_argument('--model', type=str, default='models/cat_dog_classifier.h5',
                       help='Path to the trained model')
    
    args = parser.parse_args()
    
    try:
        # Load the model
        model = load_model(args.model)
        
        # Make prediction
        label, confidence = predict_image(model, args.image_path)
        print(f"\nPrediction: {label} (Confidence: {confidence:.2%})")
        
    except Exception as e:
        print(f"Error: {str(e)}")
