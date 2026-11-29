import tensorflow as tf
import numpy as np
import keras
import matplotlib.pyplot as plt

# 1. Load your saved model
model_path = "flower_classifier_scratch.keras"
print(f"Loading model from {model_path}...")
model = keras.models.load_model(model_path)

# 2. Define the class names (Must match training order)
class_names = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']

def predict_url(image_url):
    print(f"Downloading image from: {image_url}...")
    
    # Download the image to a temporary file
    # fname=None allows the function to infer the filename from the URL
    image_path = tf.keras.utils.get_file(origin=image_url, fname=image_url.split('/')[-1])
    
    # Load and preprocess the image
    img = tf.keras.utils.load_img(
        image_path, target_size=(180, 180)
    )
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0) # Create a batch

    # Make prediction
    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0])

    # Print result
    predicted_class = class_names[np.argmax(score)]
    confidence = 100 * np.max(score)

    print(f"\n------------------------------------------------")
    print(f"Prediction: {predicted_class.upper()}")
    print(f"Confidence: {confidence:.2f}%")
    print(f"------------------------------------------------")

    # Show the image
    plt.imshow(img)
    plt.title(f"{predicted_class} ({confidence:.1f}%)")
    plt.axis("off")
    plt.show()

# --- TEST ZONE ---
# Used a TensorFlow hosted image to avoid 403/Permission errors
test_url = "https://nwdistrict.ifas.ufl.edu/nat/files/2020/08/Dandelion-flower-in-seed-Joseph-OBrien-USDA-Forest-Service-Bugwood.org_-1-scaled.jpg"

try:
    predict_url(test_url)
except Exception as e:
    print(f"Error: {e}")