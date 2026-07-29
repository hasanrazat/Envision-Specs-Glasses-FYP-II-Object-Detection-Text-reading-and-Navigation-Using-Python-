import tensorflow as tf
from tensorflow import keras

# Load the TensorFlow SavedModel
loaded = tf.saved_model.load("saved_model")

# Extract the inference function
inference_func = loaded.signatures["serving_default"]

# Get input shape from the function signature
input_shape = inference_func.inputs[0].shape[1:]  # Exclude batch size (None)
num_classes = inference_func.outputs[0].shape[-1]  # Number of output classes

# Manually define the model architecture (adjust as needed)
inputs = keras.Input(shape=input_shape, name="input_layer")
x = keras.layers.Conv2D(32, (3, 3), activation="relu")(inputs)
x = keras.layers.MaxPooling2D((2, 2))(x)
x = keras.layers.Flatten()(x)
x = keras.layers.Dense(128, activation="relu")(x)
outputs = keras.layers.Dense(num_classes, activation="softmax", name="output_layer")(x)

# Create the new Keras model
model = keras.Model(inputs=inputs, outputs=outputs)

# Load weights from the TensorFlow model
for layer in model.layers:
    try:
        layer_weights = loaded.variables  # Extract all TensorFlow weights
        layer.set_weights(layer_weights)
    except ValueError:
        print(f"Skipping {layer.name}, weights not found.")

# Save in Keras-compatible formats
model.save("New_Model1.h5")   # HDF5 format
model.save("New_Model1.keras")  # New Keras format

print("Model successfully rebuilt and saved!")
