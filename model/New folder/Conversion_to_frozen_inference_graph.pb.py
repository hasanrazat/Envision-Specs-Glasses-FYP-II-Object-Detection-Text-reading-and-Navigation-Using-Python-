import tensorflow as tf

# Load the Keras model
model = tf.keras.models.load_model("New_Model1.h5")

# Save it in TensorFlow's SavedModel format
model.save("saved_model", save_format="tf")

print("Model saved in SavedModel format!")
