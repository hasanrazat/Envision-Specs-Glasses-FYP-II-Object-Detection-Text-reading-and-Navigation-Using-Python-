import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

def freeze_graph_from_h5(h5_model_path, output_pb_path):
    # Load the Keras model
    model = tf.keras.models.load_model(h5_model_path)
    
    # Convert Keras model to a ConcreteFunction
    full_model = tf.function(lambda x: model(x))
    concrete_func = full_model.get_concrete_function(
        tf.TensorSpec(model.inputs[0].shape, model.inputs[0].dtype)
    )

    # Convert variables to constants
    frozen_func = convert_variables_to_constants_v2(concrete_func)
    frozen_graph_def = frozen_func.graph.as_graph_def()

    # Save frozen graph to .pb file
    with tf.io.gfile.GFile(output_pb_path, "wb") as f:
        f.write(frozen_graph_def.SerializeToString())

    print(f"Frozen model saved as {output_pb_path}")

# Convert and save
freeze_graph_from_h5("New_Model1.h5", "frozen_inference_graph.pb")
