import tensorflow as tf
from google.protobuf import text_format
from tensorflow.python.framework import graph_io
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

# Load the frozen inference graph
FROZEN_PB_PATH = "frozen_inference_graph.pb"  # Update with your actual path
PBTXT_OUTPUT_PATH = "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"

# Load the model
def load_frozen_graph(pb_path):
    with tf.io.gfile.GFile(pb_path, "rb") as f:
        graph_def = tf.compat.v1.GraphDef()
        graph_def.ParseFromString(f.read())
    return graph_def

# Convert to .pbtxt format
def save_pbtxt(graph_def, pbtxt_path):
    with tf.io.gfile.GFile(pbtxt_path, "w") as f:
        f.write(text_format.MessageToString(graph_def))
    print(f"✅ Model architecture saved as {pbtxt_path}")

# Run conversion
graph_def = load_frozen_graph(FROZEN_PB_PATH)
save_pbtxt(graph_def, PBTXT_OUTPUT_PATH)
