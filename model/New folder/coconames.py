import json

# Update this path to your actual annotations file
json_path = "_annotations.coco.json"

# Load JSON file
with open(json_path, "r") as f:
    data = json.load(f)

# Extract class names
class_names = [category["name"] for category in data["categories"]]

# Save class names to a file
with open("coco.names", "w") as f:
    for class_name in class_names:
        f.write(class_name + "\n")

print("✅ Extracted class names and saved as `coco.names`!")
print("Class Names:", class_names)
