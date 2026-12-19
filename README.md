# 🌿 Plant Disease Classifier

An image classifier that detects plant leaf diseases across **38 classes** (crop + condition), built with TensorFlow/Keras using transfer learning (MobileNetV2).

**Test accuracy: 97.51%**

## Dataset

[PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset): 54,305 colour leaf images, 38 classes (e.g. `Tomato___Late_blight`, `Apple___healthy`).

Stratified split: 70% train (38,013) / 15% validation (8,146) / 15% test (8,146).

## Approach

1. **Baseline CNN** trained from scratch (3 conv blocks) as a reference point.
2. **MobileNetV2** (ImageNet weights) with a frozen base and a new classification head.
3. **Fine-tuning** of the last 30 layers of MobileNetV2 with a low learning rate (1e-5).

Input images are resized to 224×224. Preprocessing (`preprocess_input`) is built into the model, so it accepts raw 0–255 pixel values.

## Results

| Model | Accuracy |
|---|---|
| Baseline CNN | 87.52% (test) |
| MobileNetV2, frozen base | ~95.8% (validation) |
| MobileNetV2, fine-tuned | **97.51% (test)** |

![Training curves](images/training_curves.png)

*Validation curves for the baseline CNN and the frozen MobileNetV2 (before fine-tuning). Fine-tuning further improved validation accuracy from ~95.8% to ~97.4%.*

On the test set: macro F1 = 0.965, weighted F1 = 0.975.

## Error analysis

Most mistakes are between visually similar diseases on the same crop:

- **Corn:** Northern Leaf Blight ↔ Cercospora/Gray leaf spot
- **Tomato:** Early blight ↔ Late blight, Spider mites ↔ Target Spot, Bacterial spot ↔ Septoria leaf spot
- **Potato Late blight → Tomato Late blight:** the disease is recognised, but the crop is confused.

Weakest classes (F1): Corn Gray leaf spot 0.80, Tomato Early blight 0.85, Potato healthy 0.86 (only 152 images in the dataset).

## Limitations

- PlantVillage images are taken in lab conditions (single leaf, plain background), so accuracy on real-world field photos will likely be lower.
- Classes are imbalanced (152 to 5,507 images per class).
- The split is random per image, so near-duplicate photos of the same leaf may appear in both train and test, which can inflate the scores.
- The model always outputs one of the 38 classes with high confidence, even for non-leaf images or unseen conditions (there is no "unknown" option).

## Try the model

```python
import json
import numpy as np
from tensorflow import keras

model = keras.models.load_model("model/plant_disease_model.keras")
classes = json.load(open("model/class_names.json"))

def predict(path, k=3):
    img = keras.utils.load_img(path, target_size=(224, 224))
    x = np.expand_dims(keras.utils.img_to_array(img), 0)  # raw pixels, no /255
    probs = model.predict(x, verbose=0)[0]
    for i in probs.argsort()[::-1][:k]:
        print(f"{classes[i]}: {probs[i]*100:.1f}%")

predict("leaf.jpg")
```

## Files

- `plant-ai-model.ipynb`: full training and evaluation notebook (run on Kaggle with GPU)
- `model/plant_disease_model.keras`: trained model
- `model/class_names.json`: class labels (index → name)
- `images/training_curves.png`: validation accuracy curves

**Live demo:**
[Try it on Hugging Face Spaces](https://huggingface.co/spaces/LamyaOmar90/plant-disease-classifier)
