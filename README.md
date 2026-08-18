# 🐶🐱 Dog vs Cat Classification Using Transfer Learning

A deep learning project that classifies images as either **Dog** or **Cat** using Transfer Learning with a pre-trained MobileNetV2 feature-extraction model.

The project downloads the Dog vs Cat dataset from Kaggle, preprocesses and resizes the images, normalizes pixel values, trains a lightweight classification model, evaluates its performance, and supports predictions on custom image files.

---

## 🚀 Features

### Core Functionality

- Binary image classification.
- Classifies images as Dog or Cat.
- Uses the Kaggle Dogs vs Cats dataset.
- Downloads the dataset using the Kaggle API.
- Extracts compressed dataset files.
- Uses 25,000 training images from the dataset.
- Contains 12,500 dog images and 12,500 cat images.
- Resizes images to `224 × 224` pixels.
- Converts images to RGB format.
- Normalizes pixel values from `0–255` to `0–1`.
- Uses Transfer Learning with MobileNetV2.
- Freezes the pre-trained feature-extraction layers.
- Adds a trainable Dense classification layer.
- Evaluates the model using test accuracy and test loss.
- Supports prediction using custom image files.
- Displays the input image before prediction.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | TensorFlow, Keras |
| Transfer Learning Model | MobileNetV2 |
| Dataset | Kaggle Dogs vs Cats |
| Image Processing | OpenCV, PIL/Pillow |
| Data Processing | NumPy |
| Visualization | Matplotlib |
| Development Environment | Google Colab, Jupyter Notebook |
| Dataset Download | Kaggle API |

---

## 📂 Dataset

The project uses the Dogs vs Cats dataset from Kaggle.

The dataset is downloaded using the Kaggle API:

```bash
kaggle competitions download -c dogs-vs-cats
```

### Dataset Details

| Property | Value |
|---|---:|
| Total Training Images | 25,000 |
| Dog Images | 12,500 |
| Cat Images | 12,500 |
| Images Used in Project | 2,000 |
| Training Images Used | 1,600 |
| Testing Images Used | 400 |
| Image Dimensions | 224 × 224 pixels |
| Image Format | RGB |
| Number of Classes | 2 |

> **Note:** The original dataset contains 25,000 training images. This project uses a subset of 2,000 images after resizing for training and evaluation.

### Class Labels

| Label | Classification |
|---:|---|
| `0` | Cat |
| `1` | Dog |

---

## 🏗️ System Architecture

```text
Dog or Cat Image
        │
        ▼
Image Loading
        │
        ▼
Resize to 224 × 224
        │
        ▼
Convert to RGB
        │
        ▼
Pixel Normalization
        │
        ▼
Pre-trained MobileNetV2
Feature Extractor
        │
        ▼
1280 Feature Vector
        │
        ▼
Dense Layer
2 Output Neurons
        │
        ▼
Predicted Class
Cat or Dog
```

---

## 🧪 Working Principle

The project follows these steps:

1. Install the Kaggle library.
2. Configure the Kaggle API credentials.
3. Download the Dogs vs Cats dataset.
4. Extract the compressed dataset files.
5. Inspect the image filenames.
6. Count the number of dog and cat images.
7. Import required dependencies.
8. Display sample dog and cat images.
9. Resize selected images to `224 × 224` pixels.
10. Convert images to RGB format.
11. Assign labels to the images:
    - `0`: Cat
    - `1`: Dog
12. Convert the resized images into NumPy arrays.
13. Split the dataset into training and testing sets.
14. Normalize image pixel values by dividing by 255.
15. Load a pre-trained MobileNetV2 feature-extraction model from TensorFlow Hub.
16. Freeze the pre-trained MobileNetV2 layers.
17. Add a Dense output layer with two neurons.
18. Compile the model using the Adam optimizer.
19. Train the model for 5 epochs.
20. Evaluate the model using the test dataset.
21. Load a custom image for prediction.
22. Preprocess the custom image.
23. Predict whether the image represents a Cat or Dog.

---

## 🧠 Transfer Learning Architecture

The project uses MobileNetV2 as a pre-trained feature extractor.

```text
Input Image
224 × 224 × 3
        │
        ▼
Pre-trained MobileNetV2
        │
        ▼
Feature Vector
1280 Features
        │
        ▼
Dense Layer
2 Output Classes
        │
        ▼
Cat or Dog
```

### MobileNetV2 Configuration

```python
import tensorflow_hub as hub

mobilenet_model = (
    "https://tfhub.dev/google/tf2-preview/mobilenet_v2/"
    "feature_vector/4"
)

pretrained_model = hub.KerasLayer(
    mobilenet_model,
    input_shape=(224, 224, 3),
    trainable=False
)
```

The MobileNetV2 feature extractor contains:

- Total parameters: `2,257,984`.
- Trainable parameters in the output layer: `2,562`.
- Non-trainable parameters: `2,257,984`.
- Output feature vector size: `1280`.

---

## 🧱 Model Configuration

The final classification model is built using:

```python
num_of_classes = 2

model = tf.keras.Sequential([
    pretrained_model,
    tf.keras.layers.Dense(num_of_classes)
])
```

### Model Parameters

| Parameter | Configuration |
|---|---|
| Input Shape | `(224, 224, 3)` |
| Feature Extractor | MobileNetV2 |
| Feature Vector Size | 1280 |
| Output Layer | Dense |
| Number of Output Neurons | 2 |
| Trainable Layers | Output Dense layer |
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Output Type | Logits |
| Training Epochs | 5 |

The model uses logits during training, so the loss function is configured with:

```python
tf.keras.losses.SparseCategoricalCrossentropy(
    from_logits=True
)
```

---

## 🧩 Data Preprocessing

The original images are resized and converted into a consistent format.

```python
img = Image.open(img_path)
img = img.resize((224, 224))
img = img.convert("RGB")
img.save(new_img_path)
```

The images are then converted into NumPy arrays using OpenCV:

```python
dog_cat_images = np.asarray([
    cv2.imread(file)
    for file in files
])
```

### Pixel Normalization

Pixel values are scaled from `0–255` to `0–1`:

```python
X_train_scaled = X_train / 255
X_test_scaled = X_test / 255
```

### Preprocessing Pipeline

```text
Original Image
        │
        ▼
Resize to 224 × 224
        │
        ▼
Convert to RGB
        │
        ▼
Convert to NumPy Array
        │
        ▼
Normalize Pixel Values
        │
        ▼
MobileNetV2 Feature Extractor
```

---

## 🏷️ Label Creation

Image labels are created from the image filenames.

The dataset follows this naming format:

```text
cat.<number>.jpg
dog.<number>.jpg
```

Labels are assigned as follows:

```python
if label == "dog":
    labels.append(1)
else:
    labels.append(0)
```

### Label Mapping

```text
Cat → 0
Dog → 1
```

For the 2,000 selected images, the label distribution was:

| Label | Class | Image Count |
|---:|---|---:|
| `0` | Cat | 992 |
| `1` | Dog | 1,008 |

---

## 🔀 Train-Test Split

The dataset is divided into training and testing sets using an 80:20 split.

```python
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=2
)
```

### Dataset Split

| Dataset | Number of Images | Shape |
|---|---:|---|
| Complete Subset | 2,000 | `(2000, 224, 224, 3)` |
| Training Set | 1,600 | `(1600, 224, 224, 3)` |
| Testing Set | 400 | `(400, 224, 224, 3)` |

---

## 📊 Model Compilation

The model is compiled using the Adam optimizer and sparse categorical crossentropy loss.

```python
model.compile(
    optimizer="adam",
    loss=tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=True
    ),
    metrics=["acc"]
)
```

---

## 📈 Model Training

The model is trained for 5 epochs:

```python
model.fit(
    X_train_scaled,
    Y_train,
    epochs=5
)
```

### Training Results

| Epoch | Training Loss | Training Accuracy |
|---:|---:|---:|
| 1 | 0.2163 | 91.62% |
| 2 | 0.0746 | 97.56% |
| 3 | 0.0552 | 98.25% |
| 4 | 0.0417 | 98.94% |
| 5 | 0.0345 | 99.37% |

The model achieved a training accuracy of approximately **99.37%** after 5 epochs.

---

## 🧪 Model Evaluation

The trained model is evaluated using the testing dataset:

```python
score, acc = model.evaluate(
    X_test_scaled,
    Y_test
)

print("Test Loss =", score)
print("Test Accuracy =", acc)
```

### Evaluation Results

| Metric | Result |
|---|---:|
| Test Loss | 0.0812 |
| Test Accuracy | 97.75% |
| Test Images | 400 |

The model achieved a test accuracy of approximately **97.75%** on 400 unseen images.

---

## 🔍 Prediction System

The project includes a predictive system that accepts the path of a custom dog or cat image.

### Prediction Process

```text
Custom Image
        │
        ▼
OpenCV Image Loading
        │
        ▼
Resize to 224 × 224
        │
        ▼
Pixel Normalization
        │
        ▼
Reshape to[1][3][224]
        │
        ▼
Trained Transfer Learning Model
        │
        ▼
Prediction Logits
        │
        ▼
Argmax
        │
        ▼
Cat or Dog
```

### Prediction Code

```python
input_image_path = input(
    "Path of the image to be predicted: "
)

input_image = cv2.imread(input_image_path)

cv2_imshow(input_image)

input_image_resize = cv2.resize(
    input_image,
    (224, 224)
)

input_image_scaled = input_image_resize / 255.0

image_reshaped = np.reshape(
    input_image_scaled,
[1][3][224]
)

input_prediction = model.predict(image_reshaped)

input_pred_label = np.argmax(input_prediction)

if input_pred_label == 0:
    print("The image represents a Cat")
else:
    print("The image represents a Dog")
```

### Example Predictions

```text
Input: dog.jpg
Prediction Label: 1
The image represents a Dog
```

```text
Input: cat.jpg
Prediction Label: 0
The image represents a Cat
```

---

## 📊 Results Summary

| Metric | Value |
|---|---:|
| Images Used | 2,000 |
| Training Images | 1,600 |
| Testing Images | 400 |
| Training Epochs | 5 |
| Final Training Accuracy | 99.37% |
| Test Accuracy | 97.75% |
| Test Loss | 0.0812 |
| Number of Classes | 2 |

The model demonstrates strong performance in distinguishing between dog and cat images using a relatively small training subset and a frozen MobileNetV2 feature extractor.

---

## 🧪 Testing and Evaluation

### Tests Conducted

- Kaggle API configuration.
- Dataset download verification.
- Dataset extraction verification.
- Image filename inspection.
- Dog and cat image count verification.
- Sample image visualization.
- Image resizing.
- RGB conversion.
- Label generation.
- Label distribution verification.
- NumPy array conversion.
- Image shape verification.
- Train-test split verification.
- Pixel normalization.
- Transfer Learning model creation.
- Neural Network training.
- Test loss evaluation.
- Test accuracy evaluation.
- Custom image prediction.

### Label Verification

```text
Cat Label: 0
Dog Label: 1
```

---

## 🎯 Benefits

- Uses Transfer Learning to reduce training time.
- Uses MobileNetV2 as an efficient feature extractor.
- Achieves high test accuracy with a small training subset.
- Requires only a lightweight trainable classification layer.
- Supports custom image prediction.
- Provides a simple and understandable image classification workflow.
- Demonstrates practical computer vision applications.
- Can be executed in Google Colab or Jupyter Notebook.
- Uses standard image preprocessing techniques.
- Suitable for educational deep learning projects.

---

## 🔮 Future Enhancements

Possible improvements include:

- Use the complete 25,000-image training dataset.
- Add image augmentation to improve generalization.
- Fine-tune selected MobileNetV2 layers.
- Compare MobileNetV2 with other pre-trained models, such as:
  - VGG16
  - ResNet50
  - InceptionV3
  - EfficientNet
- Add validation data during training.
- Implement early stopping.
- Add a confusion matrix.
- Include precision, recall, and F1-score.
- Add Grad-CAM visualizations for explainability.
- Build a web interface using Streamlit or Flask.
- Deploy the model as an API.
- Create a mobile application for image prediction.
- Add batch prediction for multiple images.
- Improve image preprocessing for different image formats and backgrounds.

---

## 📚 Learning Outcomes

Through this project, the following skills were developed:

- Transfer Learning using TensorFlow and Keras.
- MobileNetV2 feature extraction.
- Kaggle API usage.
- Dataset downloading and extraction.
- Image resizing.
- RGB image conversion.
- Pixel normalization.
- NumPy image array manipulation.
- Binary image classification.
- Train-test splitting.
- Neural Network model construction.
- Model compilation and training.
- Model evaluation.
- Custom image prediction.
- OpenCV image processing.
- TensorFlow Hub model integration.
- Applying deep learning to computer vision problems.

---

## 📁 Project Structure

```text
Dog-vs-Cat-Classification/
│
├── Dog-vs-Cat-Classification-Transfer-Learning.ipynb
└── README.md
```

---

## ⚙️ Installation

Install the required Python libraries:

```bash
pip install numpy matplotlib opencv-python pillow tensorflow tensorflow-hub kaggle jupyter
```

Start Jupyter Notebook:

```bash
jupyter notebook
```

You can also run the project directly in Google Colab.

---

## 🔐 Kaggle API Configuration

To download the dataset using the Kaggle API:

1. Create or access your Kaggle account.
2. Download the `kaggle.json` API credentials file.
3. Upload `kaggle.json` to your Google Colab environment.
4. Configure the Kaggle directory:

```bash
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

5. Download the dataset:

```bash
kaggle competitions download -c dogs-vs-cats
```

> **Security Note:** Do not commit `kaggle.json` to a public GitHub repository. Add it to `.gitignore`.

Example `.gitignore` entry:

```text
kaggle.json
```

---

## ▶️ How to Run

1. Open the notebook in Jupyter Notebook or Google Colab.
2. Install the required dependencies.
3. Configure the Kaggle API credentials.
4. Download and extract the Dogs vs Cats dataset.
5. Load and inspect the images.
6. Resize the selected images to `224 × 224`.
7. Create labels for cats and dogs.
8. Convert the images into NumPy arrays.
9. Split the data into training and testing sets.
10. Normalize the pixel values.
11. Load the pre-trained MobileNetV2 model.
12. Add the Dense classification layer.
13. Compile the model.
14. Train the model for 5 epochs.
15. Evaluate the model using the testing dataset.
16. Enter a custom image path when prompted.
17. View the predicted class.

---

## ⚠️ Important Notes

- The project uses the following label mapping:
  - `0`: Cat
  - `1`: Dog
- Images must be resized to `224 × 224` pixels.
- Input images must have three color channels.
- Pixel values must be normalized before prediction.
- The custom image should contain a clearly visible cat or dog.
- Model predictions may be affected by image quality, background, lighting, and image orientation.
- The model is intended for educational and research purposes.
- It should not be considered a complete production-grade animal recognition system without further validation.

---

## 📄 Conclusion

The Dog vs Cat Classification Using Transfer Learning project demonstrates how pre-trained deep learning models can be used for image classification.

The project uses a frozen MobileNetV2 feature extractor and a trainable Dense output layer to classify images into two categories: **Cat** and **Dog**. After resizing and normalizing the images, the model was trained for 5 epochs and achieved approximately **99.37% training accuracy** and **97.75% test accuracy** on a test set of 400 images.

The project also includes a custom prediction system that accepts an image path, preprocesses the image, and predicts whether it represents a cat or a dog. Overall, it provides practical experience with Transfer Learning, TensorFlow Hub, MobileNetV2, image preprocessing, model evaluation, and computer vision applications.
