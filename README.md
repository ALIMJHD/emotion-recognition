# Facial Emotion Recognition using Deep Learning

This project is a Bachelor's thesis by **Ali Mujahid**, a BS Computer Science student. It implements facial emotion recognition using three types of models:

- ✅ Convolutional Neural Network (CNN)
- ✅ Transfer Learning with MobileNetV2
- ✅ Vision Transformer (ViT)

---

## 📊 Model Performance

Below are the training vs validation accuracy graphs for each model:

### 🧠 CNN Model
![CNN Accuracy](assets/CNN.png)

### 🔄 Transfer Learning (MobileNetV2)
![Transfer Learning Accuracy](assets/transfer_learning_performance.png)

### 👁️ Vision Transformer (ViT)
![ViT Accuracy](assets/vit_performance.png)

---

## 🚀 How to Use This Repository

1. 📥 **Download FER2013 Dataset** (automatically handled by the script using KaggleHub).
2. 🧠 **Select the Model** you want to train (`cnn`, `mobilenet`, or `vit`) in `main.py`:
    ```python
    model_type = "vit"  # or "cnn", "mobilenet"
    ```
3. 🏋️ **Run the Training Script**:
    ```bash
    python main.py
    ```
4. 💾 **Trained models** will be saved as `.h5` files in the root directory.
5. 🔍 **Make Predictions** using `inference/predict.py` by calling the `predict()` function with a test image path.

---

## 🧰 Requirements

Install dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

---

## 🤖 Author

**Ali Mujahid**  
BS Computer Science 
The University of Agriculture, Peshawar
Email: alimojahid.pk@gmail.com 