import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

def predict(model_path, img_path, class_names, img_size=(96, 96), color_mode='rgb'):
    model = tf.keras.models.load_model(model_path)
    img = image.load_img(img_path, target_size=img_size, color_mode=color_mode)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)[0]
    top_idx = np.argmax(preds)

    print(f"\n🎯 Predicted Emotion: {class_names[top_idx]} ({preds[top_idx]:.2%} confidence)\n")
    print("📊 Class Confidences:")
    for i, class_name in enumerate(class_names):
        print(f"- {class_name:10}: {preds[i]:.2%}")
