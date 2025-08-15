from models.cnn_model import CNNModel
from models.mobilenet_model import MobileNetModel
from models.vit_model import ViTModel
from utils.dataset_loader import get_generators
from utils.plotter import plot_training
from train.trainer import train_model
from data.download_kaggle_dataset import download_fer2013
import os

if __name__ == "__main__":
    dataset_path = download_fer2013()
    train_dir = os.path.join(dataset_path, 'train')
    test_dir = os.path.join(dataset_path, 'test')

    model_type = "vit"  # Change to "cnn" or "mobilenet"

    if model_type == "cnn":
        image_size = (48, 48)
        color_mode = 'grayscale'
        model = CNNModel().build_model((48, 48, 1), 7)
    elif model_type == "mobilenet":
        image_size = (96, 96)
        color_mode = 'rgb'
        model = MobileNetModel().build_model((96, 96, 3), 7)
    elif model_type == "vit":
        image_size = (224, 224)
        color_mode = 'rgb'
        model = ViTModel().build_model((224, 224, 3), 7)

    train_gen, test_gen = get_generators(train_dir, test_dir, image_size, color_mode)
    history = train_model(model, train_gen, test_gen)
    plot_training(history)
    model.save(f"{model_type}_emotion_model.h5")
