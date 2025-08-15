from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense, BatchNormalization
from .base_model import EmotionModel

class CNNModel(EmotionModel):
    def build_model(self, input_shape, num_classes):
        model = Sequential([
            Conv2D(64, (3,3), activation='relu', input_shape=input_shape),
            BatchNormalization(),
            MaxPooling2D(2,2),
            Dropout(0.25),

            Conv2D(128, (3,3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D(2,2),
            Dropout(0.25),

            Flatten(),
            Dense(256, activation='relu'),
            Dropout(0.5),
            Dense(num_classes, activation='softmax')
        ])
        return model
