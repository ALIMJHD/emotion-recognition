from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from .base_model import EmotionModel

class MobileNetModel(EmotionModel):
    def build_model(self, input_shape, num_classes):
        base = MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
        for layer in base.layers[-30:]:
            layer.trainable = True
        x = GlobalAveragePooling2D()(base.output)
        x = Dropout(0.4)(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        out = Dense(num_classes, activation='softmax')(x)
        return Model(inputs=base.input, outputs=out)
