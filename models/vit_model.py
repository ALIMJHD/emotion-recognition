from vit_keras import vit
from tensorflow.keras.layers import Dropout, Dense
from tensorflow.keras.models import Model
from .base_model import EmotionModel

class ViTModel(EmotionModel):
    def build_model(self, input_shape, num_classes):
        base = vit.vit_b16(
            image_size=input_shape[0],
            pretrained=True,
            pretrained_top=False
        )
        for layer in base.layers:
            layer.trainable = True
        x = Dropout(0.4)(base.output)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        out = Dense(num_classes, activation='softmax')(x)
        return Model(inputs=base.input, outputs=out)
