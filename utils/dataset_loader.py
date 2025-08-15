from tensorflow.keras.preprocessing.image import ImageDataGenerator

def get_generators(train_dir, test_dir, image_size, color_mode='rgb'):
    train_aug = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        zoom_range=0.2,
        shear_range=0.2,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    test_aug = ImageDataGenerator(rescale=1./255)

    train_gen = train_aug.flow_from_directory(
        train_dir, target_size=image_size, color_mode=color_mode,
        class_mode='categorical', batch_size=64)

    test_gen = test_aug.flow_from_directory(
        test_dir, target_size=image_size, color_mode=color_mode,
        class_mode='categorical', batch_size=64)

    return train_gen, test_gen
