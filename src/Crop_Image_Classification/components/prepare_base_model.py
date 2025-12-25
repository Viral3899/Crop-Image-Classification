import os
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import regularizers
from Crop_Image_Classification.config.configuration import PrepareBaseModelConfig


class PrepareBaseModel:
    def __init__(self, config: PrepareBaseModelConfig):
        self.config = config

    def get_base_model(self):
        # Using EfficientNetB4 - Better accuracy and efficiency than InceptionV3
        self.model = tf.keras.applications.EfficientNetB4(
            include_top=self.config.params_include_top,
            weights=self.config.params_weights,
            input_shape=self.config.params_image_size
        )
        self.save_model(path=self.config.base_model_path, model=self.model)

    @staticmethod
    def _prepare_full_model(model, classes, freeze_all, freeze_till, learning_rate):
        if freeze_all:
            for layer in model.layers:
                layer.trainable = False
        elif (freeze_till is not None) and (freeze_till > 0):
            for layer in model.layers[:-freeze_till]:
                layer.trainable = False

        # Enhanced architecture with GlobalAveragePooling and BatchNormalization
        x = tf.keras.layers.GlobalAveragePooling2D()(model.output)

        # First dense layer with batch normalization
        x = tf.keras.layers.Dense(
            units=1024,
            activation="relu",
            kernel_regularizer=regularizers.l2(0.01)
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.5)(x)

        # Second dense layer with batch normalization
        x = tf.keras.layers.Dense(
            units=512,
            activation="relu",
            kernel_regularizer=regularizers.l2(0.01)
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.4)(x)

        # Output layer
        prediction = tf.keras.layers.Dense(
            units=classes,
            activation="softmax"
        )(x)

        full_model = tf.keras.models.Model(
            inputs=model.input,
            outputs=prediction
        )

        # Using Adam optimizer with improved settings
        full_model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=learning_rate,
                beta_1=0.9,
                beta_2=0.999,
                epsilon=1e-07
            ),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
            metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=5, name='top_5_accuracy')]
        )

        full_model.summary()
        return full_model

    def update_base_model(self):
        self.full_model = self._prepare_full_model(
            model=self.model,
            classes=self.config.params_classes,
            freeze_all=True,
            freeze_till=None,
            learning_rate=self.config.params_learning_rate
        )

        self.save_model(path=self.config.updated_base_model_path,
                        model=self.full_model)

    @staticmethod
    def save_model(path: Path, model: tf.keras.Model):
        model.save(path)
