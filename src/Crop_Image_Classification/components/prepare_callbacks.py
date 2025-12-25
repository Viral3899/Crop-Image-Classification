import os
import urllib.request as request
from zipfile import ZipFile
import tensorflow as tf
import time
from Crop_Image_Classification.config.configuration import PrepareCallbacksConfig


class PrepareCallback:
    def __init__(self, config: PrepareCallbacksConfig):
        self.config = config

    @property
    def _create_tb_callbacks(self):
        timestamp = time.strftime("%Y-%m-%d-%H-%M-%S")
        tb_running_log_dir = os.path.join(
            self.config.tensorboard_root_log_dir,
            f"tb_logs_at_{timestamp}",
        )
        return tf.keras.callbacks.TensorBoard(log_dir=tb_running_log_dir)

    @property
    def _create_ckpt_callbacks(self):
        return tf.keras.callbacks.ModelCheckpoint(
            filepath=self.config.checkpoint_model_filepath,
            save_best_only=True,
            monitor='val_accuracy',
            mode='max',
            verbose=1
        )

    @property
    def _create_early_stopping_callback(self):
        """Early stopping to prevent overfitting"""
        return tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        )

    @property
    def _create_reduce_lr_callback(self):
        """Reduce learning rate when validation loss plateaus"""
        return tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )

    def get_tb_ckpt_callbacks(self):
        """Returns all callbacks including advanced ones"""
        return [
            self._create_tb_callbacks,
            self._create_ckpt_callbacks,
            self._create_early_stopping_callback,
            self._create_reduce_lr_callback
        ]