"""
ECG Variational Autoencoder (VAE) with Adversarial Training
This script implements a VAE for ECG data with gender debiasing and LVEF prediction.
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import glob
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras import layers, keras

# GPU Configuration
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    tf.config.set_visible_devices(physical_devices[0], 'GPU')

from tensorflow.python.ops.numpy_ops import np_config

np_config.enable_numpy_behavior()

print('Packages imported successfully')


def parse_tfr_element(element):
    """Parse TFRecord element containing ECG data and metadata."""
    feature_description = {
        'ecgId': tf.io.FixedLenFeature([], tf.string),
        'sex': tf.io.FixedLenFeature([], tf.int64),
        'race': tf.io.FixedLenFeature([], tf.string),
        'LVH': tf.io.FixedLenFeature([], tf.int64),
        'death_target': tf.io.FixedLenFeature([], tf.int64),
        'age_target': tf.io.FixedLenFeature([], tf.int64),
        'reduced_LVEF': tf.io.FixedLenFeature([], tf.int64),
        'LVMi': tf.io.FixedLenFeature([], tf.float32),
        'ECG_LEAD_I': tf.io.FixedLenFeature([], tf.string),
        'ECG_LEAD_II': tf.io.FixedLenFeature([], tf.string),
        'ECG_LEAD_V1': tf.io.FixedLenFeature([], tf.string),
        'ECG_LEAD_V2': tf.io.FixedLenFeature([], tf.string),
        'ECG_LEAD_V3': tf.io.FixedLenFeature([], tf.string),
        'ECG_LEAD_V4': tf.io.FixedLenFeature([], tf.string),
        'ECG_LEAD_V5': tf.io.FixedLenFeature([], tf.string),
        'ECG_LEAD_V6': tf.io.FixedLenFeature([], tf.string)
    }

    content = tf.io.parse_single_example(element, feature_description)

    # Process ECG leads - normalize and center
    leads = []
    for lead_name in ['I', 'II', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']:
        lead = tf.io.parse_tensor(content[f'ECG_LEAD_{lead_name}'], tf.float32)
        lead = tf.cast(lead, tf.float32) / 2000.0
        lead = lead - tf.reduce_mean(lead)
        leads.append(lead)

    # Transformation matrix for orthogonal leads
    matrix = tf.constant([
        [0.38, -0.07, -0.13, 0.05, -0.01, 0.14, 0.06, 0.54],
        [-0.07, 0.93, 0.06, -0.02, -0.05, 0.06, -0.17, 0.13],
        [0.11, -0.23, -0.43, -0.06, -0.14, -0.20, -0.11, 0.31]
    ], dtype=tf.float32)

    ortho = tf.matmul(matrix, leads)

    return (
        tf.expand_dims([ortho[0], ortho[1], ortho[2]], axis=-1),
        content['ecgId'],
        content['sex'],
        content['LVH'],
        content['age_target'],
        content['reduced_LVEF'],
        content['death_target'],
        content['LVMi'],
        content['race']
    )


class Sampling(layers.Layer):
    """Sampling layer for VAE latent space."""

    def __init__(self, dropout_rate=0.1, **kwargs):
        super(Sampling, self).__init__(**kwargs)
        self.dropout_rate = dropout_rate

    def call(self, inputs, training=False):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))

        if training:
            epsilon = tf.keras.backend.dropout(epsilon, level=self.dropout_rate)

        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

    def get_config(self):
        config = super(Sampling, self).get_config()
        config.update({'dropout_rate': self.dropout_rate})
        return config


class VAE(tf.keras.Model):
    """Variational Autoencoder with adversarial debiasing and LVEF prediction."""

    def __init__(self, filters, window, units, activation, latent_units, dropout,
                 sampling_dropout, types, beta, discrim_units, discrim_dropout,
                 discrim_layers, batch_norm, discrim_activation, recon_scalar,
                 adv_scalar, lvef_scalar=500.0, **kwargs):
        super(VAE, self).__init__(**kwargs)

        self.encoder = self.build_encoder(filters, window, units, activation,
                                          latent_units, dropout, sampling_dropout)
        self.decoder = self.build_decoder(filters, window, units, activation,
                                          latent_units, dropout)

        self.adversarial_discriminator = self.build_adversarial_discriminator(
            latent_units, discrim_units, discrim_dropout, discrim_layers,
            batch_norm, discrim_activation
        )
        self.adversarial_discriminator.compile(
            optimizer=keras.optimizers.Adam(0.0001),
            loss='binary_crossentropy'
        )

        self.lvef_predictor = self.build_lvef_predictor(
            latent_units, discrim_units, discrim_dropout, discrim_layers,
            batch_norm, discrim_activation
        )
        self.lvef_predictor.compile(
            optimizer=keras.optimizers.Adam(0.0001),
            loss='binary_crossentropy'
        )

        self.beta = tf.Variable(beta, trainable=False)
        self.types = types
        self.recon_scalar = recon_scalar
        self.adv_scalar = adv_scalar
        self.lvef_scalar = lvef_scalar

        # Metrics
        self.total_loss_tracker = tf.keras.metrics.Mean(name="total_loss")
        self.reconstruction_loss_tracker = tf.keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = tf.keras.metrics.Mean(name="kl_loss")
        self.adversarial_loss_tracker = tf.keras.metrics.Mean(name="adversarial_loss")
        self.discriminator_loss_tracker = tf.keras.metrics.Mean(name="discriminator_loss")
        self.lvef_loss_tracker = tf.keras.metrics.Mean(name="lvef_loss")
        self.lvef_accuracy_tracker = tf.keras.metrics.BinaryAccuracy(name="lvef_accuracy")
        self.sex_accuracy_tracker = tf.keras.metrics.BinaryAccuracy(name="sex_accuracy")
        self.beta_tracker = tf.keras.metrics.Mean(name="beta")

    def build_encoder(self, filters, window, units, activation, latent_units, dropout, sampling_dropout):
        """Build encoder network."""
        encoder_inputs = layers.Input(shape=(3, 1200, 1))
        x = layers.Conv2D(filters, window, strides=2, padding="same", activation=activation)(encoder_inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(filters, window, strides=2, padding="same", activation=activation)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(filters * 2, window, strides=2, padding="same", activation=activation)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(filters * 2, window, strides=2, padding="same", activation=activation)(x)
        x = layers.Flatten()(x)
        x = layers.Dense(units * 4, kernel_regularizer='l2', activation=activation)(x)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(units, kernel_regularizer='l2')(x)

        z_mean = layers.Dense(latent_units, name="z_mean")(x)
        z_log_var = layers.Dense(latent_units, name="z_log_var")(x)
        z = Sampling(dropout_rate=sampling_dropout)([z_mean, z_log_var])

        return tf.keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")

    def build_decoder(self, filters, window, units, activation, latent_units, dropout):
        """Build decoder network."""
        latent_inputs = layers.Input(shape=(latent_units,))
        x = layers.Dense(units, kernel_regularizer='l2')(latent_inputs)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(3 * 300, kernel_regularizer='l2', activation=activation)(x)
        x = layers.Reshape((3, 300, 1))(x)
        x = layers.Conv2DTranspose(filters * 2, window, strides=(1, 1), padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2DTranspose(filters, window, strides=(1, 1), padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2DTranspose(int(filters / 2), window, strides=(1, 2), padding="same")(x)
        x = layers.BatchNormalization()(x)
        decoder_outputs = layers.Conv2DTranspose(1, window, strides=(1, 2), padding="same")(x)

        return tf.keras.Model(latent_inputs, decoder_outputs, name="decoder")

    def build_lvef_predictor(self, latent_units, predictor_units, predictor_dropout,
                             predictor_layers, batch_norm, predictor_activation):
        """Build LVEF predictor network."""
        input_layer = layers.Input(shape=(latent_units,))
        x = layers.Dense(predictor_units * 2 ** (predictor_layers - 1), activation=predictor_activation)(input_layer)

        if batch_norm:
            x = layers.BatchNormalization()(x)
        x = layers.Dropout(predictor_dropout)(x)

        for layer in range(1, predictor_layers):
            x = layers.Dense(predictor_units * 2 ** (predictor_layers - layer - 1), activation=predictor_activation)(x)
            if batch_norm:
                x = layers.BatchNormalization()(x)
            x = layers.Dropout(predictor_dropout)(x)

        output_layer = layers.Dense(1, activation='sigmoid')(x)
        return tf.keras.Model(inputs=input_layer, outputs=output_layer, name="lvef_predictor")

    def build_adversarial_discriminator(self, latent_units, discrim_units, discrim_dropout,
                                        discrim_layers, batch_norm, discrim_activation):
        """Build adversarial discriminator network."""
        input_layer = layers.Input(shape=(latent_units,))
        x = layers.Dense(discrim_units * 2 ** (discrim_layers - 1), activation=discrim_activation)(input_layer)

        if batch_norm:
            x = layers.BatchNormalization()(x)
        x = layers.Dropout(discrim_dropout)(x)

        for layer in range(1, discrim_layers):
            x = layers.Dense(discrim_units * 2 ** (discrim_layers - layer - 1), activation=discrim_activation)(x)
            if batch_norm:
                x = layers.BatchNormalization()(x)
            x = layers.Dropout(discrim_dropout)(x)

        output_layer = layers.Dense(1, activation='sigmoid')(x)
        return tf.keras.Model(inputs=input_layer, outputs=output_layer, name="discriminator")

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
            self.adversarial_loss_tracker,
            self.discriminator_loss_tracker,
            self.lvef_loss_tracker,
            self.sex_accuracy_tracker,
            self.lvef_accuracy_tracker,
            self.beta_tracker,
        ]

    def custom_loss(self, data, reconstruction):
        """Weighted reconstruction loss focusing on key ECG components."""
        qrs_weight = 10.0
        t_wave_weight = 15.0
        p_wave_weight = 20.0

        qrs_loss = tf.keras.losses.mse(data['qrs'], reconstruction['qrs'])
        t_wave_loss = tf.keras.losses.mse(data['t_wave'], reconstruction['t_wave'])
        p_wave_loss = tf.keras.losses.mse(data['p_wave'], reconstruction['p_wave'])

        reconstruction_loss = (qrs_weight * qrs_loss) + (t_wave_weight * t_wave_loss) + (p_wave_weight * p_wave_loss)
        return tf.reduce_mean(reconstruction_loss)

    def train_step(self, data):
        """Custom training step with adversarial training."""
        if isinstance(data, tuple):
            ecg, ids, sex, lvh, age, lvef, death_target, LVMi, race = data

        # Train VAE (encoder + decoder)
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(ecg)
            reconstruction = self.decoder(z)

            ecg_rescaled = tf.reshape(ecg * 2000.0, shape=(-1, 3, 1200, 1))
            reconstruction_rescaled = tf.reshape(reconstruction * 2000.0, shape=(-1, 3, 1200, 1))

            data_components = {
                'p_wave': ecg_rescaled[:, :, 225:475, :],
                'qrs': ecg_rescaled[:, :, 475:725, :],
                't_wave': ecg_rescaled[:, :, 725:975, :]
            }
            reconstruction_components = {
                'p_wave': reconstruction_rescaled[:, :, 225:475, :],
                'qrs': reconstruction_rescaled[:, :, 475:725, :],
                't_wave': reconstruction_rescaled[:, :, 725:975, :]
            }

            reconstruction_loss = self.custom_loss(data_components, reconstruction_components)
            reconstruction_loss = self.recon_scalar * reconstruction_loss

            sex = tf.reshape(sex, (-1, 1))
            sex_pred = self.adversarial_discriminator(z)
            adversarial_loss = keras.losses.binary_crossentropy(sex, sex_pred)
            adversarial_loss = self.adv_scalar * adversarial_loss

            lvef_binary = tf.reshape(lvef, (-1, 1))
            lvef_pred = self.lvef_predictor(z)
            lvef_loss = keras.losses.binary_crossentropy(lvef_binary, lvef_pred)
            lvef_loss = self.lvef_scalar * lvef_loss

            kl_loss = -0.5 * (1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            kl_loss = tf.reduce_mean(tf.reduce_sum(kl_loss, axis=1))

            total_loss = reconstruction_loss - adversarial_loss + lvef_loss + (self.beta * kl_loss)

        vae_weights = self.encoder.trainable_weights + self.decoder.trainable_weights
        grads = tape.gradient(total_loss, vae_weights)
        self.optimizer.apply_gradients(zip(grads, vae_weights))

        # Train gender discriminator
        self.adversarial_discriminator.trainable = True
        with tf.GradientTape() as tape_disc:
            z = tf.stop_gradient(z)
            sex_pred = self.adversarial_discriminator(z)
            discriminator_loss = keras.losses.binary_crossentropy(sex, sex_pred)

        grads_disc = tape_disc.gradient(discriminator_loss, self.adversarial_discriminator.trainable_weights)
        self.adversarial_discriminator.optimizer.apply_gradients(
            zip(grads_disc, self.adversarial_discriminator.trainable_weights)
        )

        # Train LVEF predictor
        self.lvef_predictor.trainable = True
        with tf.GradientTape() as tape_lvef:
            z = tf.stop_gradient(z)
            lvef_pred = self.lvef_predictor(z)
            lvef_predictor_loss = keras.losses.binary_crossentropy(lvef_binary, lvef_pred)

        grads_lvef = tape_lvef.gradient(lvef_predictor_loss, self.lvef_predictor.trainable_weights)
        self.lvef_predictor.optimizer.apply_gradients(
            zip(grads_lvef, self.lvef_predictor.trainable_weights)
        )

        # Update metrics
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        self.adversarial_loss_tracker.update_state(adversarial_loss)
        self.discriminator_loss_tracker.update_state(discriminator_loss)
        self.lvef_loss_tracker.update_state(lvef_loss)
        self.sex_accuracy_tracker.update_state(sex, sex_pred)
        self.lvef_accuracy_tracker.update_state(lvef_binary, lvef_pred)
        self.beta_tracker.update_state(self.beta)

        return {
            "total_loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
            "adversarial_loss": self.adversarial_loss_tracker.result(),
            "discriminator_loss": self.discriminator_loss_tracker.result(),
            "lvef_loss": self.lvef_loss_tracker.result(),
            "sex_accuracy": self.sex_accuracy_tracker.result(),
            "lvef_accuracy": self.lvef_accuracy_tracker.result(),
            "beta": self.beta_tracker.result(),
        }

    def call(self, inputs):
        """Forward pass through the VAE."""
        z_mean, z_log_var, z = self.encoder(inputs)
        reconstructed = self.decoder(z)
        return reconstructed


def load_data(data_path, batch_size=32):
    """Load and prepare training data."""
    train = tf.data.TFRecordDataset(glob.glob(f'{data_path}/*.tfrecord'))
    train = train.map(parse_tfr_element, num_parallel_calls=tf.data.AUTOTUNE)
    train = train.shuffle(2048)
    train = train.batch(batch_size, drop_remainder=True)
    train = train.cache()
    train = train.prefetch(batch_size)

    steps_per_epoch = sum(1 for _ in train)
    print(f'Steps per epoch: {steps_per_epoch}')

    return train, steps_per_epoch


def plot_training_history(history):
    """Plot training metrics."""
    plt.figure(figsize=(15, 10))

    plt.subplot(2, 2, 1)
    plt.plot(history.history['total_loss'])
    plt.title('Total Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')

    plt.subplot(2, 2, 2)
    plt.plot(history.history['adversarial_loss'])
    plt.title('Adversarial Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')

    plt.subplot(2, 2, 3)
    plt.plot(history.history['reconstruction_loss'])
    plt.title('Reconstruction Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')

    plt.subplot(2, 2, 4)
    plt.plot(history.history['lvef_loss'])
    plt.title('LVEF Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')

    plt.tight_layout()
    plt.show()

    plt.figure()
    plt.plot(history.history['lvef_accuracy'])
    plt.title('LVEF Prediction Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.show()

    plt.figure()
    plt.plot(history.history['sex_accuracy'])
    plt.title('Sex Prediction Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.show()


def main():
    """Main training function."""
    # Configuration
    DATA_PATH = '/Volumes/research/ecg_echo/echo_data/train_deidentify_tfrecords'
    WEIGHTS_PATH = '/Volumes/research/ecg/ecg_data/vae_weights/xyz_VAE_full_model_weights.h5'
    BATCH_SIZE = 32
    EPOCHS = 100

    # Load data
    print('Loading data...')
    train, steps_per_epoch = load_data(DATA_PATH, BATCH_SIZE)
    print('Data loaded successfully')

    # Build and compile model
    with tf.device('/gpu:0'):
        vae = VAE(
            filters=32,
            units=128,
            activation=tf.keras.activations.tanh,
            window=15,
            latent_units=30,
            dropout=0.25,
            sampling_dropout=0.0,
            types="cVAE",
            beta=3.0,
            discrim_units=32,
            discrim_dropout=0.2,
            discrim_layers=4,
            batch_norm=False,
            discrim_activation='relu',
            recon_scalar=0.001,
            adv_scalar=200.0,
            lvef_scalar=500.0
        )

        vae.built = True
        vae.load_weights(WEIGHTS_PATH, by_name=True, skip_mismatch=True)

        vae.compile(
            optimizer=tf.keras.optimizers.Adam(0.000001),
            metrics=['total_loss', 'adversarial_loss', 'reconstruction_loss',
                     'lvef_loss', 'lvef_accuracy', 'sex_accuracy', 'beta']
        )

        early_stopping = EarlyStopping(
            monitor='total_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )

        print('Starting training...')
        history = vae.fit(
            train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[early_stopping],
            verbose=1
        )

        # Plot results
        plot_training_history(history)

        # Save weights (optional)
        # vae.save_weights('updated_model_weights.h5')


if __name__ == '__main__':
    main()