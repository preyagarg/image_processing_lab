import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

path = 'Assignment11/dataset.npz'
if not os.path.exists(path):
    path = 'dataset.npz'

data = np.load(path)
X = data['X'].astype(np.float32) / 255.0
y = data['y']
class_names = data['class_names']
num_classes = len(class_names)

# 70% / 15% / 15% split, done class by class so every split is balanced
np.random.seed(42)
tf.random.set_seed(42)
train_idx, val_idx, test_idx = [], [], []
for c in range(num_classes):
    idx = np.where(y == c)[0]
    np.random.shuffle(idx)
    n = len(idx)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    train_idx += list(idx[:n_train])
    val_idx += list(idx[n_train:n_train + n_val])
    test_idx += list(idx[n_train + n_val:])

X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]
X_test, y_test = X[test_idx], y[test_idx]

print('Train:', X_train.shape, 'Validation:', X_val.shape, 'Test:', X_test.shape)

# custom CNN built from the Task 1 components
model = models.Sequential([
    layers.Input(shape=(64, 64, 3)),

    layers.Conv2D(32, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(128),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation='softmax'),
])

model.summary()

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=8,
                                     restore_best_weights=True)

history = model.fit(X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=60, batch_size=32,
                    callbacks=[early_stop])

# predictions and metrics
pred = np.argmax(model.predict(X_test), axis=1)
accuracy = np.mean(pred == y_test)
precision = []
recall = []
f1 = []
for c in range(num_classes):
    tp = np.sum((pred == c) & (y_test == c))
    fp = np.sum((pred == c) & (y_test != c))
    fn = np.sum((pred != c) & (y_test == c))
    p = tp / (tp + fp) if tp + fp > 0 else 0
    r = tp / (tp + fn) if tp + fn > 0 else 0
    precision.append(p)
    recall.append(r)
    f1.append(2 * p * r / (p + r) if p + r > 0 else 0)

print('\nCustom CNN test results (macro average):')
print('Accuracy : %.4f' % accuracy)
print('Precision: %.4f' % np.mean(precision))
print('Recall   : %.4f' % np.mean(recall))
print('F1 score : %.4f' % np.mean(f1))

np.save(path.replace('dataset.npz', 'custom_cnn_results.npy'),
        np.array([accuracy, np.mean(precision), np.mean(recall), np.mean(f1)]))

# underfitting / overfitting check
train_loss = history.history['loss']
val_loss = history.history['val_loss']
best_epoch = int(np.argmin(val_loss))
print('\nBest epoch: %d' % (best_epoch + 1))
print('Final train loss: %.4f, final validation loss: %.4f' % (train_loss[-1], val_loss[-1]))
if train_loss[-1] > 0.8 and val_loss[-1] > 0.8:
    print('Both losses are high -> model is underfitting')
elif val_loss[-1] - train_loss[-1] > 0.3 or val_loss[-1] - min(val_loss) > 0.1:
    print('Validation loss is much higher than training loss / rising -> model is overfitting')
else:
    print('Training and validation losses are close -> good fit')

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(train_loss, label='Training loss')
plt.plot(val_loss, label='Validation loss')
plt.axvline(best_epoch, linestyle='--', color='gray', label='Best epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Curves')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Training accuracy')
plt.plot(history.history['val_accuracy'], label='Validation accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Accuracy Curves')
plt.legend()

plt.tight_layout()
plt.show()
