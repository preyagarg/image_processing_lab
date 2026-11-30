import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import VGG16, MobileNet, ResNet50
from tensorflow.keras.applications import vgg16, mobilenet, resnet50

path = 'Assignment11/dataset.npz'
if not os.path.exists(path):
    path = 'dataset.npz'

data = np.load(path)
X = data['X'].astype(np.float32)
y = data['y']
class_names = data['class_names']
num_classes = len(class_names)

# same 70% / 15% / 15% split as custom_cnn.py (same seed)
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

y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

# pretrained networks work better on images larger than 64x64
size = 96
X_big = tf.image.resize(X, (size, size)).numpy()

networks = [
    ('VGG16', VGG16, vgg16.preprocess_input),
    ('MobileNet', MobileNet, mobilenet.preprocess_input),
    ('ResNet50', ResNet50, resnet50.preprocess_input),
]

results = {}

for name, Net, preprocess in networks:
    print('\n================ %s ================' % name)
    Xp = preprocess(X_big.copy())
    X_train, X_val, X_test = Xp[train_idx], Xp[val_idx], Xp[test_idx]

    base = Net(weights='imagenet', include_top=False, input_shape=(size, size, 3))
    base.trainable = False

    model = models.Sequential([
        layers.Input(shape=(size, size, 3)),
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax'),
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=5,
                                         restore_best_weights=True)

    model.fit(X_train, y_train,
              validation_data=(X_val, y_val),
              epochs=30, batch_size=32,
              callbacks=[early_stop])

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

    results[name] = [accuracy, np.mean(precision), np.mean(recall), np.mean(f1)]

# custom CNN results saved by custom_cnn.py
custom_path = path.replace('dataset.npz', 'custom_cnn_results.npy')
if os.path.exists(custom_path):
    results['Custom CNN'] = list(np.load(custom_path))
else:
    print('\nRun custom_cnn.py first to include the custom CNN in the comparison')

print('\n%-12s %10s %10s %10s %10s' % ('Model', 'Accuracy', 'Precision', 'Recall', 'F1'))
for name in results:
    a, p, r, f = results[name]
    print('%-12s %10.4f %10.4f %10.4f %10.4f' % (name, a, p, r, f))

# grouped bar chart of the four metrics
metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
names = list(results.keys())
x = np.arange(len(metrics))
bar_w = 0.8 / len(names)

plt.figure(figsize=(10, 5))
for k in range(len(names)):
    plt.bar(x + k * bar_w, results[names[k]], bar_w, label=names[k])
plt.xticks(x + bar_w * (len(names) - 1) / 2, metrics)
plt.ylim(0, 1)
plt.ylabel('Score')
plt.title('Transfer Learning vs Custom CNN (test set)')
plt.legend()
plt.tight_layout()
plt.show()
