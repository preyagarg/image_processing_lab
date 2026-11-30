import os
import zipfile
import urllib.request
import cv2
import numpy as np

url = 'http://cs231n.stanford.edu/tiny-imagenet-200.zip'
zip_path = 'tiny-imagenet-200.zip'
data_dir = 'tiny-imagenet-200'

if not os.path.exists(data_dir):
    if not os.path.exists(zip_path):
        print('Downloading Tiny ImageNet (about 240 MB)...')
        urllib.request.urlretrieve(url, zip_path)
    print('Extracting...')
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall('.')

# class id -> readable name
names = {}
with open(os.path.join(data_dir, 'words.txt')) as f:
    for line in f:
        wnid, label = line.strip().split('\t')
        names[wnid] = label.split(',')[0]

all_classes = sorted(os.listdir(os.path.join(data_dir, 'train')))

text = input('Enter 3 class ids separated by space (press Enter for default): ').strip()
if text == '':
    # goldfish, school bus, pizza
    classes = ['n01443537', 'n04146614', 'n07873807']
else:
    classes = text.split()

images_per_class = 200
X = []
y = []

for label in range(len(classes)):
    wnid = classes[label]
    if wnid not in all_classes:
        print('Class %s not found in dataset' % wnid)
        exit()
    folder = os.path.join(data_dir, 'train', wnid, 'images')
    files = sorted(os.listdir(folder))[:images_per_class]
    for name in files:
        img = cv2.imread(os.path.join(folder, name))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        X.append(img)
        y.append(label)
    print('%s (%s): %d images' % (wnid, names[wnid], len(files)))

X = np.array(X, dtype=np.uint8)
y = np.array(y, dtype=np.int32)
class_names = np.array([names[c] for c in classes])

np.savez('Assignment11/dataset.npz' if os.path.isdir('Assignment11') else 'dataset.npz',
         X=X, y=y, class_names=class_names)

print('Dataset shape:', X.shape)
print('Saved dataset.npz')
