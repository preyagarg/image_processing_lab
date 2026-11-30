import cv2
import numpy as np

img = cv2.imread('images/sample_image.png')
if img is None:
    img = cv2.imread('../images/sample_image.png')

B = img[:, :, 0].astype(np.float64)
G = img[:, :, 1].astype(np.float64)
R = img[:, :, 2].astype(np.float64)
gray = ((R + G + B) / 3).astype(np.uint8)

h, w = gray.shape
total = h * w

hist = np.zeros(256, dtype=np.float64)
for i in range(h):
    for j in range(w):
        hist[gray[i, j]] += 1

pdf = hist / total

cdf = np.zeros(256, dtype=np.float64)
cdf[0] = pdf[0]
for k in range(1, 256):
    cdf[k] = cdf[k - 1] + pdf[k]

mapping = np.round(255 * cdf).astype(np.uint8)

equalized = np.zeros_like(gray)
for i in range(h):
    for j in range(w):
        equalized[i, j] = mapping[gray[i, j]]

eq_hist = np.zeros(256, dtype=np.float64)
for i in range(h):
    for j in range(w):
        eq_hist[equalized[i, j]] += 1

hist_h = 300
original_plot = np.full((hist_h, 256), 255, dtype=np.uint8)
equalized_plot = np.full((hist_h, 256), 255, dtype=np.uint8)
max_count = max(hist.max(), eq_hist.max())

for k in range(256):
    bar = int(hist[k] / max_count * (hist_h - 10))
    original_plot[hist_h - bar:, k] = 0
    bar = int(eq_hist[k] / max_count * (hist_h - 10))
    equalized_plot[hist_h - bar:, k] = 0

print('Mapping (input level -> output level):')
print(mapping)

cv2.imshow('Original Image', gray)
cv2.imshow('Equalized Image', equalized)
cv2.imshow('Original Histogram', original_plot)
cv2.imshow('Equalized Histogram', equalized_plot)
cv2.waitKey(0)
cv2.destroyAllWindows()
