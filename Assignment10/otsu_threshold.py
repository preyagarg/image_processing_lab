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

hist = np.zeros(256, dtype=np.float64)
for i in range(h):
    for j in range(w):
        hist[gray[i, j]] += 1

p = hist / (h * w)
levels = np.arange(256)
global_mean = np.sum(levels * p)

best_t = 0
best_var = 0
between_var = np.zeros(256, dtype=np.float64)

for t in range(256):
    w0 = np.sum(p[:t + 1])
    w1 = 1 - w0
    if w0 == 0 or w1 == 0:
        continue
    m0 = np.sum(levels[:t + 1] * p[:t + 1]) / w0
    m1 = np.sum(levels[t + 1:] * p[t + 1:]) / w1
    between_var[t] = w0 * w1 * (m0 - m1) ** 2
    if between_var[t] > best_var:
        best_var = between_var[t]
        best_t = t

total_var = np.sum(((levels - global_mean) ** 2) * p)
separability = best_var / total_var

binary = np.zeros_like(gray)
binary[gray > best_t] = 255

print('Otsu threshold: %d' % best_t)
print('Maximum between-class variance: %.2f' % best_var)
print('Separability measure: %.4f' % separability)

cv2.imshow('Original Image', gray)
cv2.imshow('Otsu Segmented Image', binary)
cv2.waitKey(0)
cv2.destroyAllWindows()
