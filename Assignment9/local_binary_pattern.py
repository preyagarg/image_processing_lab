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

padded = np.zeros((h + 2, w + 2), dtype=np.int32)
padded[1:1+h, 1:1+w] = gray
padded[0, 1:1+w] = gray[0, :]
padded[h+1, 1:1+w] = gray[-1, :]
padded[:, 0] = padded[:, 1]
padded[:, w+1] = padded[:, w]

# neighbours taken clockwise starting from top-left, each with its bit weight
offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
weights = [128, 64, 32, 16, 8, 4, 2, 1]

lbp = np.zeros((h, w), dtype=np.uint8)

for i in range(h):
    for j in range(w):
        center = padded[i + 1, j + 1]
        code = 0
        for k in range(8):
            di, dj = offsets[k]
            if padded[i + 1 + di, j + 1 + dj] >= center:
                code += weights[k]
        lbp[i, j] = code

hist = np.zeros(256, dtype=np.float64)
for i in range(h):
    for j in range(w):
        hist[lbp[i, j]] += 1

hist_h = 300
plot = np.full((hist_h, 256 * 2), 255, dtype=np.uint8)
for k in range(256):
    bar = int(hist[k] / hist.max() * (hist_h - 10))
    plot[hist_h - bar:, k*2:k*2 + 1] = 0

print('LBP of top-left 5x5 region:')
print(lbp[:5, :5])

cv2.imshow('Original Image', gray)
cv2.imshow('LBP Image', lbp)
cv2.imshow('LBP Histogram', plot)
cv2.waitKey(0)
cv2.destroyAllWindows()
