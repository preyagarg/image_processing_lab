import cv2
import numpy as np

img = cv2.imread('images/sample_image.png')
if img is None:
    img = cv2.imread('../images/sample_image.png')

B = img[:, :, 0].astype(np.float64)
G = img[:, :, 1].astype(np.float64)
R = img[:, :, 2].astype(np.float64)
gray = ((R + G + B) / 3).astype(np.uint8)

low = float(input('Enter low threshold (e.g. 30): '))
high = float(input('Enter high threshold (e.g. 80): '))
weight = float(input('Enter sharpening weight (e.g. 0.3): '))

h, w = gray.shape

# step 1: smoothing with 5x5 gaussian (sigma = 1.4)
size = 5
sigma = 1.4
pad = size // 2
kernel = np.zeros((size, size), dtype=np.float64)
for i in range(size):
    for j in range(size):
        x = i - pad
        y = j - pad
        kernel[i, j] = np.exp(-(x*x + y*y) / (2 * sigma * sigma))
kernel = kernel / kernel.sum()

padded = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.float64)
padded[pad:pad+h, pad:pad+w] = gray
padded[:pad, pad:pad+w] = gray[0, :]
padded[pad+h:, pad:pad+w] = gray[-1, :]
padded[:, :pad] = padded[:, pad:pad+1]
padded[:, pad+w:] = padded[:, pad+w-1:pad+w]

smooth = np.zeros((h, w), dtype=np.float64)
for i in range(h):
    for j in range(w):
        smooth[i, j] = np.sum(padded[i:i+size, j:j+size] * kernel)

# step 2: sobel gradient magnitude and direction
gx_kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
gy_kernel = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

padded = np.zeros((h + 2, w + 2), dtype=np.float64)
padded[1:1+h, 1:1+w] = smooth
padded[0, 1:1+w] = smooth[0, :]
padded[h+1, 1:1+w] = smooth[-1, :]
padded[:, 0] = padded[:, 1]
padded[:, w+1] = padded[:, w]

gx = np.zeros((h, w), dtype=np.float64)
gy = np.zeros((h, w), dtype=np.float64)
for i in range(h):
    for j in range(w):
        region = padded[i:i+3, j:j+3]
        gx[i, j] = np.sum(region * gx_kernel)
        gy[i, j] = np.sum(region * gy_kernel)

magnitude = np.sqrt(gx ** 2 + gy ** 2)
angle = np.degrees(np.arctan2(gy, gx))
angle[angle < 0] += 180

# step 3: non-maximum suppression
nms = np.zeros((h, w), dtype=np.float64)
for i in range(1, h - 1):
    for j in range(1, w - 1):
        a = angle[i, j]
        if a < 22.5 or a >= 157.5:
            n1 = magnitude[i, j - 1]
            n2 = magnitude[i, j + 1]
        elif a < 67.5:
            n1 = magnitude[i + 1, j - 1]
            n2 = magnitude[i - 1, j + 1]
        elif a < 112.5:
            n1 = magnitude[i - 1, j]
            n2 = magnitude[i + 1, j]
        else:
            n1 = magnitude[i - 1, j - 1]
            n2 = magnitude[i + 1, j + 1]
        if magnitude[i, j] >= n1 and magnitude[i, j] >= n2:
            nms[i, j] = magnitude[i, j]

# step 4: double threshold
strong = 255
weak = 75
edges = np.zeros((h, w), dtype=np.uint8)
edges[nms >= high] = strong
edges[(nms >= low) & (nms < high)] = weak

# step 5: hysteresis (weak edges connected to strong edges are kept)
stack = list(zip(*np.where(edges == strong)))
while len(stack) > 0:
    i, j = stack.pop()
    for di in [-1, 0, 1]:
        for dj in [-1, 0, 1]:
            ni = i + di
            nj = j + dj
            if 0 <= ni < h and 0 <= nj < w and edges[ni, nj] == weak:
                edges[ni, nj] = strong
                stack.append((ni, nj))

edges[edges != strong] = 0

sharpened = gray.astype(np.float64) + weight * edges
sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

cv2.imshow('Original Image', gray)
cv2.imshow('Gradient Magnitude', np.clip(magnitude, 0, 255).astype(np.uint8))
cv2.imshow('Canny Edges', edges)
cv2.imshow('Canny Sharpened Image', sharpened)
cv2.waitKey(0)
cv2.destroyAllWindows()
