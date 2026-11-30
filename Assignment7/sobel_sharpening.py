import cv2
import numpy as np

img = cv2.imread('images/sample_image.png')
if img is None:
    img = cv2.imread('../images/sample_image.png')

B = img[:, :, 0].astype(np.float64)
G = img[:, :, 1].astype(np.float64)
R = img[:, :, 2].astype(np.float64)
gray = ((R + G + B) / 3).astype(np.uint8)

weight = float(input('Enter sharpening weight (e.g. 0.5): '))

gx_kernel = np.array([[-1, 0, 1],
                      [-2, 0, 2],
                      [-1, 0, 1]], dtype=np.float64)
gy_kernel = np.array([[-1, -2, -1],
                      [ 0,  0,  0],
                      [ 1,  2,  1]], dtype=np.float64)

size = 3
pad = size // 2
h, w = gray.shape

padded = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.float64)
padded[pad:pad+h, pad:pad+w] = gray
padded[:pad, pad:pad+w] = gray[0, :]
padded[pad+h:, pad:pad+w] = gray[-1, :]
padded[:, :pad] = padded[:, pad:pad+1]
padded[:, pad+w:] = padded[:, pad+w-1:pad+w]

gx = np.zeros((h, w), dtype=np.float64)
gy = np.zeros((h, w), dtype=np.float64)

for i in range(h):
    for j in range(w):
        region = padded[i:i+size, j:j+size]
        gx[i, j] = np.sum(region * gx_kernel)
        gy[i, j] = np.sum(region * gy_kernel)

magnitude = np.sqrt(gx ** 2 + gy ** 2)

sharpened = gray.astype(np.float64) + weight * magnitude
sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

gx_display = np.clip(np.abs(gx), 0, 255).astype(np.uint8)
gy_display = np.clip(np.abs(gy), 0, 255).astype(np.uint8)
magnitude_display = np.clip(magnitude, 0, 255).astype(np.uint8)

cv2.imshow('Original Image', gray)
cv2.imshow('Sobel Gx', gx_display)
cv2.imshow('Sobel Gy', gy_display)
cv2.imshow('Sobel Gradient Magnitude', magnitude_display)
cv2.imshow('Sobel Sharpened Image', sharpened)
cv2.waitKey(0)
cv2.destroyAllWindows()
