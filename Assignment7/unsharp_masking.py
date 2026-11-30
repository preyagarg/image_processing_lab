import cv2
import numpy as np

img = cv2.imread('images/sample_image.png')
if img is None:
    img = cv2.imread('../images/sample_image.png')

B = img[:, :, 0].astype(np.float64)
G = img[:, :, 1].astype(np.float64)
R = img[:, :, 2].astype(np.float64)
gray = ((R + G + B) / 3).astype(np.uint8)

k = float(input('Enter k (1 for unsharp masking, >1 for highboost): '))

size = 5
sigma = 3
pad = size // 2
h, w = gray.shape

padded = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.float64)
padded[pad:pad+h, pad:pad+w] = gray
padded[:pad, pad:pad+w] = gray[0, :]
padded[pad+h:, pad:pad+w] = gray[-1, :]
padded[:, :pad] = padded[:, pad:pad+1]
padded[:, pad+w:] = padded[:, pad+w-1:pad+w]

kernel = np.zeros((size, size), dtype=np.float64)
center = size // 2

for i in range(size):
    for j in range(size):
        x = i - center
        y = j - center
        kernel[i, j] = np.exp(-(x*x + y*y) / (2 * sigma * sigma))

kernel = kernel / kernel.sum()

blurred = np.zeros((h, w), dtype=np.float64)

for i in range(h):
    for j in range(w):
        region = padded[i:i+size, j:j+size]
        blurred[i, j] = np.sum(region * kernel)

mask = gray.astype(np.float64) - blurred
sharpened = gray.astype(np.float64) + k * mask
sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

mask_display = np.clip(mask + 128, 0, 255).astype(np.uint8)

print('Gaussian kernel (5x5, sigma = 3):')
print(kernel)

cv2.imshow('Original Image', gray)
cv2.imshow('Blurred Image', np.clip(blurred, 0, 255).astype(np.uint8))
cv2.imshow('Unsharp Mask', mask_display)
cv2.imshow('Unsharp Masking Result', sharpened)
cv2.waitKey(0)
cv2.destroyAllWindows()
