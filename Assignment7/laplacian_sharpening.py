import cv2
import numpy as np

img = cv2.imread('images/sample_image.png')
if img is None:
    img = cv2.imread('../images/sample_image.png')

B = img[:, :, 0].astype(np.float64)
G = img[:, :, 1].astype(np.float64)
R = img[:, :, 2].astype(np.float64)
gray = ((R + G + B) / 3).astype(np.uint8)

choice = input('Enter Laplacian type (4/8 neighbour): ').strip()

if choice == '8':
    kernel = np.array([[-1, -1, -1],
                       [-1,  8, -1],
                       [-1, -1, -1]], dtype=np.float64)
else:
    kernel = np.array([[ 0, -1,  0],
                       [-1,  4, -1],
                       [ 0, -1,  0]], dtype=np.float64)

size = 3
pad = size // 2
h, w = gray.shape

padded = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.float64)
padded[pad:pad+h, pad:pad+w] = gray
padded[:pad, pad:pad+w] = gray[0, :]
padded[pad+h:, pad:pad+w] = gray[-1, :]
padded[:, :pad] = padded[:, pad:pad+1]
padded[:, pad+w:] = padded[:, pad+w-1:pad+w]

laplacian = np.zeros((h, w), dtype=np.float64)

for i in range(h):
    for j in range(w):
        region = padded[i:i+size, j:j+size]
        laplacian[i, j] = np.sum(region * kernel)

# kernel has positive centre, so g = f + laplacian
sharpened = gray.astype(np.float64) + laplacian
sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

laplacian_display = np.clip(np.abs(laplacian), 0, 255).astype(np.uint8)

print('Laplacian kernel:')
print(kernel)

cv2.imshow('Original Image', gray)
cv2.imshow('Laplacian', laplacian_display)
cv2.imshow('Laplacian Sharpened Image', sharpened)
cv2.waitKey(0)
cv2.destroyAllWindows()
