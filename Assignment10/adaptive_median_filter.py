import cv2
import numpy as np

img = cv2.imread('images/sample_image.png')
if img is None:
    img = cv2.imread('../images/sample_image.png')

B = img[:, :, 0].astype(np.float64)
G = img[:, :, 1].astype(np.float64)
R = img[:, :, 2].astype(np.float64)
gray = ((R + G + B) / 3).astype(np.uint8)

size = int(input('Enter initial odd window size (e.g. 3): '))
smax = int(input('Enter maximum odd window size Smax (e.g. 7): '))
density = float(input('Enter salt and pepper noise density (e.g. 0.3): '))

h, w = gray.shape

# salt and pepper noise
noisy = gray.copy()
r = np.random.rand(h, w)
noisy[r < density / 2] = 0
noisy[(r >= density / 2) & (r < density)] = 255

pad = smax // 2
padded = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.int32)
padded[pad:pad+h, pad:pad+w] = noisy
padded[:pad, pad:pad+w] = noisy[0, :]
padded[pad+h:, pad:pad+w] = noisy[-1, :]
padded[:, :pad] = padded[:, pad:pad+1]
padded[:, pad+w:] = padded[:, pad+w-1:pad+w]

# standard median filter with the initial window size
median_out = np.zeros((h, w), dtype=np.uint8)
half = size // 2
for i in range(h):
    for j in range(w):
        ci = i + pad
        cj = j + pad
        values = np.sort(padded[ci-half:ci+half+1, cj-half:cj+half+1].flatten())
        median_out[i, j] = values[len(values) // 2]

# adaptive median filter
adaptive_out = np.zeros((h, w), dtype=np.uint8)
for i in range(h):
    for j in range(w):
        ci = i + pad
        cj = j + pad
        zxy = padded[ci, cj]
        s = size
        while True:
            half = s // 2
            values = np.sort(padded[ci-half:ci+half+1, cj-half:cj+half+1].flatten())
            zmin = values[0]
            zmax = values[-1]
            zmed = values[len(values) // 2]

            # stage A
            if zmin < zmed < zmax:
                # stage B
                if zmin < zxy < zmax:
                    adaptive_out[i, j] = zxy
                else:
                    adaptive_out[i, j] = zmed
                break
            else:
                s += 2
                if s > smax:
                    adaptive_out[i, j] = zmed
                    break

f = gray.astype(np.float64)
mse_noisy = np.mean((f - noisy.astype(np.float64)) ** 2)
mse_median = np.mean((f - median_out.astype(np.float64)) ** 2)
mse_adaptive = np.mean((f - adaptive_out.astype(np.float64)) ** 2)

psnr_noisy = 10 * np.log10(255 * 255 / mse_noisy)
psnr_median = 10 * np.log10(255 * 255 / mse_median)
psnr_adaptive = 10 * np.log10(255 * 255 / mse_adaptive)

print('PSNR of noisy image           : %.2f dB' % psnr_noisy)
print('PSNR of median filter (%dx%d)  : %.2f dB' % (size, size, psnr_median))
print('PSNR of adaptive median filter : %.2f dB' % psnr_adaptive)

if psnr_adaptive > psnr_median:
    print('Adaptive median filter performs better')
else:
    print('Median filter performs better')

cv2.imshow('Original Image', gray)
cv2.imshow('Noisy Image', noisy)
cv2.imshow('Median Filter', median_out)
cv2.imshow('Adaptive Median Filter', adaptive_out)
cv2.waitKey(0)
cv2.destroyAllWindows()
