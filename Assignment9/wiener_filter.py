import cv2
import numpy as np

img = cv2.imread('images/sample_image.png')
if img is None:
    img = cv2.imread('../images/sample_image.png')

B = img[:, :, 0].astype(np.float64)
G = img[:, :, 1].astype(np.float64)
R = img[:, :, 2].astype(np.float64)
gray = ((R + G + B) / 3).astype(np.uint8)

size = int(input('Enter window size (3 or 5): '))
sigma_n = float(input('Enter Gaussian noise standard deviation (e.g. 20): '))
speckle_var = float(input('Enter speckle noise variance (e.g. 0.04): '))
h, w = gray.shape
pad = size // 2
f = gray.astype(np.float64)

# gaussian noise: g = f + n
gaussian_noisy = np.clip(f + np.random.normal(0, sigma_n, (h, w)), 0, 255)

# speckle noise: g = f + f*n
speckle_noisy = np.clip(f + f * np.random.normal(0, np.sqrt(speckle_var), (h, w)), 0, 255)

results = []
for noisy in [gaussian_noisy, speckle_noisy]:
    padded = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.float64)
    padded[pad:pad+h, pad:pad+w] = noisy
    padded[:pad, pad:pad+w] = noisy[0, :]
    padded[pad+h:, pad:pad+w] = noisy[-1, :]
    padded[:, :pad] = padded[:, pad:pad+1]
    padded[:, pad+w:] = padded[:, pad+w-1:pad+w]

    # local mean and local variance in every window
    local_mean = np.zeros((h, w), dtype=np.float64)
    local_var = np.zeros((h, w), dtype=np.float64)
    for i in range(h):
        for j in range(w):
            region = padded[i:i+size, j:j+size]
            local_mean[i, j] = np.mean(region)
            local_var[i, j] = np.mean(region ** 2) - local_mean[i, j] ** 2

    # noise variance estimated as the average of all local variances
    noise_var = np.mean(local_var)

    output = np.zeros((h, w), dtype=np.float64)
    for i in range(h):
        for j in range(w):
            gain = max(local_var[i, j] - noise_var, 0) / max(local_var[i, j], noise_var)
            output[i, j] = local_mean[i, j] + gain * (noisy[i, j] - local_mean[i, j])

    print('Estimated noise variance: %.2f' % noise_var)

    results.append(np.clip(output, 0, 255).astype(np.uint8))

names = ['Gaussian', 'Speckle']
noisy_images = [gaussian_noisy.astype(np.uint8), speckle_noisy.astype(np.uint8)]

for k in range(2):
    mse_noisy = np.mean((f - noisy_images[k].astype(np.float64)) ** 2)
    mse_out = np.mean((f - results[k].astype(np.float64)) ** 2)
    psnr_noisy = 10 * np.log10(255 * 255 / mse_noisy)
    psnr_out = 10 * np.log10(255 * 255 / mse_out)
    print('%s noise: PSNR noisy = %.2f dB, PSNR filtered = %.2f dB' % (names[k], psnr_noisy, psnr_out))

cv2.imshow('Original Image', gray)
cv2.imshow('Gaussian Noisy Image', noisy_images[0])
cv2.imshow('Gaussian Noise - Wiener Filter', results[0])
cv2.imshow('Speckle Noisy Image', noisy_images[1])
cv2.imshow('Speckle Noise - Wiener Filter', results[1])
cv2.waitKey(0)
cv2.destroyAllWindows()
