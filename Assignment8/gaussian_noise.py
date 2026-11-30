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

mean = float(input('Enter mean (e.g. 0): '))
sigma = float(input('Enter standard deviation (e.g. 20): '))

# PDF: p(z) = 1/(sqrt(2*pi)*sigma) * exp(-(z-mean)^2 / (2*sigma^2))
# Box-Muller: z = mean + sigma*sqrt(-2 ln u1)*cos(2*pi*u2)
u1 = np.random.rand(h, w)
u2 = np.random.rand(h, w)
u1[u1 == 0] = 1e-12
noise_formula = mean + sigma * np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)

# inbuilt generator
noise_inbuilt = np.random.normal(mean, sigma, (h, w))

mean_theory = mean
var_theory = sigma ** 2

noisy_formula = np.clip(gray.astype(np.float64) + noise_formula, 0, 255).astype(np.uint8)
noisy_inbuilt = np.clip(gray.astype(np.float64) + noise_inbuilt, 0, 255).astype(np.uint8)

print('Theoretical mean = %.3f, variance = %.3f' % (mean_theory, var_theory))
print('Formula noise   : mean = %.3f, variance = %.3f' % (noise_formula.mean(), noise_formula.var()))
print('Inbuilt noise   : mean = %.3f, variance = %.3f' % (noise_inbuilt.mean(), noise_inbuilt.var()))

# histogram of the noise values (100 bins over the common range)
bins = 100
low = min(noise_formula.min(), noise_inbuilt.min())
high = max(noise_formula.max(), noise_inbuilt.max())
hist_formula = np.zeros(bins, dtype=np.float64)
hist_inbuilt = np.zeros(bins, dtype=np.float64)

idx = ((noise_formula - low) / (high - low) * (bins - 1)).astype(np.int32)
for k in idx.flatten():
    hist_formula[k] += 1
idx = ((noise_inbuilt - low) / (high - low) * (bins - 1)).astype(np.int32)
for k in idx.flatten():
    hist_inbuilt[k] += 1

hist_h = 300
bar_w = 4
max_count = max(hist_formula.max(), hist_inbuilt.max())
plot_formula = np.full((hist_h, bins * bar_w), 255, dtype=np.uint8)
plot_inbuilt = np.full((hist_h, bins * bar_w), 255, dtype=np.uint8)
for k in range(bins):
    bar = int(hist_formula[k] / max_count * (hist_h - 10))
    plot_formula[hist_h - bar:, k*bar_w:(k+1)*bar_w - 1] = 0
    bar = int(hist_inbuilt[k] / max_count * (hist_h - 10))
    plot_inbuilt[hist_h - bar:, k*bar_w:(k+1)*bar_w - 1] = 0

print('Histogram range: %.2f to %.2f' % (low, high))

cv2.imshow('Original Image', gray)
cv2.imshow('Gaussian Noise (Formula)', noisy_formula)
cv2.imshow('Gaussian Noise (Inbuilt)', noisy_inbuilt)
cv2.imshow('Gaussian Noise Histogram (Formula)', plot_formula)
cv2.imshow('Gaussian Noise Histogram (Inbuilt)', plot_inbuilt)
cv2.waitKey(0)
cv2.destroyAllWindows()
