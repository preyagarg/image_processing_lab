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

a = float(input('Enter a (rate, e.g. 0.05): '))

# PDF: p(z) = a * exp(-a*z) for z >= 0
# CDF: F(z) = 1 - exp(-a*z)  ->  z = -(1/a) * ln(1-u)
u = np.random.rand(h, w)
noise_formula = -np.log(1 - u) / a

# inbuilt generator
noise_inbuilt = np.random.exponential(1 / a, (h, w))

mean_theory = 1 / a
var_theory = 1 / (a ** 2)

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
cv2.imshow('Exponential Noise (Formula)', noisy_formula)
cv2.imshow('Exponential Noise (Inbuilt)', noisy_inbuilt)
cv2.imshow('Exponential Noise Histogram (Formula)', plot_formula)
cv2.imshow('Exponential Noise Histogram (Inbuilt)', plot_inbuilt)
cv2.waitKey(0)
cv2.destroyAllWindows()
