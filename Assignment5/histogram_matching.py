import cv2
import numpy as np

img = cv2.imread('images/sample_image.png')
if img is None:
    img = cv2.imread('../images/sample_image.png')

B = img[:, :, 0].astype(np.float64)
G = img[:, :, 1].astype(np.float64)
R = img[:, :, 2].astype(np.float64)
gray = ((R + G + B) / 3).astype(np.uint8)

ref_path = input('Enter reference image path (press Enter for default): ').strip()
ref = None
if ref_path != '':
    ref = cv2.imread(ref_path)

if ref is None:
    # no reference image given, so a darker version of the input is used as reference
    print('Using gamma (2.5) transformed input as reference image')
    reference = np.clip(255 * ((gray.astype(np.float64) / 255.0) ** 2.5), 0, 255).astype(np.uint8)
else:
    rB = ref[:, :, 0].astype(np.float64)
    rG = ref[:, :, 1].astype(np.float64)
    rR = ref[:, :, 2].astype(np.float64)
    reference = ((rR + rG + rB) / 3).astype(np.uint8)

# histogram and cdf of input image
h, w = gray.shape
hist_in = np.zeros(256, dtype=np.float64)
for i in range(h):
    for j in range(w):
        hist_in[gray[i, j]] += 1

cdf_in = np.zeros(256, dtype=np.float64)
cdf_in[0] = hist_in[0] / (h * w)
for k in range(1, 256):
    cdf_in[k] = cdf_in[k - 1] + hist_in[k] / (h * w)

# histogram and cdf of reference image
rh, rw = reference.shape
hist_ref = np.zeros(256, dtype=np.float64)
for i in range(rh):
    for j in range(rw):
        hist_ref[reference[i, j]] += 1

cdf_ref = np.zeros(256, dtype=np.float64)
cdf_ref[0] = hist_ref[0] / (rh * rw)
for k in range(1, 256):
    cdf_ref[k] = cdf_ref[k - 1] + hist_ref[k] / (rh * rw)

# equalization of both images: s = T(r) and v = G(z)
s = np.round(255 * cdf_in).astype(np.int32)
v = np.round(255 * cdf_ref).astype(np.int32)

# inverse mapping z = G^-1(s): nearest value of G for every s
mapping = np.zeros(256, dtype=np.uint8)
for k in range(256):
    diff = np.abs(v - s[k])
    mapping[k] = np.argmin(diff)

matched = np.zeros_like(gray)
for i in range(h):
    for j in range(w):
        matched[i, j] = mapping[gray[i, j]]

hist_out = np.zeros(256, dtype=np.float64)
for i in range(h):
    for j in range(w):
        hist_out[matched[i, j]] += 1

hist_h = 300
plots = []
for hist in [hist_in, hist_ref, hist_out]:
    plot = np.full((hist_h, 256), 255, dtype=np.uint8)
    for k in range(256):
        bar = int(hist[k] / hist.max() * (hist_h - 10))
        plot[hist_h - bar:, k] = 0
    plots.append(plot)

print('Mapping (input level -> matched level):')
print(mapping)

cv2.imshow('Input Image', gray)
cv2.imshow('Reference Image', reference)
cv2.imshow('Matched Image', matched)
cv2.imshow('Input Histogram', plots[0])
cv2.imshow('Reference Histogram', plots[1])
cv2.imshow('Matched Histogram', plots[2])
cv2.waitKey(0)
cv2.destroyAllWindows()
