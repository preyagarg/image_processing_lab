# Image Processing Lab

Image Processing laboratory assignments written in Python.

The programs use simple logic with OpenCV and NumPy. The image-processing operations are implemented manually instead of using ready-made OpenCV processing functions.

## Structure

```text
image_processing_lab/
├── Assignment1/
│   ├── mean_threshold_binary.py
│   └── user_threshold_binary.py
├── Assignment2/
│   ├── rgb_to_gray_mean.py
│   └── rgb_to_gray_weighted.py
├── Assignment3/
│   ├── image_border.py
│   └── image_complement.py
├── Assignment4/
│   ├── log_transform.py
│   ├── gamma_transform.py
│   └── contrast_stretching.py
├── Assignment5/
│   ├── histogram_equalization.py
│   └── histogram_matching.py
├── Assignment6/
│   ├── averaging_filter.py
│   ├── weighted_filter.py
│   └── gaussian_filter.py
├── Assignment7/
│   ├── laplacian_sharpening.py
│   ├── sobel_sharpening.py
│   ├── canny_edge_sharpening.py
│   └── unsharp_masking.py
├── Assignment8/
│   ├── uniform_noise.py
│   ├── gaussian_noise.py
│   ├── erlang_noise.py
│   ├── exponential_noise.py
│   └── rayleigh_noise.py
├── Assignment9/
│   ├── local_binary_pattern.py
│   ├── wiener_filter.py
│   ├── median_filter.py
│   ├── gaussian_filter.py
│   └── bilateral_filter.py
├── Assignment10/
│   ├── adaptive_median_filter.py
│   └── otsu_threshold.py
├── Assignment11/
│   ├── prepare_dataset.py
│   ├── cnn_basics.py
│   ├── custom_cnn.py
│   └── transfer_learning.py
└── images/
    └── sample_image.png
```

## Requirements

```text
opencv-python
numpy
```

Run the programs from the repository root using Python. Each program displays the input and processed image in OpenCV windows.

## Notes

- **Assignment 5:** `histogram_matching.py` asks for a reference image path. Press Enter to use a gamma-darkened copy of the sample image as the reference.
- **Assignment 8:** `imnoise` is a MATLAB function, so the noise generated from the PDF equations (inverse-CDF / Box-Muller) is compared with NumPy's built-in random generators. The mean, variance and histogram of both are shown.
- **Assignment 9:** each filter program adds Gaussian and speckle noise, filters both images with a 3x3 or 5x5 window and prints the PSNR.
- **Assignment 10:** `adaptive_median_filter.py` adds salt-and-pepper noise and compares the median and adaptive median filters using PSNR.

### Assignment 11 (Tiny ImageNet)

Assignment 11 also needs:

```text
tensorflow
matplotlib
```

Run in this order from the repository root:

1. `python Assignment11/prepare_dataset.py` downloads Tiny ImageNet and saves 3 classes x 200 images to `Assignment11/dataset.npz`.
2. `python Assignment11/cnn_basics.py` runs the CNN operations on a random 3x3 matrix.
3. `python Assignment11/custom_cnn.py` trains the custom CNN with a 70/15/15 split and plots the loss curves.
4. `python Assignment11/transfer_learning.py` trains VGG16, MobileNet and ResNet50 and compares them with the custom CNN.
