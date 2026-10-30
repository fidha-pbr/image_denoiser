
import cv2
import numpy as np


def add_gaussian_noise(
    image: np.ndarray,
    mean: float = 0.0,
    var: float = 0.01,
) -> np.ndarray:
    """Add Gaussian noise to an image."""
    image_float = image.astype(np.float32) / 255.0

    sigma = np.sqrt(var)

    gaussian_noise = np.random.normal(
        mean,
        sigma,
        image_float.shape,
    ).astype(np.float32)

    noisy = image_float + gaussian_noise
    noisy = np.clip(noisy, 0.0, 1.0)

    return (noisy * 255).astype(np.uint8)


def add_salt_pepper_noise(
    image: np.ndarray,
    salt_prob: float = 0.01,
    pepper_prob: float = 0.01,
) -> np.ndarray:
    """Add Salt and Pepper noise to an image."""
    noisy = image.copy()

    height, width = noisy.shape[:2]
    probabilities = np.random.rand(height, width)

    salt_mask = probabilities < salt_prob
    pepper_mask = probabilities > 1.0 - pepper_prob

    if noisy.ndim == 3:
        noisy[salt_mask] = [255, 255, 255]
        noisy[pepper_mask] = [0, 0, 0]
    else:
        noisy[salt_mask] = 255
        noisy[pepper_mask] = 0

    return noisy


def apply_averaging_filter(
    image: np.ndarray,
    kernel_size: int = 5,
) -> np.ndarray:
    """Apply Mean (Averaging) filter."""
    kernel_size = max(
        3,
        kernel_size if kernel_size % 2 == 1 else kernel_size + 1,
    )

    kernel = np.ones(
        (kernel_size, kernel_size),
        np.float32,
    ) / (kernel_size * kernel_size)

    return cv2.filter2D(image, -1, kernel)


def apply_median_filter(
    image: np.ndarray,
    kernel_size: int = 5,
) -> np.ndarray:
    """Apply Median filter."""
    kernel_size = max(
        3,
        kernel_size if kernel_size % 2 == 1 else kernel_size + 1,
    )

    return cv2.medianBlur(image, kernel_size)


def apply_gaussian_filter(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 1.0,
) -> np.ndarray:
    """Apply Gaussian smoothing filter."""
    kernel_size = max(
        3,
        kernel_size if kernel_size % 2 == 1 else kernel_size + 1,
    )

    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigma,
    )

def add_poisson_noise(image: np.ndarray) -> np.ndarray:
    """Add Poisson noise to an image."""
    image_float = image.astype(np.float32) / 255.0

    # Scale controls the strength of the simulated photon noise.
    scale = 30.0
    noisy = np.random.poisson(image_float * scale) / scale

    noisy = np.clip(noisy, 0.0, 1.0)

    return (noisy * 255).astype(np.uint8)
