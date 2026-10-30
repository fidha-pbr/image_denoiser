
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.title("Image Denoiser")
uploaded_file = st.file_uploader("Upload an image")

from filters import (
    add_gaussian_noise,
    add_salt_pepper_noise,
    add_poisson_noise,
    apply_averaging_filter,
    apply_median_filter,
    apply_gaussian_filter,
)

from metrics import compute_mse, compute_psnr, compute_ssim


OUTPUT_DIR = "output"

FILTERS = [
    "Mean Filter",
    "Median Filter",
    "Gaussian Filter",
]

NOISE_TYPES = [
    "Gaussian Noise",
    "Salt & Pepper Noise",
    "Poisson Noise",
]


def ensure_output_directory():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_image(uploaded_file):
    file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image_bgr is None:
        raise ValueError("Unable to read the uploaded image.")

    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def save_image(image, filename):
    path = os.path.join(OUTPUT_DIR, filename)
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    if not cv2.imwrite(path, image_bgr):
        raise OSError(f"Could not save image: {path}")

    return path


def apply_filter(image, filter_name):
    if filter_name == "Mean Filter":
        return apply_averaging_filter(image, kernel_size=5)

    elif filter_name == "Median Filter":
        return apply_median_filter(image, kernel_size=5)

    elif filter_name == "Gaussian Filter":
        return apply_gaussian_filter(
            image, kernel_size=5, sigma=1.5
        )

    return image


def calculate_metrics(original, denoised):
    return {
        "MSE": compute_mse(original, denoised),
        "PSNR": compute_psnr(original, denoised),
        "SSIM": compute_ssim(original, denoised),
    }


def show_images(images, captions):
    columns = st.columns(len(images))

    for column, image, caption in zip(columns, images, captions):
        column.image(
            image,
            caption=caption,
            use_container_width=True,
        )



def plot_histograms(original, noisy, results):
    fig, axes = plt.subplots(5, 1, figsize=(10, 15), tight_layout=True)

    images = [
        (original, "Original Image"),
        (noisy, "Noisy Image"),
    ]

    for item in results:
        images.append((item["Image"], f'{item["Filter"]} Output'))

    for ax, (image, label) in zip(axes, images):
        for channel, color in enumerate(["red", "green", "blue"]):
            ax.hist(
                image[:, :, channel].ravel(),
                bins=256,
                color=color,
                alpha=0.4,
                label=color.capitalize(),
            )

        ax.set_title(f"{label} Histogram")
        ax.set_xlim(0, 255)
        ax.set_xlabel("Pixel Intensity")
        ax.set_ylabel("Frequency")
        ax.legend()

    st.pyplot(fig)
    plt.close(fig)



def main():
    st.set_page_config(
        page_title="Image Denoising",
        page_icon="🖼️",
        layout="wide",
    )

    st.title(
        "Image Denoising Using Mean, Median and Gaussian Filters"
    )

    st.write(
        "Add different types of noise to an image, apply denoising "
        "filters, and compare the results using MSE, PSNR and SSIM."
    )

    ensure_output_directory()

    with st.sidebar:
        st.header("Controls")

        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["png", "jpg", "jpeg"],
        )

        noise_type = st.selectbox(
            "Select noise type",
            NOISE_TYPES,
        )

        if noise_type == "Gaussian Noise":
            noise_variance = st.slider(
                "Gaussian noise variance",
                min_value=0.001,
                max_value=0.1,
                value=0.01,
                step=0.001,
            )

        elif noise_type == "Salt & Pepper Noise":
            noise_amount = st.slider(
                "Salt & Pepper noise probability",
                min_value=0.005,
                max_value=0.1,
                value=0.03,
                step=0.005,
            )

        selected_filters = st.multiselect(
            "Select filters to compare",
            options=FILTERS,
            default=FILTERS,
        )

        show_histogram = st.checkbox(
            "Show histogram comparison",
            value=False,
        )

    if uploaded_file is None:
        st.info("Upload an image using the sidebar to get started.")
        return

    try:
        original = load_image(uploaded_file)

        # Generate the selected noise.
        if noise_type == "Gaussian Noise":
            noisy = add_gaussian_noise(
                original,
                mean=0.0,
                var=noise_variance,
            )

        elif noise_type == "Salt & Pepper Noise":
            noisy = add_salt_pepper_noise(
                original,
                salt_prob=noise_amount,
                pepper_prob=noise_amount,
            )

        else:
            noisy = add_poisson_noise(original)

        st.subheader("Original and Noisy Images")

        show_images(
            [original, noisy],
            ["Original Image", noise_type],
        )

        save_image(original, "original.png")

        noise_filename = (
            f"noisy_{noise_type.lower().replace(' ', '_').replace('&', 'and')}.png"
        )
        save_image(noisy, noise_filename)

        if not selected_filters:
            st.warning("Select at least one filter to see the results.")
            return

        st.subheader("Denoising Results")

        columns = st.columns(len(selected_filters))
        results = []

        for column, filter_name in zip(columns, selected_filters):
            denoised = apply_filter(noisy, filter_name)

            filename = (
                f"denoised_{noise_type.lower().replace(' ', '_').replace('&', 'and')}"
                f"_{filter_name.lower().replace(' ', '_')}.png"
            )

            saved_path = save_image(denoised, filename)

            column.image(
                denoised,
                caption=filter_name,
                use_container_width=True,
            )

            metrics = calculate_metrics(original, denoised)

            results.append({
                "Filter": filter_name,
                "MSE": metrics["MSE"],
                "PSNR (dB)": metrics["PSNR"],
                "SSIM": metrics["SSIM"],
                "Image": denoised,
                "Path": saved_path,
            })

        st.subheader("Performance Comparison")

        metric_table = [
            {
                "Filter": item["Filter"],
                "MSE": round(item["MSE"], 4),
                "PSNR (dB)": round(item["PSNR (dB)"], 4),
                "SSIM": round(item["SSIM"], 4),
            }
            for item in results
        ]

        st.dataframe(
            metric_table,
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Saved Output Images")

        for item in results:
            st.write(f"**{item['Filter']}:** `{item['Path']}`")

        
        if show_histogram:
            st.subheader("Histogram Comparison")
            plot_histograms(original, noisy, results)


        st.success("Denoising completed successfully!")

    except (ValueError, OSError, cv2.error) as error:
        st.error(f"An error occurred: {error}")


if __name__ == "__main__":
    main()
