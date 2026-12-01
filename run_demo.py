"""Demonstration of image compression

This script generates images which are compressed using different algorithms, then generates plots to compare how the data has changed. The original image data is from the ThermoFisher FluoCells Prepared Slide #1 (F36924).

In this script, we only use the nuclear channel. A mask is first made from the original image. The same mask is used to measure nuclear intensity in the other channels.
"""

import numpy as np
import skimage as sk
import tifffile


def export_image(filename, image):

    # Normalize the original image
    image = sk.util.img_as_float(image)

    Imax = np.max(image)
    Imin = np.min(image)

    image = (image - Imin) / (Imax - Imin)

    image = sk.util.img_as_ubyte(image)

    sk.io.imsave(filename, image)


def segment_nuclei(image):

    filt_image = sk.filters.gaussian(image, 2)

    th = sk.filters.threshold_otsu(filt_image)

    mask = filt_image > th

    mask = sk.morphology.remove_small_holes(mask, max_size=40)
    mask = sk.morphology.remove_small_objects(mask, max_size=500)
    # mask = sk.morphology.remove_small_objects(mask, max_size=5000)

    # mask = sk.morphology.opening(mask, sk.morphology.disk(20))

    labels = sk.measure.label(mask)

    labels = sk.segmentation.clear_border(labels)

    from matplotlib import pyplot as plt

    plt.imshow(labels)
    plt.show()

    return labels


def measure_intensity(labels, image):

    # if image.dtype == float:
    #     # Convert back to 8-bit intensity
    #     image = sk.util.img_as_ubyte(image)

    props = sk.measure.regionprops_table(labels, image, properties=("intensity_mean",))

    return props["intensity_mean"]


def calculate_image_diff(ref, image):

    ref_f = ref.astype(np.float64)
    img_f = image.astype(np.float64)

    mae = np.max(np.abs(ref_f - img_f))

    # diff_pixels = ref - image

    # return np.mean(diff_pixels)
    return mae


def convert_ubyte(image):
    """
    Convert an image to a normalized ubyte

    Parameters
    ----------
    image : ndarray
        Input image
    """

    Imax = np.max(image)
    Imin = np.min(image)

    image = (image - Imin) / (Imax - Imin)

    image = sk.util.img_as_ubyte(image)

    return image


def main():

    # Load the original image
    # Note: Original image is uint16

    # img = sk.io.imread("../data/sample_BPAE-01_cropped.tif")
    # img = sk.io.imread(r"../demo_data/BPAE/BAPE_Cropped/BAPE_Cropped_c2_ORG.tif")
    img = sk.io.imread(r"../demo_data/BPAE/BAPE_Cropped/BAPE_Cropped_c1_ORG.tif")
    # ROI = [1100, 550, 1000, 1000]

    # img = img[ROI[1] : (ROI[1] + ROI[3]), ROI[0] : (ROI[0] + ROI[2]), 0]

    # img = sk.util.img_as_ubyte(img) # Note: JPEG compression does not work with 16-bit images so have to downsample
    img = convert_ubyte(img)

    # Save the original (but downconverted) image
    export_image("original.png", img)

    labels = segment_nuclei(img)
    intensity_original = measure_intensity(labels, img)

    # --- Compress images ---

    # TIFF (LZW - Lossless)
    tifffile.imwrite("image_lzw.tiff", img, compression="lzw")
    img_lzw_tiff = sk.io.imread("image_lzw.tiff")

    sk.io.imsave("img_lzw_tiff.png", img_lzw_tiff)
    intensity_lzw_tiff = measure_intensity(labels, img_lzw_tiff)
    diff_lzw = calculate_image_diff(img, img_lzw_tiff)

    print(f"LZW Image diff: {diff_lzw}")
    print(f"LZW Object intensities: {intensity_lzw_tiff}")

    # TIFF (JPEG - Lossy; Low compression)
    tifffile.imwrite(
        "image_jpeg_100.tiff", img, compression="jpeg", compressionargs={"level": 100}
    )

    # sk.io.imsave("image_jpeg.jpg", nucl, quality=20)
    img_jpeg100_tiff = sk.io.imread("image_jpeg_100.tiff")

    intensity_jpeg100_tiff = measure_intensity(labels, img_jpeg100_tiff)
    diff_jpeg100 = calculate_image_diff(img, img_jpeg100_tiff)

    print(f"JPEG100 Image diff: {diff_jpeg100}")
    print(f"JPEG100 Object intensities: {intensity_jpeg100_tiff}")

    # TIFF (JPEG - Lossy; High compression)
    tifffile.imwrite(
        "image_jpeg_50.tiff", img, compression="jpeg", compressionargs={"level": 50}
    )

    # sk.io.imsave("image_jpeg.jpg", nucl, quality=20)
    img_jpeg50_tiff = sk.io.imread("image_jpeg_50.tiff")

    intensity_jpeg50_tiff = measure_intensity(labels, img_jpeg50_tiff)
    diff_jpeg50 = calculate_image_diff(img, img_jpeg50_tiff)

    print(f"JPEG50 Image diff: {diff_jpeg50}")
    print(f"JPEG50 Object intensities: {intensity_jpeg50_tiff}")

    tifffile.imwrite(
        "image_jpeg_10.tiff", img, compression="jpeg", compressionargs={"level": 10}
    )

    # sk.io.imsave("image_jpeg.jpg", nucl, quality=20)
    img_jpeg10_tiff = sk.io.imread("image_jpeg_10.tiff")

    intensity_jpeg10_tiff = measure_intensity(labels, img_jpeg10_tiff)
    diff_jpeg10 = calculate_image_diff(img, img_jpeg10_tiff)

    print(f"JPEG10 Image diff: {diff_jpeg10}")
    print(f"JPEG10 Object intensities: {intensity_jpeg10_tiff}")

    # Test lossy
    import imageio.v3 as iio

    iio.imwrite("jpeg_100.jpg", img, quality=100)

    # sk.io.imsave("image_jpeg.jpg", nucl, quality=20)
    img_jpeg_100 = sk.io.imread("jpeg_100.jpg")

    intensity_jpeg100 = measure_intensity(labels, img_jpeg_100)
    diff_jpeg100 = calculate_image_diff(img, img_jpeg_100)

    print(f"JPEG100 Image diff: {diff_jpeg100}")
    print(f"JPEG100 Object intensities: {intensity_jpeg100}")

    iio.imwrite("jpeg_50.jpg", img, quality=50)

    # sk.io.imsave("image_jpeg.jpg", nucl, quality=20)
    img_jpeg_50 = sk.io.imread("jpeg_50.jpg")

    intensity_jpeg50 = measure_intensity(labels, img_jpeg_50)
    diff_jpeg50 = calculate_image_diff(img, img_jpeg_50)

    print(f"JPEG50 Image diff: {diff_jpeg50}")
    print(f"JPEG50 Object intensities: {intensity_jpeg50}")

    iio.imwrite("jpeg_10.jpg", img, quality=10)

    # sk.io.imsave("image_jpeg.jpg", nucl, quality=20)
    img_jpeg_10 = sk.io.imread("jpeg_10.jpg")

    intensity_jpeg10 = measure_intensity(labels, img_jpeg_10)
    diff_jpeg10 = calculate_image_diff(img, img_jpeg_10)

    print(f"JPEG10 Image diff: {diff_jpeg10}")
    print(f"JPEG10 Object intensities: {intensity_jpeg10}")

    print(f"Original intensity: {intensity_original}")


if __name__ == "__main__":
    main()
