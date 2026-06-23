''' Demonstration of how smoothing changes image values

This script generates images which are filtered using different algorithms (although at the moment it's just Gaussian filtering), then generates plots to compare how the data has changed. The original image data is from the ThermoFisher FluoCells Prepared Slide #1 (F36924).

In this script, we only use the nuclear channel. A mask is first made from the original image. The same mask is used to measure nuclear intensity in the other channels.
'''

import numpy as np
import skimage as sk
import tifffile
from matplotlib import pyplot as plt


def export_image(filename, image):

    # Normalize the original image
    image = sk.util.img_as_float(image)

    Imax = np.max(image)
    Imin = np.min(image)

    image = (image - Imin) / (Imax - Imin)

    image = sk.util.img_as_ubyte(image)

    sk.io.imsave(filename, image)

def segment_nuclei(image):

    th = sk.filters.threshold_otsu(image)

    mask = image > th

    mask = sk.morphology.remove_small_holes(mask, max_size=40)
    mask = sk.morphology.remove_small_objects(mask, max_size=500)

    mask = sk.morphology.opening(mask, sk.morphology.disk(20))

    labels = sk.measure.label(mask)

    return labels

def measure_intensity(labels, image):

    if image.dtype == float:
        # Convert back to 8-bit intensity
        image = sk.util.img_as_ubyte(image)

    props = sk.measure.regionprops_table(labels, image, properties=("intensity_mean",))

    return props["intensity_mean"]

def calculate_image_diff(ref, image):

    diff_pixels = ref - image

    return np.mean(diff_pixels)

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

    img = sk.io.imread("../data/sample_BPAE-01_cropped.tif")  
    ROI = [1100, 550, 1000, 1000]

    img = img[ROI[1]:(ROI[1] + ROI[3]), ROI[0]:(ROI[0] + ROI[2]), 0]

    # img = sk.util.img_as_ubyte(img) # Note: JPEG compression does not work with 16-bit images so have to downsample
    img = convert_ubyte(img)

    # Save the original (but downconverted) image
    export_image("original.png", img)

    labels = segment_nuclei(img)

    # plt.imshow(labels)
    # plt.show()

    intensity_original = measure_intensity(labels, img)

    # Gaussian smoothing
    img_gaussian_filt = sk.filters.gaussian(img, 5)

    export_image("gaussian_filtered.png", img_gaussian_filt)
    intensity_gaussian_filt = measure_intensity(labels, img_gaussian_filt)
    print(intensity_original)
    print(intensity_gaussian_filt)

if __name__ == "__main__":
    main()
