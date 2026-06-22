import skimage as sk
import tifffile
from matplotlib import pyplot as plt

ROI = [1100, 550, 1000, 1000]

img = sk.io.imread("../data/sample_BPAE-01_cropped.tif")
print(img.dtype)

img = img[ROI[1]:(ROI[1] + ROI[3]), ROI[0]:(ROI[0] + ROI[2]), :]

img = sk.util.img_as_ubyte(img) # Note: JPEG compression does not work with 16-bit images so have to downsample


nucl = img[..., 0]

print(nucl.shape)

th = sk.filters.threshold_otsu(nucl)

nucl_mask = nucl > th

nucl_mask = sk.morphology.remove_small_holes(nucl_mask, 40)
nucl_mask = sk.morphology.remove_small_objects(nucl_mask, 500)

nucl_mask = sk.morphology.opening(nucl_mask, sk.morphology.disk(20))

nucl_labels = sk.measure.label(nucl_mask)

# plt.imshow(nucl_labels)
# plt.show()
# plt.close()

# Measure intensity
data_raw = sk.measure.regionprops_table(nucl_labels, nucl, properties=("intensity_mean",))
print(data_raw)

# Gaussian smoothing

img_filt = sk.filters.gaussian(nucl, 5)
img_filt = sk.util.img_as_ubyte(img_filt)

data_filt = sk.measure.regionprops_table(nucl_labels, img_filt, properties=("intensity_mean",))

# Compression

tifffile.imwrite("image_lzw.tiff", nucl, compression="lzw")
tifffile.imwrite("image_jpeg.tiff", nucl, compression="jpeg", compressionargs={'level': 20})

# sk.io.imsave("image_jpeg.jpg", nucl, quality=20)

img_lzw = sk.io.imread("image_lzw.tiff")
data_lzw = sk.measure.regionprops_table(nucl_labels, img_lzw, properties=("intensity_mean",))

img_jpeg = sk.io.imread("image_jpeg.tiff")
data_jpeg = sk.measure.regionprops_table(nucl_labels, img_jpeg, properties=("intensity_mean",))

# Plot
plt.plot(data_raw["intensity_mean"])
plt.plot(data_filt["intensity_mean"])
plt.plot(data_lzw["intensity_mean"])
plt.plot(data_jpeg["intensity_mean"])
plt.show()

plt.close()

plt.imshow(img_jpeg)
plt.show()
