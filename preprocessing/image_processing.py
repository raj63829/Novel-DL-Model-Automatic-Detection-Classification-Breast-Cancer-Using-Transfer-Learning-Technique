import cv2
import numpy as np

def apply_median_blur(img, kernel_size=3):
    """
    Remove noise using median blur.
    Input image can be grayscale or BGR.
    """
    return cv2.medianBlur(img, kernel_size)

def apply_histogram_equalization(img):
    """
    Apply histogram equalization to improve contrast.
    If image is BGR, convert to YCrCb, equalize Y channel, and convert back.
    If image is grayscale, equalize directly.
    """
    if len(img.shape) == 2:
        return cv2.equalizeHist(img)
    else:
        # For color images
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

def apply_otsu_segmentation(img):
    """
    Segment the breast tissue from the background using Otsu's thresholding.
    Returns:
        - mask: Binary threshold mask (uint8)
        - segmented: Segmented (masked) image (uint8)
    """
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
        
    # Otsu's thresholding
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Mask the original image
    segmented = cv2.bitwise_and(img, img, mask=mask)
    return mask, segmented

def resize_image(img, target_size=(224, 224)):
    """
    Resize image to the target dimensions.
    """
    return cv2.resize(img, target_size)

def preprocess_image_pipeline(image_path, target_size=(224, 224)):
    """
    Full preprocessing pipeline:
    1. Load image using OpenCV (BGR)
    2. Apply Median Blur for noise removal
    3. Apply Otsu thresholding to segment breast tissue
    4. Apply Histogram Equalization on the segmented image for contrast enhancement
    5. Resize preprocessed image and segmented image to target size
    Returns:
        - raw_img: Original image loaded
        - preprocessed_img: Final preprocessed image for display (uint8)
        - normalized_img: Scaled image ready for DL models (float32, [0,1])
        - segmented_img: Segmented (masked) image at target size (uint8)
    """
    raw_img = cv2.imread(image_path)
    if raw_img is None:
        raise ValueError(f"Could not load image from {image_path}")
        
    # 1. Noise removal
    denoised = apply_median_blur(raw_img, 3)
    
    # 2. Otsu Segmentation
    _, segmented = apply_otsu_segmentation(denoised)
    
    # 3. Histogram Equalization
    equalized = apply_histogram_equalization(segmented)
    
    # 4. Resize
    preprocessed_img = resize_image(equalized, target_size)
    segmented_img = resize_image(segmented, target_size)
    
    # 5. Normalization
    normalized_img = preprocessed_img.astype(np.float32) / 255.0
    
    return raw_img, preprocessed_img, normalized_img, segmented_img
