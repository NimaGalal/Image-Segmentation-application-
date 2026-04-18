import numpy as np
import matplotlib.pyplot as plt
import cv2

img = cv2.imread("./cameraman.png")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gaussian_noise = np.random.normal(0, 1, gray.shape).astype('uint8')
noisy_img = cv2.add(gray, gaussian_noise)

sobelx = cv2.Sobel(noisy_img, cv2.CV_64F, 1, 0, ksize=3)
sobely = cv2.Sobel(noisy_img, cv2.CV_64F, 0, 1, ksize=3)
sobel_combined = cv2.magnitude(sobelx, sobely)
sobelImg = np.uint8(np.absolute(sobel_combined))

kernelx = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]])
kernely = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
prewittx = cv2.filter2D(noisy_img, -1, kernelx)
prewitty = cv2.filter2D(noisy_img, -1, kernely)
prewitt_final = cv2.addWeighted(prewittx, 0.5, prewitty, 0.5, 0)

_, thresh_sobel = cv2.threshold(sobelImg, 127, 255, cv2.THRESH_BINARY)
_, thresh_prewitt = cv2.threshold(prewitt_final, 127, 255, cv2.THRESH_BINARY)

titles = ['Original Grayscale', 'Noisy Image', 'Sobel Edge', 'Prewitt Edge', 'Thresh (Sobel)', 'Thresh (Prewitt)']
images = [gray, noisy_img, sobelImg, prewitt_final, thresh_sobel, thresh_prewitt]

plt.figure(figsize=(12, 8))
for i in range(6):
    plt.subplot(2, 3, i+1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.xticks([]), plt.yticks([])

plt.tight_layout()
plt.show()


def zero_crossing(img_float):
    zc = np.zeros_like(img_float,dtype=np.uint8)
    rows,cols = img_float.shape
    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            patch = img_float[i-1:i+2,j-1:j+2]
            min_val = patch.min()
            max_val = patch.max()
            if min_val < 0 and max_val > 0:
                zc[i, j] = 255
    return zc

laplacian = cv2.Laplacian(noisy_img, cv2.CV_64F)
laplacian_abs = np.uint8(np.absolute(laplacian))

blurred = cv2.GaussianBlur(noisy_img, (5, 5), sigmaX=1)
log_filter = cv2.Laplacian(blurred, cv2.CV_64F)

zc_laplacian = zero_crossing(laplacian)
zc_log = zero_crossing(log_filter)

fig, axes = plt.subplots(3, 3, figsize=(14, 10))
fig.suptitle('Image Segmentation: full Comparison', fontsize=14)

axes[0, 0].imshow(gray, cmap='gray')
axes[0, 0].set_title('Original Grayscale')

axes[0, 1].imshow(noisy_img, cmap='gray')
axes[0, 1].set_title('Noisy Image')

axes[0, 2].imshow(thresh_sobel, cmap='gray')
axes[0, 2].set_title('Sobel + Thresholding')

axes[1, 0].imshow(thresh_prewitt, cmap='gray')
axes[1, 0].set_title('Prewitt + Thresholding')

axes[1, 1].imshow(laplacian_abs, cmap='gray')
axes[1, 1].set_title('Laplacian Filter Output')

axes[1, 2].imshow(zc_laplacian, cmap='gray')
axes[1, 2].set_title('Laplacian + Zero Crossing')

axes[2, 0].imshow(np.uint8(np.absolute(log_filter)), cmap='gray')
axes[2, 0].set_title('Log Filter Output')

axes[2, 1].imshow(zc_log, cmap='gray')
axes[2, 1].set_title('Log + Zero Crossing')

axes[2, 2].axis('off')
axes[2, 2].text(0.5, 0.5,
    '1st Derivative: Sobel, Prewitt\n=> Thresholding\n\n2nd Derivative: Laplacian, LoG\n=> Zero Crossing',
    ha='center', va='center',fontsize=10,
    bbox=dict(boxstyle='round',facecolor='lightyellow', alpha=0.8))

for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])

plt.tight_layout()
plt.show()
