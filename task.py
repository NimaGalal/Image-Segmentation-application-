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