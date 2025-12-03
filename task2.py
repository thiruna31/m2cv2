import cv2
import numpy as np
from matplotlib import pyplot as plt
import os


DATASET_DIR = 'dataset/task2 dataset/' 

IMAGE_FILENAMES = [
    'task2_blue box.jpeg', 
    'task2_box.jpeg',
    'task2_card box.jpeg',
    'task2_letterpad.jpeg',
    'task2_note.jpeg',
    'task2_phone.jpeg',
    'task2_powerbank.jpeg',
    'task2_redbook.jpeg',
    'task2_remote.jpeg',
    'task2_source.jpg',
]


KERNEL_SIZE = 21 
SIGMA = 5        
SNR = 0.005      

def recover_channel(channel, ksize, sigma):
    """
    Applies Wiener Deconvolution (using the frequency domain) and sharpening
    to a single image channel.
    """
    rows, cols = channel.shape
    channel = channel.astype(np.float32)

    k_1d = cv2.getGaussianKernel(ksize, sigma)
    k_2d = np.outer(k_1d, k_1d)

    padded_k = np.zeros((rows, cols), dtype=np.float32)
    kh, kw = k_2d.shape
    padded_k[:kh, :kw] = k_2d

    kernel_fft_input = np.roll(np.roll(padded_k, -kh // 2, axis=0), -kw // 2, axis=1)

    img_fft = np.fft.fft2(channel)
    kernel_fft = np.fft.fft2(kernel_fft_input)

 
    kernel_conj = np.conj(kernel_fft)
    numerator = img_fft * kernel_conj
    denominator = (np.abs(kernel_fft) ** 2) + SNR
    
    restored_fft = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator!=0)
    
    restored = np.abs(np.fft.ifft2(restored_fft))
    
   
    max_val = np.percentile(restored, 99)
    min_val = np.min(restored)
    restored = np.clip(restored, min_val, max_val)
    restored = cv2.normalize(restored, None, 0, 255, cv2.NORM_MINMAX)

    sharpen_filter = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], dtype=np.float32)
    
    restored_float = restored.astype(np.float32)
    restored = cv2.filter2D(restored_float, -1, sharpen_filter)
    
    restored = np.clip(restored, 0, 255).astype(np.uint8)
    
    return restored


print(f"Total images to process: {len(IMAGE_FILENAMES)}")

for filename in IMAGE_FILENAMES:
    image_path = os.path.join(DATASET_DIR, filename)
    
   
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"❌ Error: Image '{filename}' was not found at '{image_path}'. Skipping.")
        continue
    
    print(f"✅ Processing: {filename}")
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

   
    blurred = cv2.GaussianBlur(img_rgb, (KERNEL_SIZE, KERNEL_SIZE), SIGMA)

    
    restored_channels = []
    for i in range(3):
        restored_channels.append(recover_channel(blurred[:,:,i], KERNEL_SIZE, SIGMA))

    restored = np.stack(restored_channels, axis=2)

   
    restored = cv2.convertScaleAbs(restored, alpha=1.2, beta=-10)

  
    plt.figure(figsize=(15, 6))
    plt.suptitle(f"Deconvolution Results for: {filename}", fontsize=16)

    plt.subplot(1, 3, 1); plt.imshow(img_rgb); plt.title("Original")
    plt.subplot(1, 3, 2); plt.imshow(blurred); plt.title("Blurred (Input to Deconv)")
    plt.subplot(1, 3, 3); plt.imshow(restored); plt.title("Restored (Wiener Deconv + Sharpen)")

    plt.show()

print("--- All image processing attempts completed. ---")