import cv2

from resize_images import resize_images

input_folder = '../../Datasets/Original/SPAQ/images'
output_folder = '../../Datasets/SPAQ/resizeBilin=384x512'
target_size = (384, 512)

resize_images(input_folder, output_folder, target_size, cv2.INTER_LINEAR)
