import cv2

from resize_images import resize_images

input_folder = '../../Datasets/Original/LIVEitW/images'
output_folder = '../../Datasets/LIVEitW/images'
target_size = (512, 512)

resize_images(input_folder, output_folder, target_size, cv2.INTER_CUBIC)
