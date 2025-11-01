import h5py
import numpy as np
import matplotlib.image as mpimg
from tqdm import tqdm
import os
import json


def clear_screen():
    import platform
    if platform.system() == 'Windows':
        os.system('cls')
        return
    os.system('clear')


def make_folder(target_folder):
    if not os.path.isdir(target_folder):
        print(f'Creating {target_folder} folder')
        os.makedirs(target_folder, exist_ok=True)


def get_image_data(filename, path):
    path = os.path.join(path, filename + '.mat')
    with h5py.File(path, 'r') as file:
        image = np.array(file['cjdata']['image'])
        mask = np.array(file['cjdata']['tumorMask'])
        label = int(np.array(file['cjdata']['label']).item())
    return {'image': image, 'mask': mask, 'label': label}


def save_image_data(filename, path, data):
    path_image = os.path.join(path, filename + '.png')
    path_mask = os.path.join(path, filename + '_mask.png')
    def to_uint8(arr):
        arr = arr.astype(np.float32)
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
        return (arr * 255).astype(np.uint8)

    mpimg.imsave(path_image, to_uint8(data['image']), cmap='gray')
    mpimg.imsave(path_mask, to_uint8(data['mask']), cmap='gray')


def main():
    total_images = 3064
    data_read_path = os.path.join('dataset', 'mat_dataset')
    data_save_path = os.path.join('dataset', 'orig_png_dataset')

    clear_screen()
    make_folder(data_save_path)

    print(f'Starting to save images in {data_save_path}')

    labels_dict = {}

    for i in tqdm(range(1, total_images + 1)):
        filename_str = str(i)
        try:
            data = get_image_data(filename_str, data_read_path)
            output_name = str(i - 1)
            save_image_data(output_name, data_save_path, data)
            labels_dict[output_name] = data['label']
        except Exception as e:
            print(f"\nОшибка при обработке {filename_str}.mat: {e}")
            continue

    labels_path = os.path.join('dataset', 'labels.json')
    with open(labels_path, 'w') as f:
        json.dump(labels_dict, f, indent=2)


if __name__ == "__main__":
    main()