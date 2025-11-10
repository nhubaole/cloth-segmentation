import os
import json

from tqdm import tqdm
from PIL import Image
import numpy as np
import cv2

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

from data.base_dataset import Normalize_image
from utils.saving_utils import load_checkpoint_mgpu
from utils.keypoint_extractor import KeypointExtractor

from networks.u2net import U2NET

device = "cpu"

image_dir = "input_images"
result_dir = "output_images"
keypoints_dir = "keypoints_output"
checkpoint_path = os.path.join("trained_checkpoint", "cloth_segm_u2net_latest.pth")
do_palette = True
extract_keypoints = True  # Set to True to extract keypoints
visualize_keypoints = True  # Set to True to visualize keypoints on images


def get_palette(num_cls):
    """Returns the color map for visualizing the segmentation mask.
    Args:
        num_cls: Number of classes
    Returns:
        The color map
    """
    n = num_cls
    palette = [0] * (n * 3)
    for j in range(0, n):
        lab = j
        palette[j * 3 + 0] = 0
        palette[j * 3 + 1] = 0
        palette[j * 3 + 2] = 0
        i = 0
        while lab:
            palette[j * 3 + 0] |= ((lab >> 0) & 1) << (7 - i)
            palette[j * 3 + 1] |= ((lab >> 1) & 1) << (7 - i)
            palette[j * 3 + 2] |= ((lab >> 2) & 1) << (7 - i)
            i += 1
            lab >>= 3
    return palette


transforms_list = []
transforms_list += [transforms.ToTensor()]
transforms_list += [Normalize_image(0.5, 0.5)]
transform_rgb = transforms.Compose(transforms_list)

net = U2NET(in_ch=3, out_ch=4)
net = load_checkpoint_mgpu(net, checkpoint_path)
net = net.to(device)
net = net.eval()

palette = get_palette(4)

# Initialize keypoint extractor if needed
keypoint_extractor = None
if extract_keypoints:
    keypoint_extractor = KeypointExtractor()
    os.makedirs(keypoints_dir, exist_ok=True)

images_list = sorted(os.listdir(image_dir))
pbar = tqdm(total=len(images_list))
for image_name in images_list:
    img = Image.open(os.path.join(image_dir, image_name)).convert("RGB")
    image_tensor = transform_rgb(img)
    image_tensor = torch.unsqueeze(image_tensor, 0)

    output_tensor = net(image_tensor.to(device))
    output_tensor = F.log_softmax(output_tensor[0], dim=1)
    output_tensor = torch.max(output_tensor, dim=1, keepdim=True)[1]
    output_tensor = torch.squeeze(output_tensor, dim=0)
    output_tensor = torch.squeeze(output_tensor, dim=0)
    output_arr = output_tensor.cpu().numpy()

    output_img = Image.fromarray(output_arr.astype("uint8"), mode="L")
    if do_palette:
        output_img.putpalette(palette)
    output_img.save(os.path.join(result_dir, image_name[:-3] + "png"))

    # Extract keypoints if enabled
    if extract_keypoints and keypoint_extractor is not None:
        keypoints_dict = keypoint_extractor.extract_all_keypoints(output_arr)
        
        # Save keypoints to JSON
        json_filename = os.path.join(keypoints_dir, image_name[:-3] + "json")
        with open(json_filename, 'w') as f:
            json.dump(keypoints_dict, f, indent=2)
        
        # Visualize keypoints if enabled
        if visualize_keypoints:
            # Convert PIL image to numpy array for OpenCV
            img_array = np.array(img)
            # Convert RGB to BGR for OpenCV
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
            # Draw keypoints
            vis_image = keypoint_extractor.visualize_keypoints(img_bgr, keypoints_dict)
            
            # Convert back to RGB and save
            vis_image_rgb = cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB)
            vis_pil = Image.fromarray(vis_image_rgb)
            vis_filename = os.path.join(result_dir, image_name[:-3] + "_keypoints.png")
            vis_pil.save(vis_filename)

    pbar.update(1)

pbar.close()