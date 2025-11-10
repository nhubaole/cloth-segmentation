import os
import copy
import cv2
import numpy as np
from collections import OrderedDict

import torch


def load_checkpoint(model, checkpoint_path):
    if not os.path.exists(checkpoint_path):
        print("----No checkpoints at given path----")
        return
    model.load_state_dict(torch.load(checkpoint_path, map_location=torch.device("cpu")))
    print("----checkpoints loaded from path: {}----".format(checkpoint_path))
    return model


def load_checkpoint_mgpu(model, checkpoint_path):
    if not os.path.exists(checkpoint_path):
        print("----No checkpoints at given path----")
        return
    model_state_dict = torch.load(checkpoint_path, map_location=torch.device("cpu"))
    new_state_dict = OrderedDict()
    
    # Get the model's expected keys
    model_keys = set(model.state_dict().keys())
    
    # Build a mapping from suffix to full model keys for faster lookup
    suffix_to_keys = {}
    for model_key in model_keys:
        # Create mappings for keys without stage prefix
        parts = model_key.split('.', 1)
        if len(parts) > 1:
            suffix = parts[1]
            if suffix not in suffix_to_keys:
                suffix_to_keys[suffix] = []
            suffix_to_keys[suffix].append(model_key)
    
    # Track which model keys have been assigned to avoid duplicates
    used_model_keys = set()
    
    for k, v in model_state_dict.items():
        name = k
        
        # Remove leading dot if present
        if name.startswith('.'):
            name = name[1:]
        
        # Remove `module.` prefix if present
        if name.startswith('module.'):
            name = name[7:]
        
        # Skip invalid keys
        if name in ['eight', 'ias'] or name in ['.weight', '.bias']:
            continue
        
        # Skip num_batches_tracked if model doesn't have it
        if 'num_batches_tracked' in name and name not in model_keys:
            continue
        
        # If the key matches exactly, use it
        if name in model_keys:
            if name not in used_model_keys:
                new_state_dict[name] = v
                used_model_keys.add(name)
            continue
        
        # Try to find matching key by suffix
        # Check if removing stage prefix from model keys gives us this name
        if name in suffix_to_keys:
            # Find the first unused match
            matched = False
            for model_key in suffix_to_keys[name]:
                if model_key not in used_model_keys:
                    new_state_dict[model_key] = v
                    used_model_keys.add(model_key)
                    matched = True
                    break
            if matched:
                continue
        
        # Try adding stage prefixes
        stage_prefixes = ['stage1', 'stage2', 'stage3', 'stage4', 'stage5', 'stage6', 
                         'stage5d', 'stage4d', 'stage3d', 'stage2d', 'stage1d']
        found = False
        for prefix in stage_prefixes:
            potential_key = f"{prefix}.{name}"
            if potential_key in model_keys and potential_key not in used_model_keys:
                new_state_dict[potential_key] = v
                used_model_keys.add(potential_key)
                found = True
                break
        
        # If still no match, skip this key (unless it's a critical key)
        if not found:
            # Only skip if it's not a critical key (side* or outconv)
            if not (name.startswith('side') or name.startswith('outconv')):
                continue
    
    # Load with strict=False to allow partial loading
    missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
    if missing_keys:
        print(f"----Warning: Missing keys in checkpoint: {len(missing_keys)} keys----")
        if len(missing_keys) < 20:  # Only print if not too many
            for key in missing_keys[:10]:
                print(f"  Missing: {key}")
    if unexpected_keys:
        print(f"----Warning: Unexpected keys in checkpoint: {len(unexpected_keys)} keys----")
        if len(unexpected_keys) < 20:  # Only print if not too many
            for key in unexpected_keys[:10]:
                print(f"  Unexpected: {key}")
    
    print("----checkpoints loaded from path: {}----".format(checkpoint_path))
    return model


def save_checkpoint(model, save_path):
    print(save_path)
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))
    torch.save(model.state_dict(), save_path)


def save_checkpoints(opt, itr, net):
    save_checkpoint(
        net,
        os.path.join(opt.save_dir, "checkpoints", "itr_{:08d}_u2net.pth".format(itr)),
    )