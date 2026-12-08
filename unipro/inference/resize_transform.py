import torch
import torch.nn.functional as F


class SegmentationPreprocessor:
    def __init__(self, long_size=512):
        self.long_size = long_size

    def resize_and_pad(self, img_tensor, mask):
        c, h, w = img_tensor.shape
        scale = self.long_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)

        resized_img = F.interpolate(img_tensor.unsqueeze(0), size=(new_h, new_w),
                                    mode='bilinear', align_corners=False)
        resized_mask = F.interpolate(mask.unsqueeze(0).unsqueeze(0).float(), size=(new_h, new_w),
                                     mode='nearest')
        pad_h = self.long_size - new_h
        pad_w = self.long_size - new_w

        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left

        padded_image = F.pad(resized_img, (pad_left, pad_right, pad_top, pad_bottom), value=0).squeeze(0)
        padded_mask = F.pad(resized_mask, (pad_left, pad_right, pad_top, pad_bottom), value=0).squeeze(0).squeeze(
            0).long()
        return padded_image, padded_mask, (h, w), (pad_top, pad_bottom, pad_left, pad_right), scale

    def unpad_and_resize(self, tensor, original_size, pad):
        pad_top, pad_bottom, pad_left, pad_right = pad
        _, h, w = tensor.shape
        cropped = tensor[:, pad_top:h - pad_bottom, pad_left:w - pad_right]
        resized = F.interpolate(cropped.unsqueeze(0), size=original_size,
                                mode='bilinear').squeeze(0)
        return resized

    def map_valid_points_back(self, points, labels, original_size, pad, scale_factor):
        pad_top, pad_bottom, pad_left, pad_right = pad
        orig_h, orig_w = original_size

        valid_mask = labels > -1
        valid_points = points[valid_mask]
        valid_labels = labels[valid_mask]

        unpad_x = valid_points[:, 0] - pad_left
        unpad_y = valid_points[:, 1] - pad_top

        scale_x = 1 / scale_factor
        scale_y = 1 / scale_factor

        orig_x = (unpad_x * scale_x).round().long()
        orig_y = (unpad_y * scale_y).round().long()

        mapped_points = torch.stack([orig_x, orig_y], dim=1)
        return mapped_points, valid_labels
