import torch
import numpy as np
import cv2
from scipy.ndimage import label, center_of_mass


class PointSampler:

    def __init__(self,
                 num_positive_extra=2,
                 num_negative_extra=3,
                 negative_bg_prob=1,
                 negative_other_prob=0.2,
                 negative_border_prob=0.4,
                 spacial_dim=2,
                 use_border_masks=True,
                 fix_extra_point_num=None):

        self.batch_size = 8
        self.num_positive_extra = num_positive_extra
        self.num_negative_extra = num_negative_extra
        self.fix_extra_point_num = fix_extra_point_num
        self.use_border_masks = use_border_masks
        self.negative_bg_prob = negative_bg_prob
        self.negative_other_prob = negative_other_prob
        self.negative_border_prob = negative_border_prob
        self.spacial_dim = spacial_dim


    def get_next_points(self, batch_data, device, click_index, pred_thresh=0.499):
        self.batch_size = len(batch_data)
        assert click_index > 0
        for bs in range(self.batch_size):
            file_name = batch_data[bs]['file_name']
            masks = batch_data[bs]['target']['masks'].int().to(device)
            seg_result = batch_data[bs]['seg_result']
            seg_result = (seg_result > 0.5).int().to(device)

            if not isinstance(masks, torch.Tensor):
                raise TypeError("Input must be a PyTorch tensor")

            num_label, height, width = masks.shape
            labels = batch_data[bs]['target']['labels'].to(device)
            points_list = batch_data[bs]['points_list']
            new_point_list = []

            for i in range(num_label):
                points, point_labels = points_list[i]
                gt_array = masks[i].cpu().numpy()
                pred_array = seg_result.cpu().numpy()

                fn_mask = np.logical_and(gt_array, pred_array < pred_thresh)
                fp_mask = np.logical_and(np.logical_not(gt_array), pred_array > pred_thresh)

                fn_mask = np.pad(fn_mask, ((1, 1), (1, 1)), 'constant').astype(np.uint8)
                fp_mask = np.pad(fp_mask, ((1, 1), (1, 1)), 'constant').astype(np.uint8)

                fn_mask_dt = cv2.distanceTransform(fn_mask, cv2.DIST_L2, 5)[1:-1, 1:-1]
                fp_mask_dt = cv2.distanceTransform(fp_mask, cv2.DIST_L2, 5)[1:-1, 1:-1]

                fn_max_dist = np.max(fn_mask_dt)
                fp_max_dist = np.max(fp_mask_dt)

                is_positive = fn_max_dist > fp_max_dist
                dt = fn_mask_dt if is_positive else fp_mask_dt
                inner_mask = dt > max(fn_max_dist, fp_max_dist) / 3.0
                indices = np.argwhere(inner_mask)

                if len(indices) > 0:
                    coords = indices[np.random.randint(0, len(indices))]
                    new_point = torch.tensor([coords[0], coords[1]], device=device).unsqueeze(0)
                    if is_positive:
                        new_points = torch.cat((points, new_point), dim=0)
                        new_labels = torch.cat((point_labels, torch.tensor([1], device=device)), dim=0)
                    else:
                        new_points = torch.cat((points, new_point), dim=0)
                        new_labels = torch.cat((point_labels, torch.tensor([0], device=device)), dim=0)
                else:
                    new_point = torch.tensor([-1, -1], device=device).unsqueeze(0)
                    new_points = torch.cat((points, new_point), dim=0)
                    new_labels = torch.cat((point_labels, torch.tensor([-1], device=device)), dim=0)

                new_points_tuple = (new_points, new_labels)
                new_point_list.append(new_points_tuple)

            batch_data[bs]['points_list'] = new_point_list

            batch_data[bs]['click_index'] = click_index

        return batch_data

    def get_next_points_component(self, batch_data, device, click_index, pred_thresh=0.499):
        self.batch_size = len(batch_data)
        assert click_index > 0
        for bs in range(self.batch_size):
            file_name = batch_data[bs]['file_name']
            masks = batch_data[bs]['target']['masks'].int().to(device)
            seg_result = batch_data[bs]['seg_result']
            seg_result = (seg_result > 0.5).int().to(device)
            assert seg_result.shape == masks.shape, (f"Shape mismatch: Expected masks of shape {masks.shape}, "
                                                     f"but got segmentation results of shape {seg_result.shape}")
            if not isinstance(masks, torch.Tensor):
                raise TypeError("Input must be a PyTorch tensor")

            num_label, height, width = masks.shape
            points_list = batch_data[bs]['points_list']
            pos_point_list = batch_data[bs]['pos_point_list']
            neg_point_list = batch_data[bs]['neg_point_list']
            new_point_list = []
            new_pos_point_list = []
            new_neg_point_list = []

            for i in range(num_label):
                points, point_labels = points_list[i]
                pos_points, pos_labels = pos_point_list[i]
                neg_points, neg_labels = neg_point_list[i]
                gt_array = masks[i]
                pred_array = seg_result[i]
                gt_array = gt_array.to(torch.bool)
                pred_array = pred_array.to(torch.bool)

                fn_mask = torch.logical_and(gt_array, torch.logical_not(pred_array))
                fp_mask = torch.logical_and(torch.logical_not(gt_array), pred_array)
                del gt_array, pred_array

                fn_mask = fn_mask.cpu().numpy()
                fp_mask = fp_mask.cpu().numpy()

                largest_fn_component = self.get_largest_connected_component(fn_mask)
                largest_fp_component = self.get_largest_connected_component(fp_mask)

                fn_size = largest_fn_component.sum()
                fp_size = largest_fp_component.sum()

                is_positive = fn_size > fp_size
                largest_component = largest_fn_component if is_positive else largest_fp_component

                largest_component = largest_component.astype(np.uint8)

                padded_component = np.pad(largest_component, ((1, 1), (1, 1)), 'constant')
                dt = cv2.distanceTransform(padded_component, cv2.DIST_L2, 5)[1:-1, 1:-1]

                inner_mask = dt > dt.max() / 3.0
                indices = np.argwhere(inner_mask)

                if inner_mask.sum() > 0:
                    centroid = center_of_mass(inner_mask)
                    centroid = np.round(centroid).astype(int)
                    if largest_component[centroid[0], centroid[1]]:
                        new_point = torch.tensor([centroid[0], centroid[1]], device=device).unsqueeze(0)
                    else:
                        coords = indices[np.random.randint(0, len(indices))]
                        new_point = torch.tensor([coords[0], coords[1]], device=device).unsqueeze(0)

                    if is_positive:
                        new_points = torch.cat((points, new_point), dim=0)
                        new_labels = torch.cat((point_labels, torch.tensor([1], device=device)), dim=0)
                        pos_points = torch.cat((new_point, pos_points), dim=0)
                        pos_labels = torch.cat((torch.tensor([1], device=device), pos_labels), dim=0)

                        neg_points = torch.cat((torch.tensor([-10, -10], device=device).unsqueeze(0), neg_points), dim=0)
                        neg_labels = torch.cat((torch.tensor([-1], device=device), neg_labels), dim=0)
                    else:
                        neg_points = torch.cat((new_point, neg_points), dim=0)
                        neg_labels = torch.cat((torch.tensor([0], device=device), neg_labels), dim=0)
                        new_points = torch.cat((points, new_point), dim=0)
                        new_labels = torch.cat((point_labels, torch.tensor([0], device=device)), dim=0)

                        pos_points = torch.cat((torch.tensor([-10, -10], device=device).unsqueeze(0), pos_points), dim=0)
                        pos_labels = torch.cat((torch.tensor([-1], device=device), pos_labels), dim=0)

                else:
                    new_point = torch.tensor([-10, -10], device=device).unsqueeze(0)
                    new_points = torch.cat((points, new_point), dim=0)
                    new_labels = torch.cat((point_labels, torch.tensor([-1], device=device)), dim=0)
                    pos_points = torch.cat((torch.tensor([-10, -10], device=device).unsqueeze(0), pos_points),
                                           dim=0)
                    pos_labels = torch.cat((torch.tensor([-1], device=device), pos_labels), dim=0)
                    neg_points = torch.cat((torch.tensor([-10, -10], device=device).unsqueeze(0), neg_points),
                                           dim=0)
                    neg_labels = torch.cat((torch.tensor([-1], device=device), neg_labels), dim=0)

                new_point_list.append((new_points, new_labels))
                new_pos_point_list.append((pos_points, pos_labels))
                new_neg_point_list.append((neg_points, neg_labels))

            batch_data[bs]['points_list'] = new_point_list
            batch_data[bs]['pos_point_list'] = new_pos_point_list
            batch_data[bs]['neg_point_list'] = new_neg_point_list
            batch_data[bs]['click_index'] = click_index

        return batch_data


    def initial_test_points(self, batch_data, device, fix_extra_point_num=20):
        self.batch_size = len(batch_data)

        for bs in range(self.batch_size):
            masks = batch_data[bs]['target']['masks'].to(device).int()
            if not isinstance(masks, torch.Tensor):
                raise TypeError("Input must be a PyTorch tensor")

            num_class, height, width = masks.shape
            labels = batch_data[bs]['target']['labels'].to(device)
            points_list = []
            pos_point_list = []
            neg_point_list = []

            half_fix_extra_point_num = 1

            for i in range(num_class):
                points = torch.zeros((0, 2), device=device, dtype=torch.long)
                point_labels = torch.zeros((0), device=device, dtype=torch.long)

                if fix_extra_point_num is None:
                    left_point_num = self.num_positive_extra + self.num_negative_extra + 1 - labels.shape[0]
                else:
                    left_point_num = fix_extra_point_num + 1 - labels.shape[0]

                ignore_points = torch.full((left_point_num, 2), -10, device=device, dtype=torch.long)
                points = torch.cat((points, ignore_points), dim=0)
                ignore_labels = torch.full((left_point_num,), -1, device=device, dtype=torch.long)
                point_labels = torch.cat((point_labels, ignore_labels))

                points_list.append((points, point_labels))

                pos_ignore_points = torch.empty((0, 2), device=device, dtype=torch.long)
                pos_ignore_labels = torch.empty((0,), device=device, dtype=torch.long)
                pos_point_list.append((pos_ignore_points, pos_ignore_labels))

                neg_ignore_points = torch.empty((0, 2), device=device, dtype=torch.long)
                neg_ignore_labels = torch.empty((0,), device=device, dtype=torch.long)
                neg_point_list.append((neg_ignore_points, neg_ignore_labels))

            batch_data[bs]['points_list'] = points_list
            batch_data[bs]['pos_point_list'] = pos_point_list
            batch_data[bs]['neg_point_list'] = neg_point_list

        return batch_data


    @staticmethod
    def get_largest_connected_component(mask):
        labeled_array, num_features = label(mask)
        if num_features == 0:
            return mask

        sizes = [np.sum(labeled_array == i + 1) for i in range(num_features)]
        largest_component_label = np.argmax(sizes) + 1

        largest_component = (labeled_array == largest_component_label).astype(np.uint8)
        return largest_component
