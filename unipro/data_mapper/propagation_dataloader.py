import hashlib
import os
import pickle
import torch
import numpy as np
from torch.utils.data import Dataset
import SimpleITK as sitk
from pathlib import Path
import random
from typing import List, Tuple, Dict, Optional


class Propagation3DDataset(Dataset):
    
    def __init__(self,
                 cfg,
                 *,
                 images_dir_name="image",
                 masks_dir_name="annotations",
                 mode='train',
                 transform=None,
                 three_channel=True,
                 propagation_stride=1,
                 use_all_labels=False,
            use_whole_volume=False):
        dataset_cfg = cfg.data
        self.mode = mode
        self.images_dir_name = images_dir_name
        self.masks_dir_name = masks_dir_name
        self.data_name_list = dataset_cfg.dataset_list
        self.dataset_weight = dataset_cfg.dataset_weight
        self.data_dir = Path(dataset_cfg.dataset_path)
        self.data_config = dataset_cfg.data_config
        self.queue_size = getattr(cfg.training, "queue_size", 10)
        self.max_queues_per_dataset = int(
            getattr(cfg.training, "max_queues_per_dataset", 0)
        )
        self.propagation_stride = propagation_stride
        self.use_all_labels = use_all_labels
        self.three_channel = three_channel
        self.transform = transform
        self.use_whole_volume = use_whole_volume
        self.empty_queue_ratio = float(getattr(cfg.training, "empty_queue_ratio", 0.25))
        self.queue_overlap = getattr(cfg.training, "queue_overlap", 4)
        self.precompute_overlapped_queues = getattr(cfg.training, "precompute_overlapped_queues", False)
        self.use_metadata_cache = getattr(cfg.training, "use_metadata_cache", True)
        self.segment_gap_threshold = getattr(cfg.training, "segment_gap_threshold", 5)

        self.dataset_path_list = []
        self.images_path_list = []
        self.masks_path_list = []
        
        for data_name in self.data_name_list:
            dataset_path = self.data_dir/ data_name / "Data"
            images_path = dataset_path / mode / self.images_dir_name
            masks_path = dataset_path / mode / self.masks_dir_name
            
            if not images_path.exists():
                raise FileNotFoundError(f"Image directory not found: {images_path}")
            if not masks_path.exists():
                raise FileNotFoundError(f"Mask directory not found: {masks_path}")
            
            self.dataset_path_list.append(dataset_path)
            self.images_path_list.append(images_path)
            self.masks_path_list.append(masks_path)
        
        self.metadata, self.ref_metadata, self.sample_weight_list = self.load_3d_metadata()
        if (not torch.distributed.is_available()) or (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0:
            print(f"Loaded {len(self.metadata)} 3D volumes for propagation learning")
        self.num_ref = getattr(dataset_cfg, "num_ref", 1)
    

    @staticmethod
    def _find_organ_segments(organ_slices: np.ndarray, gap_threshold: int = 5) -> List[Tuple[int, int]]:
        if organ_slices.size == 0:
            return []
        segments = []
        seg_start = int(organ_slices[0])
        seg_prev  = int(organ_slices[0])
        for s in organ_slices[1:]:
            s = int(s)
            if s - seg_prev > gap_threshold:
                segments.append((seg_start, seg_prev))
                seg_start = s
            seg_prev = s
        segments.append((seg_start, seg_prev))
        return segments

    def _get_metadata_cache_path(self) -> Path:
        key = "|".join([
            "v3",
            str(self.data_dir),
            self.mode,
            str(self.queue_size),
            str(self.queue_overlap),
            str(self.segment_gap_threshold),
            str(int(self.precompute_overlapped_queues)),
            ",".join(sorted(self.data_name_list)),
            str(self.max_queues_per_dataset),
        ])
        fingerprint = hashlib.md5(key.encode()).hexdigest()[:12]
        cache_dir = self.data_dir / ".queue_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir / f"queues_{self.mode}_qs{self.queue_size}_ol{self.queue_overlap}_{fingerprint}.pkl"

    def load_3d_metadata(self):
        cache_path = self._get_metadata_cache_path()
        is_rank0 = (
            (not torch.distributed.is_available())
            or (not torch.distributed.is_initialized())
            or torch.distributed.get_rank() == 0
        )
        if self.use_metadata_cache and cache_path.exists():
            if is_rank0:
                print(f"[Queue cache] Loading from {cache_path}")
            with open(cache_path, "rb") as f:
                cached = pickle.load(f)
            metadata   = cached["metadata"]
            ref_metadata = cached["ref_metadata"]
            weight_list  = cached["weight_list"]
            if is_rank0:
                total = len(metadata)
                print(f"[Queue cache] Loaded {total} entries")
                counts = {}
                for m in metadata:
                    counts[m["data_name"]] = counts.get(m["data_name"], 0) + 1
                for name, cnt in sorted(counts.items()):
                    print(f"  {name}: {cnt} queues ({cnt/total*100:.1f}%)")
            return metadata, ref_metadata, weight_list
        elif not self.use_metadata_cache and is_rank0:
            print("[Queue cache] Disabled (use_metadata_cache=false); recomputing metadata")

        metadata = []
        ref_metadata = []
        weight_list = []

        for idx, data_name in enumerate(self.data_name_list):
            images_path = self.images_path_list[idx]
            masks_path = self.masks_path_list[idx]
            ndim = self.data_config[data_name]["ndim"]
            
            img_name_list = [x.name for x in sorted(images_path.glob('*.nii.gz'))]
            if (not torch.distributed.is_available()) or (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0:
                print(f"Loading {data_name} {self.mode} 3D volumes...")
            
            for filename in img_name_list:
                img_path = images_path / filename
                mask_name = filename.split('.')[0] + "_gt.nii.gz"
                mask_path = masks_path / mask_name
                
                if not mask_path.exists():
                    print(f"Mask not found: {mask_path}")
                    continue
                
                itk_mask = sitk.ReadImage(str(mask_path))
                array_mask = sitk.GetArrayFromImage(itk_mask)
                num_slices = array_mask.shape[0]
                
                unique_labels = self.data_config[data_name]["unique_labels"]
                volume_labels = np.unique(array_mask[array_mask != 0])
                volume_labels = [int(l) for l in volume_labels if l in unique_labels]
                
                if len(volume_labels) == 0:
                    continue

                organ_ranges = {}
                for organ_id in volume_labels:
                    organ_slices = np.where(array_mask == organ_id)[0]
                    segments = self._find_organ_segments(organ_slices, self.segment_gap_threshold)
                    if segments:
                        organ_ranges[int(organ_id)] = segments

                if len(organ_ranges) == 0:
                    continue
                
                meta_record = {
                    'img_path': str(img_path),
                    'mask_path': str(mask_path),
                    'filename': filename,
                    'data_name': data_name,
                    'num_slices': num_slices,
                    'volume_labels': volume_labels,
                    'unique_labels': unique_labels,
                    'organ_ranges': organ_ranges,
                    'ndim': ndim
                }
                metadata.append(meta_record)
                ref_metadata.append({
                    'img_path': str(img_path),
                    'mask_path': str(mask_path),
                    'data_name': data_name,
                    'num_slices': num_slices,
                    'volume_labels': volume_labels,
                    'unique_labels': unique_labels,
                    'organ_ranges': organ_ranges,
                    'ndim': ndim
                })
                weight_list.append(self.dataset_weight[data_name])

        print(f"Total 3D volumes: {len(metadata)}")
        if self.precompute_overlapped_queues:
            metadata, weight_list = self._precompute_overlapped_queues_for_metadata(metadata, weight_list)
        
        if self.max_queues_per_dataset > 0:
            metadata, weight_list = self._cap_queues_per_dataset(
                metadata, weight_list, self.max_queues_per_dataset
            )

        print(f"Total quene numbers: {len(metadata)}")

        if self.use_metadata_cache:
            try:
                with open(cache_path, "wb") as f:
                    pickle.dump({"metadata": metadata, "ref_metadata": ref_metadata, "weight_list": weight_list}, f)
                if is_rank0:
                    print(f"[Queue cache] Saved {len(metadata)} entries to {cache_path}")
            except Exception as e:
                if is_rank0:
                    print(f"[Queue cache] Warning: failed to save cache ({e}); will recompute next run")

        return metadata, ref_metadata, weight_list

    def _cap_queues_per_dataset(self, metadata, weight_list, max_q):
        import random as _random

        by_ds = {}
        for i, m in enumerate(metadata):
            by_ds.setdefault(m.get("data_name", "?"), []).append(i)

        keep = []
        for name in sorted(by_ds):
            idxs = by_ds[name]
            if len(idxs) > max_q:
                idxs = sorted(_random.Random(20260726).sample(idxs, max_q))
            keep.extend(idxs)
        keep.sort()

        new_meta = [metadata[i] for i in keep]
        new_w = [weight_list[i] for i in keep]
        if int(os.environ.get("RANK", "0")) == 0:
            kept = {}
            for m in new_meta:
                kept[m.get("data_name", "?")] = kept.get(m.get("data_name", "?"), 0) + 1
            print(f"[Queue cap] max_queues_per_dataset={max_q}: "
                  f"{len(metadata)} -> {len(new_meta)} queues  {kept}")
        return new_meta, new_w

    def _generate_overlapped_queues(
        self,
        organ_min: int,
        organ_max: int,
        num_slices: int,
        queue_size: int = 10,
        overlap: int = 4,
    ) -> Tuple[List[List[int]], List[bool]]:
        seed = (organ_min + organ_max) // 2
        stride = max(1, queue_size - overlap)
        queues: List[List[int]] = []
        has_empty_end: List[bool] = []

        anchor = seed
        while anchor <= organ_max:
            queue = [min(anchor + i, num_slices - 1) for i in range(queue_size)]
            ends_with_empty = not (organ_min <= queue[-1] <= organ_max)
            queues.append(queue)
            has_empty_end.append(ends_with_empty)
            anchor += stride

        anchor = seed
        while anchor >= organ_min:
            queue = [max(anchor - i, 0) for i in range(queue_size)]
            ends_with_empty = not (organ_min <= queue[-1] <= organ_max)
            queues.append(queue)
            has_empty_end.append(ends_with_empty)
            anchor -= stride

        return queues, has_empty_end
    
    def _precompute_overlapped_queues_for_metadata(self, metadata: List[Dict], weight_list: List[float]) -> Tuple[List[Dict], List[float]]:
        expanded_metadata = []
        expanded_weight_list = []
        
        for volume_idx, volume_meta in enumerate(metadata):
            organ_ranges = volume_meta['organ_ranges']
            num_slices = volume_meta['num_slices']
            volume_weight = weight_list[volume_idx] if volume_idx < len(weight_list) else 1.0
            
            for organ_id, segments in organ_ranges.items():
                for seg_idx, (organ_min, organ_max) in enumerate(segments):
                    queues, has_empty_end_flags = self._generate_overlapped_queues(
                        organ_min=organ_min,
                        organ_max=organ_max,
                        num_slices=num_slices,
                        queue_size=self.queue_size,
                        overlap=self.queue_overlap,
                    )

                    for queue_idx, (slice_indices, ends_with_empty) in enumerate(zip(queues, has_empty_end_flags)):
                        queue_meta = volume_meta.copy()
                        queue_meta['organ_id'] = organ_id
                        queue_meta['seg_idx'] = seg_idx
                        queue_meta['queue_idx'] = queue_idx
                        queue_meta['slice_indices'] = slice_indices
                        queue_meta['queue_size'] = len(slice_indices)
                        expanded_metadata.append(queue_meta)
                        queue_weight = volume_weight * 10.0 if ends_with_empty else volume_weight
                        expanded_weight_list.append(queue_weight)
        
        if (not torch.distributed.is_available()) or (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0:
            print(f"Precomputed {len(expanded_metadata)} overlapped queues from {len(metadata)} volumes")
            print(f"  Expanded weight_list from {len(weight_list)} to {len(expanded_weight_list)}")
            organ_counts = {}
            organ_volume_counts = {}
            empty_end_queue_count = 0
            for meta in expanded_metadata:
                organ_id = meta['organ_id']
                organ_counts[organ_id] = organ_counts.get(organ_id, 0) + 1
            for volume_meta in metadata:
                organ_ranges = volume_meta.get('organ_ranges', {})
                for organ_id in organ_ranges.keys():
                    organ_volume_counts[organ_id] = organ_volume_counts.get(organ_id, 0) + 1
            empty_end_queue_count = sum(1 for w in expanded_weight_list if w > max(expanded_weight_list) * 0.5)
            print(f"  Queue distribution by organ: {organ_counts}")
            print(f"  Volumes per organ: {organ_volume_counts}")
            print(f"  Queues ending with empty frames: {empty_end_queue_count} (weighted 10x for priority sampling)")
        
        return expanded_metadata, expanded_weight_list
    
    def __len__(self):
        return len(self.metadata)
    
    def __getitem__(self, idx):
        volume_meta = self.metadata[idx]
        img_path = volume_meta['img_path']
        mask_path = volume_meta['mask_path']
        data_name = volume_meta['data_name']
        num_slices = volume_meta['num_slices']
        volume_labels = volume_meta['volume_labels']
        unique_labels = volume_meta['unique_labels']
        organ_ranges = volume_meta['organ_ranges']
        query_mapping = self.data_config[data_name]["query_mapping"]
        
        itk_img = sitk.ReadImage(img_path)
        itk_mask = sitk.ReadImage(mask_path)
        img_volume = sitk.GetArrayFromImage(itk_img)
        mask_volume = sitk.GetArrayFromImage(itk_mask)
        
        if self.precompute_overlapped_queues:
            chosen_organ = volume_meta['organ_id']
            slice_indices = volume_meta['slice_indices']
        else:
            chosen_organ = random.choice(list(organ_ranges.keys()))
            organ_min, organ_max = random.choice(organ_ranges[chosen_organ])
            
            if self.use_whole_volume:
                seed_slice = (organ_min + organ_max) // 2
                
                empty_slices_before = min(5, organ_min)
                empty_slices_after = min(5, num_slices - 1 - organ_max)
                
                queue_start = max(0, organ_min - empty_slices_before)
                queue_end = min(num_slices - 1, organ_max + empty_slices_after)
                
                slice_indices = list(range(queue_start, queue_end + 1))

                if random.random() < 0.5:
                    slice_indices = list(reversed(slice_indices))
            else:
                slice_indices = self._sample_slice_indices(
                    organ_min=organ_min,
                    organ_max=organ_max,
                    num_slices=num_slices,
                )
                if not slice_indices:
                    raise RuntimeError("Failed to sample propagation slice indices.")
                if random.random() < 0.5:
                    slice_indices = list(reversed(slice_indices))
        
        image_queue = []
        mask_queue = []
        presence_queue = []
        
        for slice_idx in slice_indices:
            slice_img = torch.from_numpy(img_volume[slice_idx]).float()
            slice_mask_raw = torch.from_numpy(mask_volume[slice_idx]).long()
            
            if self.three_channel:
                slice_img = slice_img.unsqueeze(0).repeat(3, 1, 1)
            else:
                slice_img = slice_img.unsqueeze(0)

            organ_mask = (slice_mask_raw == chosen_organ)
            slice_mask = torch.zeros_like(slice_mask_raw)
            slice_mask[organ_mask] = chosen_organ
            slice_has_organ = organ_mask.any().item()
            image_queue.append(slice_img)
            mask_queue.append(slice_mask)

            query_index = query_mapping.get(int(chosen_organ), [0])[0]
            presence_queue.append(torch.tensor([1.0 if slice_has_organ else 0.0], dtype=torch.float32))
            
        
        image_batch = torch.stack(image_queue, dim=0)
        mask_batch = torch.stack(mask_queue, dim=0)
        if self.transform:
            if hasattr(self.transform, "apply_to_queue"):
                transformed_images, transformed_masks = self.transform.apply_to_queue(
                    image_queue, mask_queue
                )
            else:
                transformed_images = []
                transformed_masks = []
                for i in range(len(image_queue)):
                    sample = {
                        'image': image_queue[i],
                        'sem_seg': mask_queue[i]
                    }
                    transformed = self.transform(sample)
                    transformed_images.append(transformed['image'])
                    transformed_masks.append(transformed['sem_seg'])
            image_batch = torch.stack(transformed_images, dim=0)
            mask_batch = torch.stack(transformed_masks, dim=0)

        actual_len = image_batch.shape[0]
        if actual_len < self.queue_size:
            pad = self.queue_size - actual_len
            image_batch = torch.cat([image_batch, image_batch[-1:].expand(pad, -1, -1, -1)], dim=0)
            mask_batch = torch.cat([mask_batch, mask_batch[-1:].expand(pad, -1, -1)], dim=0)
            presence_queue = presence_queue + [presence_queue[-1]] * pad
            slice_indices = slice_indices + [slice_indices[-1]] * pad

        target_list = []
        for slice_idx in range(mask_batch.shape[0]):
            slice_mask = mask_batch[slice_idx]
            organ_mask = (slice_mask == chosen_organ).unsqueeze(0)
            target = {
                "labels": torch.tensor([chosen_organ]).long(),
                "masks": organ_mask,
            }
            target_list.append(target)

        ref_images = []
        ref_masks = []
        external_refs = self.sample_reference_batch(
            current_meta=volume_meta,
            organ_id=chosen_organ,
            exclude_path=volume_meta["img_path"],
        )
        for img_tensor, mask_tensor in external_refs:
            if len(ref_images) >= self.num_ref:
                break
            ref_images.append(img_tensor)
            ref_masks.append(mask_tensor)
        
        if not ref_images:
            ref_images.append(image_batch[0])
            ref_masks.append(target_list[0]["masks"].float())

        while len(ref_images) < self.num_ref:
            ref_images.append(ref_images[-1])
            ref_masks.append(ref_masks[-1])

        ref_images_tensor = torch.stack(ref_images, dim=0)
        ref_masks_tensor = torch.stack(ref_masks, dim=0)
        sample = {
            'image_queue': image_batch,
            'mask_queue': mask_batch,
            'target_queue': target_list,
            'file_name': volume_meta['filename'],
            'data_name': data_name,
            'volume_labels': volume_labels,
            'queue_size': self.queue_size,
            'propagation_order': list(range(self.queue_size)),
            'presence_queue': presence_queue,
            'anchor_organ': chosen_organ,
            'slice_indices': slice_indices,
            'ref_images': ref_images_tensor,
            'ref_masks': ref_masks_tensor,
            'query_index': query_index,
        }
        
        return sample

    def _sample_slice_indices(self, organ_min: int, organ_max: int, num_slices: int) -> List[int]:
        stride = max(1, self.propagation_stride)
        max_span = stride * (self.queue_size - 1)
        empty_before = max(0, organ_min)
        empty_after = max(0, num_slices - organ_max - 1)
        use_empty = (
            self.empty_queue_ratio > 0
            and (empty_before > 0 or empty_after > 0)
            and random.random() < self.empty_queue_ratio
        )
        if use_empty:
            if empty_before > 0 and empty_after > 0:
                before_prob = empty_before / float(empty_before + empty_after)
                queue_type = "empty_before" if random.random() < before_prob else "empty_after"
            elif empty_before > 0:
                queue_type = "empty_before"
            else:
                queue_type = "empty_after"
        else:
            queue_prob = random.random()
        if queue_prob < 0.5:
            queue_type = "middle"
        elif queue_prob < 0.75:
            queue_type = "start"
        else:
            queue_type = "end"

        if queue_type == "empty_before":
            start_min = 0
            start_max = max(0, organ_min - 1 - max_span)
            if start_min == start_max:
                start_index = start_min
            else:
                start_index = random.randint(start_min, start_max)
        elif queue_type == "empty_after":
            start_min = organ_max + 1
            start_max = max(start_min, num_slices - 1 - max_span)
            if start_min == start_max:
                start_index = start_min
            else:
                start_index = random.randint(start_min, start_max)
        elif queue_type == "middle":
            start_min = organ_min
            start_max = max(organ_min, organ_max - max_span)
            if start_min == start_max:
                start_index = start_min
            else:
                margin = max(0, (start_max - start_min) // 4)
                center_min = start_min + margin
                center_max = start_max - margin
                if center_min > center_max:
                    center_min, center_max = start_min, start_max
                start_index = random.randint(center_min, center_max)
        elif queue_type == "start":
            start_index = organ_min
        else:
            start_index = max(organ_min, organ_max - max_span)

        slice_indices = []
        current = start_index
        for _ in range(self.queue_size):
            if queue_type in ("start", "empty_before", "empty_after"):
                clamped = max(0, min(current, num_slices - 1))
            else:
                clamped = max(organ_min, min(current, organ_max))
            slice_indices.append(clamped)
            if queue_type == "middle":
                current = min(current + stride, organ_max)
            elif queue_type in ("end", "empty_before", "empty_after"):
                current = min(current + stride, num_slices - 1)
            else:
                current = min(current + stride, organ_max)
        if len(slice_indices) < self.queue_size and slice_indices:
            pad_value = slice_indices[-1]
            slice_indices.extend([pad_value] * (self.queue_size - len(slice_indices)))

        return slice_indices
        
    def sample_reference_batch(
        self,
        current_meta: Dict,
        organ_id: int,
        exclude_path: Optional[str],
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        refs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        candidates = [
            meta
            for meta in self.ref_metadata
            if meta["data_name"] == current_meta["data_name"]
            and meta["ndim"] == current_meta["ndim"]
            and meta["img_path"] != exclude_path
        ]
        random.shuffle(candidates)

        for meta in candidates:
            if len(refs) >= self.num_ref:
                break

            ref_mask_volume = sitk.GetArrayFromImage(sitk.ReadImage(meta["mask_path"]))
            mask_presence = np.any(ref_mask_volume == organ_id, axis=(1, 2))
            valid_indices = np.where(mask_presence)[0]
            if valid_indices.size == 0:
                continue

            slice_idx = int(np.median(valid_indices))
            ref_img_volume = sitk.GetArrayFromImage(sitk.ReadImage(meta["img_path"]))

            ref_img = torch.from_numpy(ref_img_volume[slice_idx]).float()
            if self.three_channel:
                ref_img = ref_img.unsqueeze(0).repeat(3, 1, 1)
            else:
                ref_img = ref_img.unsqueeze(0)

            ref_mask = torch.from_numpy(ref_mask_volume[slice_idx]).long()
            ref_mask = torch.where(ref_mask == organ_id, organ_id, torch.tensor(0, dtype=torch.long))

            if self.transform:
                transformed = self.transform({'image': ref_img, 'sem_seg': ref_mask})
                ref_img = transformed['image']
                ref_mask = transformed['sem_seg']

            binary_mask = (ref_mask == organ_id).float().unsqueeze(0)
            refs.append((ref_img, binary_mask))

        return refs

class Propagation3DCollateFn:
    def __init__(self, pad_queues=True):
        self.pad_queues = pad_queues
    
    def __call__(self, batch):
        if len(batch) == 0:
            return None
        
        max_queue_size = max([s['queue_size'] for s in batch])
        
        batched_samples = []
        
        for sample in batch:
            batched_samples.append({
                'image_queue': sample['image_queue'],
                'mask_queue': sample['mask_queue'],
                'target_queue': sample['target_queue'],
                'file_name': sample['file_name'],
                'data_name': sample['data_name'],
                'presence_queue': sample['presence_queue'],
                'queue_size': sample['queue_size'],
                'propagation_order': sample['propagation_order'],
                'anchor_organ': sample['anchor_organ'],
                'slice_indices': sample['slice_indices'],
                'ref_images': sample['ref_images'],
                'ref_masks': sample['ref_masks'],
                'query_index': sample['query_index'],
            })
        
        batched_image_queues = torch.stack([s['image_queue'] for s in batched_samples], dim=0)
        batched_mask_queues = torch.stack([s['mask_queue'] for s in batched_samples], dim=0)
        batched_ref_images = torch.stack([s['ref_images'] for s in batched_samples], dim=0)
        batched_ref_masks = torch.stack([s['ref_masks'] for s in batched_samples], dim=0)
        return {
            'image_queues': batched_image_queues,
            'mask_queues': batched_mask_queues,
            'target_queues': [s['target_queue'] for s in batched_samples],
            'file_names': [s['file_name'] for s in batched_samples],
            'data_names': [s['data_name'] for s in batched_samples],
            'queue_sizes': [s['queue_size'] for s in batched_samples],
            'propagation_orders': [s['propagation_order'] for s in batched_samples],
            'presence_queues': [s['presence_queue'] for s in batched_samples],
            'anchor_organs': [s['anchor_organ'] for s in batched_samples],
            'slice_indices': [s['slice_indices'] for s in batched_samples],
            'ref_imgs': batched_ref_images,
            'ref_masks': batched_ref_masks,
            'query_indices': [s['query_index'] for s in batched_samples],
        }
