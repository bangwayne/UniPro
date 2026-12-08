import logging
import torch
from torch.nn import functional as F
from .resize_transform import SegmentationPreprocessor
from ..UniPro_model import UniProModel
from ..utils.point_sampler import PointSampler
from ..modeling.point_encoder.point_feature_map_encoder import get_batch_point_feature_map

log = logging.getLogger()


class InferenceCore(UniProModel):
    def __init__(self, cfg):
        super().__init__(cfg)

        self.iter_num = cfg.testing.iter_num
        self.testing_click_mode = cfg.testing.testing_click_mode
        self.num_ref = cfg.testing.num_ref
        self.long_size = cfg.model.setting.long_side_size
        self.size_preprocessor = SegmentationPreprocessor(long_size=self.long_size)

    def load_checkpoint(self, ckpt_path: str, *, strict: bool = False) -> None:
        ckpt = torch.load(ckpt_path, map_location=self.device)
        state = ckpt.get("model", ckpt)
        if isinstance(state, dict) and any(k.startswith("module.") for k in state.keys()):
            state = {k[len("module."):]: v for k, v in state.items()}
        incompatible = self.load_state_dict(state, strict=strict)
        if not strict:
            missing = list(getattr(incompatible, "missing_keys", []))
            unexpected = list(getattr(incompatible, "unexpected_keys", []))
            if missing:
                preview = ", ".join(missing[:10])
                suffix = " ..." if len(missing) > 10 else ""
                log.warning(
                    "Checkpoint is missing %d keys while loading %s: %s%s",
                    len(missing),
                    ckpt_path,
                    preview,
                    suffix,
                )
            if unexpected:
                preview = ", ".join(unexpected[:10])
                suffix = " ..." if len(unexpected) > 10 else ""
                log.warning(
                    "Checkpoint has %d unexpected keys while loading %s: %s%s",
                    len(unexpected),
                    ckpt_path,
                    preview,
                    suffix,
                )

    def forward(self, batched_inputs):
        result_dict, point_dict = self.iter_inference(batched_inputs)
        return result_dict, point_dict

    def run_click_transformer(self, current_batch_data, features, click_mode: str):
        point_feature_batch_data = get_batch_point_feature_map(current_batch_data).to(self.device)
        point_tuple_list = [x["points_list"] for x in current_batch_data]
        pos_point_tuple_list = [x["pos_point_list"] for x in current_batch_data]
        neg_point_tuple_list = [x["neg_point_list"] for x in current_batch_data]
        point_feature_map = self.point_feature_encoder(point_feature_batch_data.squeeze(1))
        fusion_feature = self.fuse_feature_dicts(features, point_feature_map)
        return self.Transformer_Decoder(
            fusion_feature,
            click_mode=click_mode,
            point_feature_mask=point_feature_batch_data,
            point_tuple_list=point_tuple_list,
            pos_point_tuple_list=pos_point_tuple_list,
            neg_point_tuple_list=neg_point_tuple_list,
        )

    def iter_inference(self, batched_inputs, unseen_class=False):
        with torch.no_grad():
            images = [x["image"].to(self.device) for x in batched_inputs]
            images = torch.stack(images, dim=0)
            height, width = images[0].shape[-2], images[0].shape[-1]
            mode = self.testing_click_mode
            result_dict = {}
            point_dict = {}
            if '1' in mode:
                query_index = [int(x["q_index"]) for x in batched_inputs]
                point_sampler = PointSampler()
                batch_data_with_point = point_sampler.initial_test_points(batch_data=batched_inputs, device=self.device)
                features = self.backbone(images)
                features = self.fuse_feature_dicts(features)
                outputs = self.Transformer_Decoder(
                        features,
                        click_mode='0',
                        query_index=query_index,
                    )
                processed_mask_results = self.single_inference(batched_inputs, outputs)
                processed_mask_results = processed_mask_results.sigmoid()
                seg_result_list = []
                point_list = []
                for bs_index, item in enumerate(batch_data_with_point):
                    item["seg_result"] = processed_mask_results[bs_index]
                    seg_result = item["seg_result"].detach().cpu()
                    if "size_info" in item and "pad_info" in item:
                        restored_seg = self.size_preprocessor.unpad_and_resize(
                            seg_result,
                            original_size=item["size_info"],
                            pad=item["pad_info"],
                        )
                    else:
                        restored_seg = seg_result
                    seg_result_list.append(restored_seg)
                    point_list.append(None)


                result_dict[0] = seg_result_list
                point_dict[0] = point_list

            if '2' in mode:
                query_index = [int(x["q_index"]) for x in batched_inputs]
                object_summaries, pixel_readout = self.process_ref_inputs(batched_inputs, images, mode="test")
                features = self.fuse_feature_dicts(pixel_readout)
                outputs = self.Transformer_Decoder(
                    features,
                    click_mode="3",
                    query_index=query_index,
                    object_summarizer=object_summaries,
                )
                processed_mask_results = self.single_inference(batched_inputs, outputs).sigmoid()
                seg_result_list = []
                point_list = []
                for bs_index, item in enumerate(batched_inputs):
                    seg_result = processed_mask_results[bs_index].detach().cpu()
                    if "size_info" in item and "pad_info" in item:
                        restored_seg = self.size_preprocessor.unpad_and_resize(
                            seg_result,
                            original_size=item["size_info"],
                            pad=item["pad_info"],
                        )
                    else:
                        restored_seg = seg_result
                    seg_result_list.append(restored_seg)
                    point_list.append(None)
                result_dict[0] = seg_result_list
                point_dict[0] = point_list

            if '3' in mode:
                features = self.backbone(images)
                query_index = [int(x["q_index"]) for x in batched_inputs]
                point_sampler = PointSampler()
                batch_data_with_point = point_sampler.initial_test_points(batch_data=batched_inputs, device=self.device)
                for iter_num in range(self.iter_num):
                    if iter_num == 0:
                        for batch_dict in batch_data_with_point:
                            batch_dict['click_index'] = iter_num

                        for bs_index in range(len(batch_data_with_point)):
                            batch_data_with_point[bs_index]['seg_result'] = torch.zeros(1, height, width, device=self.device)

                        batch_data_with_next_point = point_sampler.get_next_points_component(batch_data_with_point,
                                                                                             device=self.device,
                                                                                             click_index=(iter_num + 1))
                        outputs = self.run_click_transformer(batch_data_with_next_point, features, click_mode="2")

                        processed_mask_results = self.single_inference(batched_inputs, outputs)
                        processed_mask_results = processed_mask_results.sigmoid()
                        for bs_index in range(len(batch_data_with_next_point)):
                            batch_data_with_next_point[bs_index]['seg_result'] = processed_mask_results[bs_index]
                        seg_result_list = []
                        point_list = []
                        for item in batch_data_with_next_point:
                            seg_result = item['seg_result'].detach().cpu()
                            size_info = item['size_info']
                            pad_info = item['pad_info']
                            scale_factor = item['scale_factor']
                            restored_seg = self.size_preprocessor.unpad_and_resize(
                                seg_result,
                                original_size=size_info,
                                pad=pad_info
                            )
                            restore_point = self.size_preprocessor.map_valid_points_back(
                                item['points_list'][0][0],
                                item['points_list'][0][1],
                                original_size=size_info,
                                pad=pad_info,
                                scale_factor=scale_factor,
                            )
                            seg_result_list.append(restored_seg)
                            point_list.append(restore_point)
                        result_dict[iter_num] = seg_result_list
                        point_dict[iter_num] = point_list

                        if self.point_sample_method == "min_dis":
                            batch_data_with_next_point = point_sampler.get_next_points(batch_data_with_next_point,
                                                                                       device=self.device,
                                                                                       click_index=(iter_num + 2))
                        elif self.point_sample_method == "largest_component":
                            batch_data_with_next_point = point_sampler.get_next_points_component(
                                batch_data_with_next_point,
                                device=self.device,
                                click_index=(iter_num + 2))

                    else:
                        point_list = [x['points_list'] for x in batch_data_with_next_point]
                        for batch_dict in batch_data_with_next_point:
                            batch_dict['click_index'] = iter_num
                        outputs = self.run_click_transformer(batch_data_with_next_point, features, click_mode="2")

                        processed_results = F.interpolate(outputs["pred_masks"], size=(height, width), mode="bilinear",
                                                          align_corners=False)
                        processed_results = processed_results.sigmoid()

                        for bs_index in range(len(batch_data_with_next_point)):
                            batch_data_with_next_point[bs_index]['seg_result'] = processed_results[bs_index]

                        seg_result_list = []
                        point_list = []
                        for item in batch_data_with_next_point:
                            seg_result = item['seg_result'].detach().cpu()
                            size_info = item['size_info']
                            pad_info = item['pad_info']
                            scale_factor = item['scale_factor']
                            restored_seg = self.size_preprocessor.unpad_and_resize(
                                seg_result,
                                original_size=size_info,
                                pad=pad_info
                            )
                            restore_point = self.size_preprocessor.map_valid_points_back(
                                item['points_list'][0][0],
                                item['points_list'][0][1],
                                original_size=size_info,
                                pad=pad_info,
                                scale_factor=scale_factor,
                            )
                            seg_result_list.append(restored_seg)
                            point_list.append(restore_point)
                        result_dict[iter_num] = seg_result_list
                        point_dict[iter_num] = point_list

                        if self.point_sample_method == "min_dis":
                            batch_data_with_next_point = point_sampler.get_next_points(batch_data_with_next_point,
                                                                                       device=self.device,
                                                                                       click_index=(iter_num + 2))
                        elif self.point_sample_method == "largest_component":
                            batch_data_with_next_point = point_sampler.get_next_points_component(
                                batch_data_with_next_point,
                                device=self.device,
                                click_index=(iter_num + 2))

            if not result_dict:
                raise ValueError(
                    f"Unsupported cfg.testing.testing_click_mode={mode}. Expected it to include one of '1','2','3'."
                )
            return result_dict, point_dict

    def process_ref_inputs(self, batched_inputs, images, mode="test"):

        ref_img = [x['ref_img'].to(self.device) for x in batched_inputs]
        ref_mask = [x['ref_mask'].to(self.device) for x in batched_inputs]

        ref_img = torch.stack(ref_img, dim=0)
        ref_mask = torch.stack(ref_mask, dim=0)
        b, all_num_ref, c, h, w = ref_img.shape

        ref_img = ref_img
        ref_mask = ref_mask
        b, num_ref, _, h, w = ref_img.shape
        ref_img = ref_img.reshape(-1, 3, h, w)
        ref_mask = ref_mask.reshape(-1, 1, h, w)

        query_features = self.backbone(images)
        key_features = self.backbone(ref_img)
        ref_combine = torch.cat((ref_img, ref_mask), dim=1)
        value_features = self.mask_encoder(ref_combine)
        object_summaries = []
        pixel_readout = []
        ordered_keys = ["res5", "res4", "res3"]
        for key in ordered_keys:
            query_feat = query_features[key]
            key_feat = key_features[key]
            value_feat = value_features[key]

            object_summary = self.object_summarizer(ref_mask, value_feat, num_ref)
            object_summaries.append(object_summary)
            if key == "res5":
                key_feat = key_feat.reshape(b, num_ref, *key_feat.shape[1:]).contiguous()
                value_feat = value_feat.reshape(b, num_ref, *value_feat.shape[1:]).contiguous()
                align_data = self.read_support(query_feat, key_feat, value_feat)
                pixel_readout.append(align_data)
            else:
                pixel_readout.append(query_feat)

        pixel_readout = dict(zip(ordered_keys, pixel_readout))
        return object_summaries, pixel_readout
