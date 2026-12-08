import fvcore.nn.weight_init as weight_init
import math
from typing import Optional, Tuple, Any
import torch
from torch import nn
from torch.nn import functional as F
from typing import List

from .position_encoding import PositionEmbeddingSine
from .SimpleMaskDecoder import SimpleMaskDecoder, PixelFFN, MultiScaleDownsamplingModule
from ..point_encoder.point_feature_map_encoder import get_resize_feature_map, get_point_feature
from ..point_encoder.sam_point_encoder import PromptEncoder
from .attention_module import (
    MLP, CrossAttentionLayer, MoE_FFNLayer, SelfAttentionLayer, create_block_list, deepcopy_tensor_list,
)

class MultiScaleMaskedTransformerDecoder(nn.Module):
    
    def __init__(
            self,
            model_cfg,
            *,
            pre_norm=False,
            enforce_input_project=False,
            training_mode=True
    ):
        super().__init__()

        in_channels = model_cfg.model.transformer_decoder.in_channels
        num_classes = model_cfg.model.task_encoder.num_classes
        hidden_dim = model_cfg.model.transformer_decoder.hidden_dim
        num_queries = model_cfg.model.task_encoder.num_queries
        nheads = model_cfg.model.transformer_decoder.nheads
        dim_feedforward = model_cfg.model.transformer_decoder.dim_feedforward
        num_experts = model_cfg.model.transformer_decoder.get("num_experts", 3)

        assert model_cfg.model.transformer_decoder.dec_layers >= 1
        dec_layers = model_cfg.model.transformer_decoder.dec_layers
        mask_dim = model_cfg.model.transformer_decoder.mask_dim

        N_steps = hidden_dim // 2
        self.pe_layer = PositionEmbeddingSine(N_steps, normalize=True)
        self.num_summarizer = model_cfg.model.object_summarizer.num_summaries
        self.num_heads = nheads
        self.point_embedding_dim = hidden_dim
        self.num_layers = dec_layers
        self.transformer_self_attention_layers = nn.ModuleList()
        self.transformer_cross_attention_layers = nn.ModuleList()
        self.transformer_ffn_layers = nn.ModuleList()
        self.transformer_feature_query_cross_attention_layers = nn.ModuleList()
        self.transformer_pixel_ffn_layers = nn.ModuleList()

        for _ in range(self.num_layers):
            self.transformer_self_attention_layers.append(
                SelfAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
            )

            self.transformer_cross_attention_layers.append(
                CrossAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                    activation="relu"
                )
            )

            self.transformer_ffn_layers.append(
                MoE_FFNLayer(
                    d_model=hidden_dim,
                    dim_feedforward=dim_feedforward,
                    dropout=0.0,
                    normalize_before=pre_norm,
                    activation="relu",
                    num_experts=num_experts
                )
            )
            
            self.transformer_feature_query_cross_attention_layers.append(
                CrossAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                    activation="relu",
                )
            )

            self.transformer_pixel_ffn_layers.append(
                PixelFFN(dim=hidden_dim)
            )
        self.decoder_norm = nn.LayerNorm(hidden_dim)

        self.single_object_query = num_queries
        self.num_queries = num_classes * num_queries
        self.icl_query_feat = nn.Embedding(self.num_summarizer, hidden_dim)
        self.icl_query_embed = nn.Embedding(self.num_summarizer, hidden_dim)
        self.summary_to_query_init = nn.Linear(hidden_dim, hidden_dim)
        self.summary_to_query_emb = nn.Linear(hidden_dim, hidden_dim)
        self.query_feat = nn.Embedding(num_classes * num_queries, hidden_dim)
        self.query_embed = nn.Embedding(num_classes * num_queries, hidden_dim)
        self.num_ref = model_cfg.model.object_summarizer.num_ref
        self.num_classes = num_classes
        self.num_feature_levels = 3
        self.level_embed = nn.Embedding(self.num_feature_levels, hidden_dim)
        self.input_proj = nn.ModuleList()
        for _ in range(self.num_feature_levels):
            if in_channels != hidden_dim or enforce_input_project:
                self.input_proj.append(nn.Conv2d(in_channels, hidden_dim, kernel_size=1))
                weight_init.c2_xavier_fill(self.input_proj[-1])
            else:
                self.input_proj.append(nn.Sequential())
        self.mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)

        self.simple_decoders = nn.ModuleList()
        for i in range(self.num_feature_levels):
            self.simple_decoders.append(SimpleMaskDecoder(in_channels=hidden_dim, num_res_blocks=2, out_channels=32))

        self.sample_layer_list = create_block_list(hidden_dim, hidden_dim)
        self.res_query_layer_list = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(dec_layers - 1)])

        self.rescale_list = model_cfg.model.transformer_decoder.rescale
        self.point_encoder = MultiScaleDownsamplingModule(in_channels=3, out_channels=hidden_dim)
        self.training_mode = training_mode
        self.image_size = model_cfg.setting.image_size
        self.mask_classification = True

        self.sam_point_encoder = PromptEncoder(
            embed_dim=self.point_embedding_dim,
            input_image_size=self.image_size)

    def forward(self,
                x,
                click_mode='0',
                point_feature_mask=None,
                point_tuple_list=None,
                pos_point_tuple_list=None,
                neg_point_tuple_list=None,
                query_index=None,
                object_summarizer=None):

        assert len(x) == self.num_feature_levels
        src = []
        pos = []
        size_list = []
        for i in range(self.num_feature_levels):
            size_list.append(x[i].shape[-2:])
            pos.append(self.pe_layer(x[i], None).flatten(2))
            src.append(self.input_proj[i](x[i]).flatten(2) + self.level_embed.weight[i][None, :, None])
            pos[-1] = pos[-1].permute(2, 0, 1)
            src[-1] = src[-1].permute(2, 0, 1)

        _, bs, _ = src[0].shape

        if click_mode == '0':
            object_query_output = self.query_feat.weight.unsqueeze(1).repeat(1, bs, 1)
            object_query_embed = self.query_embed.weight.unsqueeze(1).repeat(1, bs, 1)
            pixel_feature_list = deepcopy_tensor_list(src)
            query_output = self.extract_query_vector(object_query_output, label_index_list=query_index)
            query_embed = self.extract_query_vector(object_query_embed, label_index_list=query_index)
            single_object_query_num = query_output.shape[0]
            output_masks_all_layer = self.process_object_query_layer(
                query_output,
                query_embed,
                pixel_feature_list=pixel_feature_list,
                size_list=size_list,
                pos_list=pos,
                attn_mask=None,
                query_num=single_object_query_num)

            predictions_mask = []
            for layer_index in range(self.num_layers):
                predictions_mask.append(output_masks_all_layer[layer_index])
            assert len(predictions_mask) == self.num_layers
            out = {
                'pred_masks': predictions_mask[-1],
                'aux_outputs': self._set_aux_loss(predictions_mask)
            }

        elif click_mode == '1':
            all_object_query_output = self.query_feat.weight.unsqueeze(1).repeat(1, bs, 1)
            all_object_query_embed = self.query_embed.weight.unsqueeze(1).repeat(1, bs, 1)
            object_query_output = self.extract_query_vector(all_object_query_output, label_index_list=query_index)
            object_query_embed = self.extract_query_vector(all_object_query_embed, label_index_list=query_index)
            single_object_query_num = object_query_output.shape[0]

            pos_click_query_embed, neg_click_query_embed = self.get_point_queries(
                pos_point_tuple_list,
                neg_point_tuple_list,
                input_image_size=self.image_size
            )
            click_query_embed = (pos_click_query_embed, neg_click_query_embed)

            pixel_feature_list = deepcopy_tensor_list(src)
            pos_click_query_output_list, neg_click_query_output_list = self.dense_click_query_embed(
                pixel_feature_list,
                pos_point_tuple_list,
                neg_point_tuple_list,
                rescale_list=self.rescale_list)

            update_point_query_tuple = (pos_point_tuple_list, neg_point_tuple_list)
            click_query_output = (pos_click_query_output_list, neg_click_query_output_list)

            output_masks_all_layer = self.process_click_and_object_layer(
                object_query_output,
                object_query_embed,
                click_query_output,
                click_query_embed,
                pixel_feature_list,
                size_list,
                pos,
                point_feature_mask=point_feature_mask,
                query_num=single_object_query_num,
                update_point_query_tuple=update_point_query_tuple)

            predictions_mask = []
            for layer_index in range(self.num_layers):
                predictions_mask.append(output_masks_all_layer[layer_index])
            assert len(predictions_mask) == self.num_layers
            out = {
                'pred_masks': predictions_mask[-1],
                'aux_outputs': self._set_aux_loss(predictions_mask)
            }

        elif click_mode == '2':
            pos_click_query_embed, neg_click_query_embed = self.get_point_queries(
                pos_point_tuple_list, neg_point_tuple_list, input_image_size=self.image_size
            )
            pixel_feature_list = deepcopy_tensor_list(src)
            pos_click_query_output_list = [pos_click_query_embed] * self.num_feature_levels
            neg_click_query_output_list = [neg_click_query_embed] * self.num_feature_levels

            click_query_embed = (pos_click_query_embed, neg_click_query_embed)
            click_query_output = (pos_click_query_output_list, neg_click_query_output_list)

            output_masks_all_layer = self.process_click_layer(
                click_query_output,
                click_query_embed,
                pixel_feature_list,
                size_list,
                pos,
                attn_mask=None,
                point_tuple_list=point_tuple_list,
                update_point_query_tuple=None)

            predictions_mask = []
            for layer_index in range(self.num_layers):
                predictions_mask.append(output_masks_all_layer[layer_index])
            assert len(predictions_mask) == self.num_layers
            out = {
                'pred_masks': predictions_mask[-1],
                'aux_outputs': self._set_aux_loss(predictions_mask)
            }

        elif click_mode == '3':
            object_query_output = self.icl_query_feat.weight.unsqueeze(1).repeat(1, bs, 1)
            object_query_embed = self.icl_query_embed.weight.unsqueeze(1).repeat(1, bs, 1)
            pixel_feature_list = deepcopy_tensor_list(src)
            single_object_query_num = object_query_output.shape[0]
            output_masks_all_layer, refine_feature, refine_size = self.process_icl_query_layer(
                object_query_output,
                object_query_embed,
                object_summarizer,
                pixel_feature_list=pixel_feature_list,
                size_list=size_list,
                pos_list=pos,
                attn_mask=None,
                query_num=single_object_query_num)

            predictions_mask = []
            for layer_index in range(self.num_layers):
                predictions_mask.append(output_masks_all_layer[layer_index])
            assert len(predictions_mask) == self.num_layers
            out = {
                'pred_masks': predictions_mask[-1],
                'aux_outputs': self._set_aux_loss(predictions_mask),
                'refine_feature': self.process_feature_dim(refine_feature, refine_size),
            }

        elif click_mode == '4':
            object_query_output = self.icl_query_feat.weight.unsqueeze(1).repeat(1, bs, 1)
            object_query_embed = self.icl_query_embed.weight.unsqueeze(1).repeat(1, bs, 1)
            single_object_query_num = object_query_output.shape[0]

            pos_click_query_embed, neg_click_query_embed = self.get_point_queries(
                pos_point_tuple_list,
                neg_point_tuple_list,
                input_image_size=self.image_size
            )
            click_query_embed = (pos_click_query_embed, neg_click_query_embed)

            pixel_feature_list = deepcopy_tensor_list(src)
            pos_click_query_output_list, neg_click_query_output_list = self.dense_click_query_embed(
                pixel_feature_list,
                pos_point_tuple_list,
                neg_point_tuple_list,
                rescale_list=self.rescale_list)

            update_point_query_tuple = (pos_point_tuple_list, neg_point_tuple_list)
            click_query_output = (pos_click_query_output_list, neg_click_query_output_list)

            output_masks_all_layer = self.process_click_and_icl_layer(
                object_query_output,
                object_query_embed,
                object_summarizer,
                click_query_output,
                click_query_embed,
                pixel_feature_list,
                size_list,
                pos,
                point_feature_mask=point_feature_mask,
                query_num=single_object_query_num,
                update_point_query_tuple=update_point_query_tuple)

            predictions_mask = []
            for layer_index in range(self.num_layers):
                predictions_mask.append(output_masks_all_layer[layer_index])
            assert len(predictions_mask) == self.num_layers
            out = {
                'pred_masks': predictions_mask[-1],
                'aux_outputs': self._set_aux_loss(predictions_mask)
            }

        elif click_mode == '5':
            all_object_query_output = self.query_feat.weight.unsqueeze(1).repeat(1, bs, 1)
            all_object_query_embed = self.query_embed.weight.unsqueeze(1).repeat(1, bs, 1)
            semantic_query_output = self.extract_query_vector(
                all_object_query_output, label_index_list=query_index
            )
            semantic_query_embed = self.extract_query_vector(
                all_object_query_embed, label_index_list=query_index
            )
            object_query_output = self.icl_query_feat.weight.unsqueeze(1).repeat(1, bs, 1)
            object_query_embed = self.icl_query_embed.weight.unsqueeze(1).repeat(1, bs, 1)
            pixel_feature_list = deepcopy_tensor_list(src)
            output_masks_all_layer, refine_feature, refine_size = self.process_semantic_and_icl_layer(
                semantic_query_output,
                semantic_query_embed,
                object_query_output,
                object_query_embed,
                object_summarizer,
                pixel_feature_list=pixel_feature_list,
                size_list=size_list,
                pos_list=pos,
                attn_mask=None,
            )

            predictions_mask = []
            for layer_index in range(self.num_layers):
                predictions_mask.append(output_masks_all_layer[layer_index])
            assert len(predictions_mask) == self.num_layers
            out = {
                'pred_masks': predictions_mask[-1],
                'aux_outputs': self._set_aux_loss(predictions_mask),
                'refine_feature': self.process_feature_dim(refine_feature, refine_size),
            }

        else:
            raise ValueError(f"Unknown click_mode: {click_mode!r}. Expected one of '0','1','2','3','4','5'.")

        return out

    def extract_query_vector(self, query_vector, label_index_list):
        object_num = self.num_classes
        batch_size = query_vector.shape[1]
        Q = query_vector.shape[0] // object_num
        query_list = []
        for i in range(batch_size):
            label_index = label_index_list[i]
            index = label_index - 1
            start = index * Q
            end = (index + 1) * Q
            extracted_vector = query_vector[start:end, i, :].unsqueeze(1)
            query_list.append(extracted_vector)
        extracted_query_vector = torch.cat(query_list, dim=1)
        return extracted_query_vector

    def process_object_query_layer(self,
                                   object_query_output,
                                   object_query_embed,
                                   pixel_feature_list,
                                   size_list,
                                   pos_list,
                                   attn_mask=None,
                                   query_num=4):
        output_masks_all_layer = []
        num_of_level = len(size_list)
        attn_mask = attn_mask
        res_pixel_feature = None

        for i in range(self.num_layers):
            level_index = i % num_of_level
            attn_masks_level_index = (level_index + 1) % 3
            if isinstance(attn_mask, torch.Tensor):
                attn_mask[torch.where(attn_mask.sum(-1) == attn_mask.shape[-1])] = False

            original_pixel_feature = pixel_feature_list[level_index]
            pixel_feature = original_pixel_feature
            pixel_feature = self.add_resized_pixel_feature(pixel_feature, res_pixel_feature, iteration=i)
            pos = pos_list[level_index]
            object_query_output = self.transformer_cross_attention_layers[i](
                object_query_output, pixel_feature,
                memory_mask=attn_mask,
                memory_key_padding_mask=None,
                pos=pos, query_pos=object_query_embed
            )

            object_query_output = self.transformer_self_attention_layers[i](
                object_query_output, tgt_mask=None,
                tgt_key_padding_mask=None,
                query_pos=object_query_embed
            )

            object_query_output = self.transformer_ffn_layers[i](object_query_output)

            pixel_feature = self.transformer_feature_query_cross_attention_layers[i](
                pixel_feature, object_query_output,
                pos=object_query_embed, query_pos=pos
            )

            pixel_feature = self.transformer_pixel_ffn_layers[i](pixel_feature, size_list[level_index])
            pixel_feature_list[level_index] = pixel_feature
            pixel_feature_size = size_list[level_index]
            res_pixel_feature = pixel_feature.clone()
            single_outputs_mask = self.single_forward_prediction_heads(pixel_feature, pixel_feature_size, level_index)
            attn_mask = F.interpolate(single_outputs_mask, size=size_list[attn_masks_level_index], mode="bilinear",
                                      align_corners=False)
            attn_mask = (attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, query_num,
                                                                            1).flatten(0, 1) < 0.5).bool()
            attn_mask = attn_mask.detach()
            output_masks_all_layer.append(single_outputs_mask)

        return output_masks_all_layer

    def process_icl_query_layer(self,
                                object_query_output,
                                object_query_embed,
                                object_summarizer_list,
                                pixel_feature_list,
                                size_list,
                                pos_list,
                                attn_mask=None,
                                query_num=4):
        output_masks_all_layer = []
        num_of_level = len(size_list)
        attn_mask = attn_mask
        res_pixel_feature = None
        b, num_ref, num_summaries, v_dim = object_summarizer_list[0].shape
        object_query_output = object_query_output.repeat(num_ref, 1, 1)
        object_query_embed = object_query_embed.repeat(num_ref, 1, 1)
        last_pixel_feature = None
        last_pixel_feature_size = None
        for i in range(self.num_layers):
            level_index = i % num_of_level
            attn_masks_level_index = (level_index + 1) % 3
            if isinstance(attn_mask, torch.Tensor):
                attn_mask[torch.where(attn_mask.sum(-1) == attn_mask.shape[-1])] = False

            original_pixel_feature = pixel_feature_list[level_index]
            obj_values = object_summarizer_list[level_index]
            obj_values = obj_values.view(b, num_ref * num_summaries, v_dim)
            obj_values = obj_values.transpose(0, 1)
            obj_init = self.summary_to_query_init(obj_values)
            obj_emb = self.summary_to_query_emb(obj_values)
            query_out = object_query_output + obj_init
            query_embed = object_query_embed + obj_emb
            pixel_feature = original_pixel_feature
            pixel_feature = self.add_resized_pixel_feature(pixel_feature, res_pixel_feature, iteration=i)
            pos = pos_list[level_index]
            query_out = self.transformer_cross_attention_layers[i](
                query_out, pixel_feature,
                memory_mask=attn_mask,
                memory_key_padding_mask=None,
                pos=pos, query_pos=query_embed
            )

            query_out = self.transformer_self_attention_layers[i](
                query_out, tgt_mask=None,
                tgt_key_padding_mask=None,
                query_pos=query_embed
            )

            query_out = self.transformer_ffn_layers[i](query_out)

            pixel_feature = self.transformer_feature_query_cross_attention_layers[i](
                pixel_feature, query_out,
                pos=query_embed, query_pos=pos
            )

            pixel_feature = self.transformer_pixel_ffn_layers[i](pixel_feature, size_list[level_index])
            pixel_feature_list[level_index] = pixel_feature
            pixel_feature_size = size_list[level_index]
            res_pixel_feature = pixel_feature.clone()
            last_pixel_feature = pixel_feature
            last_pixel_feature_size = pixel_feature_size
            single_outputs_mask = self.single_forward_prediction_heads(pixel_feature, pixel_feature_size, level_index)
            attn_mask = F.interpolate(single_outputs_mask, size=size_list[attn_masks_level_index], mode="bilinear",
                                      align_corners=False)
            fore_mask = (attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, num_summaries//2,
                                                                            1).flatten(0, 1) < 0.5).bool()
            back_mask = (attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, num_summaries//2,
                                                                            1).flatten(0, 1) > 0.5).bool()
            attn_mask = torch.cat([fore_mask, back_mask], dim=1)
            attn_mask = attn_mask.repeat(1, num_ref, 1)
            attn_mask = attn_mask.detach()
            output_masks_all_layer.append(single_outputs_mask)

        return output_masks_all_layer, last_pixel_feature, last_pixel_feature_size

    def process_click_layer(self,
                            click_query_output,
                            click_query_embed,
                            pixel_feature_list,
                            size_list,
                            pos_list,
                            attn_mask=None,
                            point_tuple_list=None,
                            update_point_query_tuple=None):

        output_masks_all_layer = []
        num_of_level = len(size_list)
        pos_click_query_output_list, neg_click_query_output_list = click_query_output[0], click_query_output[1]
        pos_query_embed, neg_query_embed = click_query_embed[0], click_query_embed[1]

        attn_mask = attn_mask
        res_pixel_feature = None

        for i in range(self.num_layers):
            level_index = i % num_of_level
            attn_masks_level_index = (level_index + 1) % 3

            original_pixel_feature = pixel_feature_list[level_index]
            pos_query_output = pos_click_query_output_list[level_index]
            neg_query_output = neg_click_query_output_list[level_index]
            pos_query_num, neg_query_num = pos_query_output.shape[0], neg_query_output.shape[0]

            if isinstance(attn_mask, torch.Tensor):
                attn_mask[torch.where(attn_mask.sum(-1) == attn_mask.shape[-1])] = False

            combine_query_output = torch.concat((pos_query_output, neg_query_output), dim=0)
            combine_query_embed = torch.concat((pos_query_embed, neg_query_embed), dim=0)

            pixel_feature = original_pixel_feature
            pos = pos_list[level_index]
            pixel_feature = self.add_resized_pixel_feature(pixel_feature, res_pixel_feature, iteration=i)

            combine_query_output = self.transformer_cross_attention_layers[i](
                combine_query_output, pixel_feature,
                memory_mask=attn_mask,
                memory_key_padding_mask=None,
                pos=pos, query_pos=combine_query_embed,
            )

            combine_query_output = self.transformer_self_attention_layers[i](
                combine_query_output, tgt_mask=None,
                tgt_key_padding_mask=None,
                query_pos=combine_query_embed
            )

            combine_query_output = self.transformer_ffn_layers[i](combine_query_output)

            pixel_feature = self.transformer_feature_query_cross_attention_layers[i](
                pixel_feature, combine_query_output,
                pos=combine_query_embed, query_pos=pos
            )
            pixel_feature = self.transformer_pixel_ffn_layers[i](pixel_feature, size_list[level_index])

            pixel_feature_list[level_index] = pixel_feature
            pixel_feature_size = size_list[level_index]
            res_pixel_feature = pixel_feature.clone()

            single_outputs_mask = self.single_forward_prediction_heads(pixel_feature, pixel_feature_size, level_index)

            binary_attn_mask = (single_outputs_mask.sigmoid() > 0.5).float()
            resize_scale = self.image_size[0] / size_list[attn_masks_level_index][0]

            point_feature_mask = get_resize_feature_map(point_tuple_list,
                                                        resize_scale=resize_scale,
                                                        target_size=size_list[attn_masks_level_index],
                                                        mask=binary_attn_mask.squeeze(1))
            point_feature_mask = point_feature_mask.squeeze(1)

            attn_mask = self.generate_new_attn_mask(point_feature_mask,
                                                    pos_query_num=pos_query_num,
                                                    neg_query_num=neg_query_num)
            del point_feature_mask
            output_masks_all_layer.append(single_outputs_mask)

        return output_masks_all_layer

    def single_forward_prediction_heads(self,
                                        pixel_features,
                                        pixel_features_size,
                                        level_index):
        pixel_features = self.process_feature_dim(pixel_features, pixel_features_size)
        simple_decoder = self.simple_decoders[level_index]
        outputs_mask = simple_decoder(pixel_features)
        return outputs_mask

    def generate_new_attn_mask(self, point_feature, pos_query_num=4, neg_query_num=4):
        existing_mask = point_feature[:, 2, :, :]
        new_attn_mask = existing_mask.clamp(min=0, max=1)
        attn_mask = new_attn_mask.unsqueeze(1)
        pos_attn_mask = (attn_mask.flatten(2).unsqueeze(1).repeat(1, self.num_heads, pos_query_num,
                                                                  1).flatten(0, 1) < 0.5).bool()
        neg_attn_mask = (attn_mask.flatten(2).unsqueeze(1).repeat(1, self.num_heads, neg_query_num,
                                                                  1).flatten(0, 1) > 0.5).bool()
        attn_mask = torch.concat((pos_attn_mask, neg_attn_mask), dim=1)
        attn_mask = attn_mask.detach()

        return attn_mask

    def add_resized_pixel_feature(self,
                                  pixel_feature: torch.Tensor,
                                  res_pixel_feature: Optional[torch.Tensor],
                                  iteration: int,
                                  ) -> torch.Tensor:
        if res_pixel_feature is None:
            res_pixel_feature = torch.zeros_like(pixel_feature)

        if iteration > 0:
            feature_height = feature_width = math.isqrt(res_pixel_feature.shape[0])
            bs, channel = pixel_feature.shape[1], pixel_feature.shape[2]

            sample_layer = self.sample_layer_list[iteration - 1]
            res_pixel_feature_reshaped = res_pixel_feature.view(feature_height, feature_width, bs, channel).permute(2,
                                                                                                                    3,
                                                                                                                    0,
                                                                                                                    1).contiguous()
            resized_res_pixel_feature = sample_layer(res_pixel_feature_reshaped)
            resized_res_pixel_feature = resized_res_pixel_feature.flatten(2).permute(2, 0, 1).contiguous()
            pixel_feature = pixel_feature + resized_res_pixel_feature

        return pixel_feature

    def get_point_queries(self,
                          pos_point_tuple_list: List[List[Tuple[torch.Tensor, torch.Tensor]]],
                          neg_point_tuple_list: List[List[Tuple[torch.Tensor, torch.Tensor]]],
                          input_image_size: Tuple[int, int],
                          ) -> tuple[Any, Any]:
        batch_pos_points = torch.stack([item[0][0] for item in pos_point_tuple_list], dim=0)
        batch_pos_labels = torch.stack([item[0][1] for item in pos_point_tuple_list], dim=0)
        batch_neg_points = torch.stack([item[0][0] for item in neg_point_tuple_list], dim=0)
        batch_neg_labels = torch.stack([item[0][1] for item in neg_point_tuple_list], dim=0)

        device = batch_neg_points.device
        pos_point_query = self.sam_point_encoder(batch_pos_points, batch_pos_labels, pad=False)
        neg_point_query = self.sam_point_encoder(batch_neg_points, batch_neg_labels, pad=False)
        click_query_embed = pos_point_query.permute(1, 0, 2).contiguous()
        neg_click_query_embed = neg_point_query.permute(1, 0, 2).contiguous()
        return click_query_embed, neg_click_query_embed

    def process_click_and_object_layer(self,
                                       object_query_output,
                                       object_query_embed,
                                       click_query_output,
                                       click_query_embed,
                                       pixel_feature_list,
                                       size_list,
                                       pos_list,
                                       point_feature_mask=None,
                                       query_num=4,
                                       update_point_query_tuple=None):
        output_masks_all_layer = []
        num_of_level = len(size_list)

        pos_click_query_output_list, neg_click_query_output_list = click_query_output[0], click_query_output[1]
        pos_query_embed, neg_query_embed = click_query_embed[0], click_query_embed[1]
        point_feature_mask = point_feature_mask.squeeze(1)
        prev_mask = point_feature_mask[:, 2, :, :]
        attn_mask = F.interpolate(prev_mask.unsqueeze(1), size=size_list[0], mode="bilinear",
                                  align_corners=False)
        attn_mask = (attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, query_num,
                                                                        1).flatten(0, 1) < 0.5).bool()
        res_pixel_feature = None

        for i in range(self.num_layers):
            level_index = i % num_of_level
            attn_masks_level_index = (level_index + 1) % 3

            pos_query_output = pos_click_query_output_list[level_index]
            neg_query_output = neg_click_query_output_list[level_index]
            pos_query_num, neg_query_num = pos_query_output.shape[0], neg_query_output.shape[0]

            pos_click_attn_mask = attn_mask[:, 0, :].unsqueeze(1).repeat(1, pos_query_num, 1)
            neg_click_attn_mask = ~(attn_mask[:, 0, :].unsqueeze(1).repeat(1, neg_query_num, 1))
            combine_attn_mask = torch.concat(
                (attn_mask, pos_click_attn_mask, neg_click_attn_mask), dim=1)
            if isinstance(combine_attn_mask, torch.Tensor):
                combine_attn_mask[torch.where(combine_attn_mask.sum(-1) == combine_attn_mask.shape[-1])] = False

            original_pixel_feature = pixel_feature_list[level_index]
            pixel_feature = self.add_resized_pixel_feature(original_pixel_feature, res_pixel_feature, iteration=i)
            pos = pos_list[level_index]

            combine_query_output = torch.concat(
                (object_query_output, pos_query_output, neg_query_output), dim=0)
            combine_query_embed = torch.concat(
                (object_query_embed, pos_query_embed, neg_query_embed), dim=0)

            combine_query_output = self.transformer_cross_attention_layers[i](
                combine_query_output, pixel_feature,
                memory_mask=combine_attn_mask,
                memory_key_padding_mask=None,
                pos=pos, query_pos=combine_query_embed
            )
            combine_query_output = self.transformer_self_attention_layers[i](
                combine_query_output, tgt_mask=None,
                tgt_key_padding_mask=None,
                query_pos=combine_query_embed
            )
            combine_query_output = self.transformer_ffn_layers[i](combine_query_output)

            pixel_feature = self.transformer_feature_query_cross_attention_layers[i](
                pixel_feature, combine_query_output,
                pos=combine_query_embed, query_pos=pos
            )
            pixel_feature = self.transformer_pixel_ffn_layers[i](pixel_feature, size_list[level_index])

            pixel_feature_list[level_index] = pixel_feature
            pixel_feature_size = size_list[level_index]
            res_pixel_feature = pixel_feature.clone()

            single_outputs_mask = self.single_forward_prediction_heads(pixel_feature, pixel_feature_size, level_index)
            attn_mask = F.interpolate(single_outputs_mask, size=size_list[attn_masks_level_index], mode="bilinear",
                                      align_corners=False)
            attn_mask = (attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, query_num,
                                                                            1).flatten(0, 1) < 0.5).bool()
            attn_mask = attn_mask.detach()

            if level_index == 2:
                (pos_point_tuple_list, neg_point_tuple_list) = update_point_query_tuple
                pos_click_query_output_list, neg_click_query_output_list = self.dense_click_query_embed(
                    pixel_feature_list, pos_point_tuple_list,
                    neg_point_tuple_list, self.rescale_list)
            output_masks_all_layer.append(single_outputs_mask)

        return output_masks_all_layer

    def process_semantic_and_icl_layer(self,
                                       semantic_query_output,
                                       semantic_query_embed,
                                       object_query_output,
                                       object_query_embed,
                                       object_summarizer_list,
                                       pixel_feature_list,
                                       size_list,
                                       pos_list,
                                       attn_mask=None):
        output_masks_all_layer = []
        num_of_level = len(size_list)
        res_pixel_feature = None

        b, num_ref, num_summaries, v_dim = object_summarizer_list[0].shape
        object_query_output = object_query_output.repeat(num_ref, 1, 1)
        object_query_embed = object_query_embed.repeat(num_ref, 1, 1)
        semantic_query_num = semantic_query_output.shape[0]
        last_pixel_feature = None
        last_pixel_feature_size = None

        for i in range(self.num_layers):
            level_index = i % num_of_level
            attn_masks_level_index = (level_index + 1) % 3
            if isinstance(attn_mask, torch.Tensor):
                attn_mask[torch.where(attn_mask.sum(-1) == attn_mask.shape[-1])] = False

            original_pixel_feature = pixel_feature_list[level_index]
            obj_values = object_summarizer_list[level_index]
            obj_values = obj_values.view(b, num_ref * num_summaries, v_dim).transpose(0, 1)
            obj_init = self.summary_to_query_init(obj_values)
            obj_emb = self.summary_to_query_emb(obj_values)
            icl_query_out = object_query_output + obj_init
            icl_query_embed_fused = object_query_embed + obj_emb

            combine_query_output = torch.concat((semantic_query_output, icl_query_out), dim=0)
            combine_query_embed = torch.concat((semantic_query_embed, icl_query_embed_fused), dim=0)

            pixel_feature = self.add_resized_pixel_feature(
                original_pixel_feature, res_pixel_feature, iteration=i
            )
            pos = pos_list[level_index]

            combine_query_output = self.transformer_cross_attention_layers[i](
                combine_query_output, pixel_feature,
                memory_mask=attn_mask,
                memory_key_padding_mask=None,
                pos=pos, query_pos=combine_query_embed
            )
            combine_query_output = self.transformer_self_attention_layers[i](
                combine_query_output, tgt_mask=None,
                tgt_key_padding_mask=None,
                query_pos=combine_query_embed
            )
            combine_query_output = self.transformer_ffn_layers[i](combine_query_output)

            pixel_feature = self.transformer_feature_query_cross_attention_layers[i](
                pixel_feature, combine_query_output,
                pos=combine_query_embed, query_pos=pos
            )
            pixel_feature = self.transformer_pixel_ffn_layers[i](pixel_feature, size_list[level_index])

            pixel_feature_list[level_index] = pixel_feature
            pixel_feature_size = size_list[level_index]
            res_pixel_feature = pixel_feature.clone()
            last_pixel_feature = pixel_feature
            last_pixel_feature_size = pixel_feature_size

            single_outputs_mask = self.single_forward_prediction_heads(
                pixel_feature, pixel_feature_size, level_index
            )
            icl_attn_mask = F.interpolate(
                single_outputs_mask, size=size_list[attn_masks_level_index], mode="bilinear",
                align_corners=False
            )
            fore_mask = (
                icl_attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(
                    1, self.num_heads, num_summaries // 2, 1
                ).flatten(0, 1) < 0.5
            ).bool()
            back_mask = (
                icl_attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(
                    1, self.num_heads, num_summaries // 2, 1
                ).flatten(0, 1) > 0.5
            ).bool()
            icl_attn_mask = torch.cat([fore_mask, back_mask], dim=1)
            icl_attn_mask = icl_attn_mask.repeat(1, num_ref, 1)
            semantic_attn_mask = torch.zeros(
                icl_attn_mask.shape[0],
                semantic_query_num,
                icl_attn_mask.shape[-1],
                dtype=torch.bool,
                device=icl_attn_mask.device,
            )
            attn_mask = torch.cat([semantic_attn_mask, icl_attn_mask], dim=1).detach()
            output_masks_all_layer.append(single_outputs_mask)

        return output_masks_all_layer, last_pixel_feature, last_pixel_feature_size

    def process_click_and_icl_layer(self,
                                    object_query_output,
                                    object_query_embed,
                                    object_summarizer_list,
                                    click_query_output,
                                    click_query_embed,
                                    pixel_feature_list,
                                    size_list,
                                    pos_list,
                                    point_feature_mask=None,
                                    query_num=4,
                                    update_point_query_tuple=None):
        output_masks_all_layer = []
        num_of_level = len(size_list)

        pos_click_query_output_list, neg_click_query_output_list = click_query_output[0], click_query_output[1]
        pos_query_embed, neg_query_embed = click_query_embed[0], click_query_embed[1]

        point_feature_mask = point_feature_mask.squeeze(1)
        prev_mask = point_feature_mask[:, 2, :, :]

        b, num_ref, num_summaries, v_dim = object_summarizer_list[0].shape
        object_query_output = object_query_output.repeat(num_ref, 1, 1)
        object_query_embed = object_query_embed.repeat(num_ref, 1, 1)

        attn_mask = F.interpolate(prev_mask.unsqueeze(1), size=size_list[0], mode="bilinear",
                                  align_corners=False)
        fore_mask = (attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, num_summaries // 2,
                                                                        1).flatten(0, 1) < 0.5).bool()
        back_mask = (attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, num_summaries // 2,
                                                                        1).flatten(0, 1) > 0.5).bool()
        attn_mask = torch.cat([fore_mask, back_mask], dim=1)
        attn_mask = attn_mask.repeat(1, num_ref, 1)
        attn_mask = attn_mask.detach()

        res_pixel_feature = None

        for i in range(self.num_layers):
            level_index = i % num_of_level
            attn_masks_level_index = (level_index + 1) % 3

            pos_query_output = pos_click_query_output_list[level_index]
            neg_query_output = neg_click_query_output_list[level_index]
            pos_query_num, neg_query_num = pos_query_output.shape[0], neg_query_output.shape[0]

            pos_click_attn_mask = attn_mask[:, 0, :].unsqueeze(1).repeat(1, pos_query_num, 1)
            neg_click_attn_mask = ~(attn_mask[:, 0, :].unsqueeze(1).repeat(1, neg_query_num, 1))
            combine_attn_mask = torch.concat(
                (attn_mask, pos_click_attn_mask, neg_click_attn_mask), dim=1)
            if isinstance(combine_attn_mask, torch.Tensor):
                combine_attn_mask[torch.where(combine_attn_mask.sum(-1) == combine_attn_mask.shape[-1])] = False

            original_pixel_feature = pixel_feature_list[level_index]
            pixel_feature = self.add_resized_pixel_feature(original_pixel_feature, res_pixel_feature, iteration=i)
            pos = pos_list[level_index]

            obj_values = object_summarizer_list[level_index]
            obj_values = obj_values.view(b, num_ref * num_summaries, v_dim).transpose(0, 1)
            obj_init = self.summary_to_query_init(obj_values)
            obj_emb = self.summary_to_query_emb(obj_values)
            query_out = object_query_output + obj_init
            query_embed = object_query_embed + obj_emb

            combine_query_output = torch.concat(
                (query_out, pos_query_output, neg_query_output), dim=0)
            combine_query_embed = torch.concat(
                (query_embed, pos_query_embed, neg_query_embed), dim=0)

            combine_query_output = self.transformer_cross_attention_layers[i](
                combine_query_output, pixel_feature,
                memory_mask=combine_attn_mask,
                memory_key_padding_mask=None,
                pos=pos, query_pos=combine_query_embed
            )
            combine_query_output = self.transformer_self_attention_layers[i](
                combine_query_output, tgt_mask=None,
                tgt_key_padding_mask=None,
                query_pos=combine_query_embed
            )
            combine_query_output = self.transformer_ffn_layers[i](combine_query_output)

            pixel_feature = self.transformer_feature_query_cross_attention_layers[i](
                pixel_feature, combine_query_output,
                pos=combine_query_embed, query_pos=pos
            )
            pixel_feature = self.transformer_pixel_ffn_layers[i](pixel_feature, size_list[level_index])

            pixel_feature_list[level_index] = pixel_feature
            pixel_feature_size = size_list[level_index]
            res_pixel_feature = pixel_feature.clone()

            single_outputs_mask = self.single_forward_prediction_heads(pixel_feature, pixel_feature_size, level_index)
            attn_mask = F.interpolate(single_outputs_mask, size=size_list[attn_masks_level_index], mode="bilinear",
                                      align_corners=False)
            fore_mask = (attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, num_summaries // 2,
                                                                            1).flatten(0, 1) < 0.5).bool()
            back_mask = (attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, num_summaries // 2,
                                                                            1).flatten(0, 1) > 0.5).bool()
            attn_mask = torch.cat([fore_mask, back_mask], dim=1)
            attn_mask = attn_mask.repeat(1, num_ref, 1)
            attn_mask = attn_mask.detach()

            if level_index == 2:
                (pos_point_tuple_list, neg_point_tuple_list) = update_point_query_tuple
                pos_click_query_output_list, neg_click_query_output_list = self.dense_click_query_embed(
                    pixel_feature_list, pos_point_tuple_list,
                    neg_point_tuple_list, self.rescale_list)
            output_masks_all_layer.append(single_outputs_mask)

        return output_masks_all_layer

    @staticmethod
    def dense_click_query_embed(
            pixel_feature_list,
            pos_point_tuple_list: List[List[Tuple[torch.Tensor, torch.Tensor]]],
            neg_point_tuple_list: List[List[Tuple[torch.Tensor, torch.Tensor]]],
            rescale_list,
    ):
        pos_click_query_list = []
        neg_click_query_list = []
        for level_index in range(len(pixel_feature_list)):
            original_pixel_feature = pixel_feature_list[level_index]
            dense_pos = get_point_feature(original_pixel_feature, pos_point_tuple_list,
                                          rescale_list[level_index])
            dense_neg = get_point_feature(original_pixel_feature, neg_point_tuple_list,
                                          rescale_list[level_index])
            pos_click_query_list.append(dense_pos)
            neg_click_query_list.append(dense_neg)
            del dense_pos, dense_neg
        return pos_click_query_list, neg_click_query_list

    @torch.jit.unused
    def _set_aux_loss(self, outputs_seg_masks):
        return [{"pred_masks": a} for a in outputs_seg_masks[:-1]]


    @staticmethod
    def process_feature_dim(pixel_feature, pixel_features_size):
        max_hw, batch_size, embed_dim = pixel_feature.shape
        max_height, max_width = pixel_features_size
        assert max_hw == max_height * max_width, "The hw dimension must be equal to height * width"
        max_pixel_features = pixel_feature.view(max_height, max_width, batch_size, embed_dim)
        processed_features = max_pixel_features.permute(2, 3, 0, 1).contiguous()
        return processed_features
