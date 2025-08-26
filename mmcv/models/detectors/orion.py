# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR3D (https://github.com/WangYueFt/detr3d)
# Copyright (c) 2021 Wang, Yue
# ------------------------------------------------------------------------
# Modified from mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------
# Modified from OmniDrive(https://github.com/NVlabs/OmniDrive)
# Copyright (c) Xiaomi, Inc. All rights reserved.
# ------------------------------------------------------------------------

from sqlite3 import Timestamp
import torch
import torch.nn.functional as F
from mmcv.utils import auto_fp16
from mmcv.models import DETECTORS
import copy
import os
from mmcv.models.builder import build_head

from mmcv.core import bbox3d2result

from mmcv.models.detectors.mvx_two_stage import MVXTwoStageDetector
from mmcv.models.utils.grid_mask import GridMask

from mmcv.utils.misc import locations

from ...datasets.data_utils.constants import IGNORE_INDEX, EGO_WAYPOINT_TOKEN
from mmcv.models import builder

from ...utils.llava_llama import LlavaLlamaForCausalLM, add_special_token
from transformers import AutoTokenizer, GenerationConfig

from mmcv.utils.misc import load_model

from ..utils.positional_encoding import pos2posemb2d
import torch.nn as nn
import os
import json
import mmcv
from mmcv.utils.misc import MLN
from mmcv.models.utils.transformer import inverse_sigmoid
from pathlib import Path
import time
import re
import numpy as np
from mmcv.models.dense_heads.planning_head_plugin.metric_stp3 import PlanningMetric
from scipy.optimize import linear_sum_assignment
import cv2
from mmcv.utils import force_fp32, auto_fp16
from ..utils.freeze_module import freeze_module
from mmcv.models.utils import  DistributionModule, PredictModel,  \
                                CustomTransformerDecoder, CustomTransformerDecoderLayer, SinusoidalPosEmb, gen_sineembed_for_position, \
                                    linear_relu_ln
from mmcv.models.bricks import Linear
from mmcv.models.builder import HEADS 
import pickle
from diffusers.schedulers import DDIMScheduler
import matplotlib.pyplot as plt
from mmcv.utils.misc import memory_refresh
from mmcv.models.utils import build_transformer
from mmcv.models.builder import HEADS, build_loss 

@DETECTORS.register_module()
class Orion(MVXTwoStageDetector):
    """Orion端到端自动驾驶检测器
    
    这是一个整合了视觉-语言模型(VLM)和轨迹规划的端到端自动驾驶框架。
    它继承自MVXTwoStageDetector，提供3D目标检测、地图理解、语言推理和轨迹规划功能。
    
    主要特性：
    - 多模态感知：结合图像和点云数据
    - 视觉-语言理解：使用大语言模型进行场景推理
    - 轨迹规划：支持VAE、扩散模型、MLP三种规划方式
    - 安全约束：包含碰撞检测和地图边界约束
    """
    
    def __init__(self,
                 save_path='./results_vlm/',              # VLM结果保存路径
                 use_grid_mask=False,                     # 是否使用网格掩码数据增强
                 embed_dims=256,                          # 嵌入维度
                 LID=True,                                # 是否使用LID深度分布
                 position_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],  # 3D位置范围[x_min, y_min, z_min, x_max, y_max, z_max]
                 depth_num=64,                            # 深度采样点数量
                 depth_start = 1,                         # 深度起始值
                 pts_voxel_layer=None,                    # 点云体素化层
                 pts_voxel_encoder=None,                  # 点云体素编码器
                 pts_middle_encoder=None,                 # 点云中间编码器
                 pts_fusion_layer=None,                   # 点云融合层
                 img_backbone=None,                       # 图像骨干网络
                 pts_backbone=None,                       # 点云骨干网络
                 img_neck=None,                           # 图像特征颈部网络
                 pts_neck=None,                           # 点云特征颈部网络
                 pts_bbox_head=None,                      # 3D边界框检测头
                 map_head=None,                           # 地图检测头
                 img_roi_head=None,                       # 图像ROI检测头
                 img_rpn_head=None,                       # 图像RPN头
                 lm_head=None,                            # 语言模型头
                 tokenizer=None,                          # 文本分词器
                 train_cfg=None,                          # 训练配置
                 test_cfg=None,                           # 测试配置
                 stride=16,                               # 特征图步长
                 position_level=0,                        # 位置编码层级
                 aux_2d_only=True,                        # 是否仅在训练时使用2D辅助任务
                 frozen=True,                             # 是否冻结语言模型
                 use_lora=False,                          # 是否使用LoRA微调
                 pretrained=None,                         # 预训练模型路径
                 fp16_infer=False,                        # 是否使用FP16推理（用于快速闭环推理）
                 fp16_eval=False,                         # 是否使用FP16评估
                 fp32_infer=False,                        # 是否使用FP32推理
                 fut_ts=6,                                # 未来时间步数
                 freeze_backbone=False,                   # 是否冻结骨干网络
                 use_col_loss = False,                    # 是否使用碰撞损失
                 use_gen_token=False,                     # 是否使用生成token
                 use_critical_qa=False,                   # 是否使用关键问答
                 use_diff_decoder=False,                  # 是否使用扩散解码器
                 use_mlp_decoder=False,                   # 是否使用MLP解码器
                 plan_anchor_path=None,                   # 规划锚点路径
                 diff_loss_weight=2.0,                    # 扩散损失权重
                 ego_fut_mode=20,                         # 自车未来轨迹模态数
                 with_bound_loss=True,                    # 是否使用边界损失
                 noise_x_offset=12,                       # X方向噪声偏移
                 noise_x_scale=24,                        # X方向噪声缩放
                 noise_y_offset=10,                       # Y方向噪声偏移
                 noise_y_scale=40,                        # Y方向噪声缩放
                 qa_pretrain=False,                       # 是否为问答预训练模式
                 temporal_prompt_input=False,             # 是否使用时序提示输入
                 mix_qa_training=False,                   # 是否混合问答训练
                 loss_plan_reg=dict(type='L1Loss', loss_weight=0.25),         # 规划回归损失
                 loss_plan_bound=dict(type='PlanMapBoundLoss', loss_weight=0.1),  # 规划边界损失
                 loss_plan_col=dict(type='PlanAgentDisLoss', loss_weight=0.1),    # 规划碰撞损失
                 loss_vae_gen=dict(type='ProbabilisticLoss', loss_weight=1.0),    # VAE生成损失
                 ):
        # 调用父类构造函数，初始化MVXTwoStageDetector
        super(Orion, self).__init__(pts_voxel_layer, pts_voxel_encoder,
                             pts_middle_encoder, pts_fusion_layer,
                             img_backbone, pts_backbone, img_neck, pts_neck,
                             pts_bbox_head, img_roi_head, img_rpn_head,
                             train_cfg, test_cfg, pretrained)
        
        # 基本配置参数
        self.save_path = save_path                              # 结果保存路径
        self.mix_qa_training = mix_qa_training                  # 混合问答训练模式
        self.grid_mask = GridMask(True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)  # 网格掩码
        self.use_grid_mask = use_grid_mask                      # 是否使用网格掩码
        self.stride = stride                                    # 特征图步长：16
        self.use_col_loss = use_col_loss                        # 是否使用碰撞损失
        self.position_level = position_level                    # 位置编码层级 ：0
        self.aux_2d_only = aux_2d_only                          # 仅在训练时使用2D辅助任务：True
        
        # 查询位置编码器：将位置信息编码为特征向量
        self.query_pos = nn.Sequential(
            nn.Linear(396, embed_dims), # 396 -> 256
            nn.ReLU(),
            nn.Linear(embed_dims, embed_dims), # 256 -> 256
        )
        
        self.fut_ts = fut_ts                                    # 未来时间步数（通常为6）
        
        # 时间嵌入编码器：处理时序信息
        self.time_embedding = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.LayerNorm(embed_dims)  
        )

        # 自车姿态位置编码器
        self.ego_pose_pe = MLN(156)

        # 为3D边界框检测头设置编码器
        self.pts_bbox_head.query_pos = self.query_pos
        self.pts_bbox_head.time_embedding = self.time_embedding
        self.pts_bbox_head.ego_pose_pe = self.ego_pose_pe

        # 如果有地图检测头，同样设置编码器
        if map_head is not None:
            self.map_head = builder.build_head(map_head)
            self.map_head.query_pos = self.query_pos
            self.map_head.time_embedding = self.time_embedding
            self.map_head.ego_pose_pe = self.ego_pose_pe

        # 初始化文本分词器
        if tokenizer is not None:
            self.tokenizer =  AutoTokenizer.from_pretrained(tokenizer,
                                        model_max_length=2048,         # 最大序列长度
                                        padding_side="right",           # 右侧填充
                                        use_fast=False,                 # 不使用快速分词器
                                        )
            self.tokenizer.pad_token = self.tokenizer.unk_token     # 设置填充token
        else:
            self.tokenizer = None
        
        # 3D位置范围参数（不参与梯度更新）
        self.position_range = nn.Parameter(torch.tensor(
            position_range), requires_grad=False)  # [-61.2, -61.2, -10.0, 61.2, 61.2, 10.0]
        # 深度坐标计算：生成不同深度上的采样点
        if LID:  # 使用LID（Learnable Inverse Depth）分布
            index  = torch.arange(start=0, end=depth_num, step=1).float()
            index_1 = index + 1
            # 根据LID公式计算深度坐标，使深度分布更合理
            bin_size = (self.position_range[3] - depth_start) / (depth_num * (1 + depth_num))
            coords_d = depth_start + bin_size * index * index_1
        else:  # 使用线性分布
            index  = torch.arange(start=0, end=depth_num, step=1).float()
            bin_size = (self.position_range[3] - depth_start) / depth_num
            coords_d = depth_start + bin_size * index

        # 深度坐标参数（不参与梯度更新）
        self.coords_d = nn.Parameter(coords_d, requires_grad=False)

        # 位置编码器：将3D坐标信息编码为特征向量
        self.position_encoder = nn.Sequential(
                nn.Linear(depth_num*3, embed_dims*4),   # 输入维度：深度数*3（x,y,z）
                nn.ReLU(),
                nn.Linear(embed_dims*4, embed_dims),     # 输出维度：嵌入维度
            )
        # 设置关键问答模式
        use_critical_qa = use_critical_qa or qa_pretrain
        self.qa_pretrain = qa_pretrain
        
        # 初始化语言模型头
        if lm_head is not None:
            lm_kwargs = dict(use_gen_token=use_gen_token,use_critical_qa=use_critical_qa)
            self.lm_head = load_model(lm_head, use_lora, frozen, lm_kwargs, fp16_infer)
        
        # 如果使用生成token，添加特殊的路点token
        if use_gen_token:
            add_special_token([EGO_WAYPOINT_TOKEN], tokenizer = self.tokenizer, model = self.lm_head)
            self.lm_head.config.waypoint_token_idx = self.tokenizer(EGO_WAYPOINT_TOKEN, add_special_tokens=False).input_ids[0]
        
        # 设置轨迹规划模式标志
        self.use_gen_token = use_gen_token              # 使用生成token模式
        self.use_diff_decoder = use_diff_decoder        # 使用扩散解码器
        self.use_mlp_decoder = use_mlp_decoder          # 使用MLP解码器
        
        # 确保扩散解码器只能在生成token模式下使用
        # 断言检查：如果使用扩散解码器，则必须使用生成token模式
        assert self.use_gen_token if self.use_diff_decoder else True
        
        # === 轨迹生成模块配置 ===
        if self.use_gen_token:
            # === VAE基础的轨迹生成器配置 ===
            if not self.use_diff_decoder and not self.use_mlp_decoder: # 使用VAE生成轨迹
                # VAE模型的基础参数配置
                self.layer_dim = 4  # 层维度
                self.with_bound_loss = with_bound_loss  # 是否使用边界损失
                self.with_cur = True  # 是否包含当前状态
                
                # 生成器运动和规划的通道配置
                self.present_distribution_in_channels = 4096  # 当前分布输入通道数
                self.future_distribution_in_channels = 4096+12  # 未来分布输入通道数（4096特征+12轨迹维度）
                self.now_pred_in_channels = 64  # 当前预测输入通道数
                
                # VAE概率模型配置
                self.PROBABILISTIC = True  # 启用概率建模
                self.latent_dim = 32  # 潜在空间维度
                self.MIN_LOG_SIGMA = -5.0  # 对数标准差最小值
                self.MAX_LOG_SIGMA = 5.0   # 对数标准差最大值
                self.FUTURE_DIM = 6        # 未来维度
                self.N_GRU_BLOCKS = 3      # GRU块数量
                self.N_RES_LAYERS = 3      # 残差层数量
                self.embed_dims = embed_dims  # 嵌入维度
                self.ego_fut_mode = 6      # 自车未来模式数量
                
                # 构建当前状态的分布模块
                self.present_distribution = DistributionModule(
                    self.present_distribution_in_channels,
                    self.latent_dim,
                    min_log_sigma=self.MIN_LOG_SIGMA,
                    max_log_sigma=self.MAX_LOG_SIGMA,
                )

                # 构建未来状态的分布模块
                self.future_distribution = DistributionModule(
                    self.future_distribution_in_channels,
                    self.latent_dim,
                    min_log_sigma=self.MIN_LOG_SIGMA,
                    max_log_sigma=self.MAX_LOG_SIGMA,
                )

                # 验证通道数能被层维度整除
                assert self.present_distribution_in_channels%self.layer_dim == 0
                
                # 构建预测模型，用于从潜在空间生成特征
                self.predict_model = PredictModel(
                    in_channels=self.latent_dim,
                    out_channels=self.present_distribution_in_channels,
                    hidden_channels=int(self.present_distribution_in_channels/self.layer_dim),
                    num_layers=self.layer_dim
                )
                
                # 构建自车未来轨迹解码器（多层感知机）
                ego_fut_decoder = []
                for _ in range(2):
                    ego_fut_decoder.append(Linear(8192, 8192))
                    ego_fut_decoder.append(nn.ReLU())
                ego_fut_decoder.append(Linear(8192, self.ego_fut_mode*2))  # 输出6个模式的x,y坐标
                self.ego_fut_decoder = nn.Sequential(*ego_fut_decoder)
                
                # 构建各种损失函数
                self.loss_plan_reg = build_loss(loss_plan_reg)      # 轨迹回归损失
                self.loss_plan_bound = build_loss(loss_plan_bound)  # 边界约束损失
                if self.use_col_loss:
                    self.loss_plan_col = build_loss(loss_plan_col)  # 碰撞检测损失
                self.loss_vae_gen = build_loss(loss_vae_gen)        # VAE生成损失
            
            # === 扩散模型基础的轨迹生成器配置 ===
            elif self.use_diff_decoder:
                # 扩散模型的损失权重配置
                self.diff_loss_weight = diff_loss_weight          # 整体扩散损失权重
                self.diff_traj_cls_loss_weight = 10.0             # 轨迹分类损失权重
                self.diff_traj_reg_loss_weight = 8.0              # 轨迹回归损失权重
                
                # 噪声数据增强的偏移和缩放参数
                self.noise_x_offset = noise_x_offset              # x方向噪声偏移
                self.noise_x_scale = noise_x_scale                # x方向噪声缩放
                self.noise_y_offset = noise_y_offset              # y方向噪声偏移
                self.noise_y_scale = noise_y_scale                # y方向噪声缩放
                self.ego_fut_mode = ego_fut_mode                  # 自车未来模式数量
                
                # 加载预定义的轨迹锚点数据，用作扩散起始点
                with open(plan_anchor_path, 'rb') as f:
                    anchors = pickle.load(f)
                plan_anchor = np.array(anchors) # 形状: (20,6,2) - 20个模式，6个时间步，2个坐标维度
                
                # 验证锚点数量与配置的模式数一致
                assert self.ego_fut_mode == plan_anchor.shape[0]
                
                # 将轨迹锚点注册为不可训练的参数
                self.plan_anchor = nn.Parameter(
                    torch.tensor(plan_anchor, dtype=torch.float32),
                    requires_grad=False,
                ) # 形状: (20,6,2)

                # 构建轨迹锚点编码器，将位置信息编码为特征
                self.plan_anchor_encoder = nn.Sequential(
                    *linear_relu_ln(4096, 1, 1, 512*6),  # 线性+ReLU+LayerNorm组合
                    nn.Linear(4096, 4096),
                )
                
                # 构建时间步嵌入网络，将扩散时间步编码为特征
                self.time_mlp = nn.Sequential(
                    SinusoidalPosEmb(4096),  # 正弦位置编码
                    nn.Linear(4096, 4096),
                    nn.Mish(),               # Mish激活函数
                    nn.Linear(4096, 4096),
                )
                
                # 构建自定义的Transformer解码器层
                diff_decoder_layer = CustomTransformerDecoderLayer(
                    num_poses=6,       # 姿态数量（时间步）
                    d_model=4096,      # 模型维度
                    d_ffn=4096,        # 前馈网络维度
                    num_head=32,       # 注意力头数
                )
                
                # 构建扩散解码器，包含2层Transformer解码器
                self.diff_decoder = CustomTransformerDecoder(diff_decoder_layer, 2)
                
                # 初始化DDIM扩散调度器
                self.diffusion_scheduler = DDIMScheduler(
                    num_train_timesteps=1000,     # 训练时间步数
                    beta_schedule="scaled_linear", # beta调度策略
                    prediction_type="sample",     # 预测类型
                )
            # === MLP基础的轨迹生成器配置 ===
            elif self.use_mlp_decoder: 
                # 构建简单的路点解码器，直接预测未来路点
                self.waypoint_decoder = nn.Sequential(
                    nn.Linear(4096, 4096 // 2),  # 降维到一半
                    nn.GELU(),                    # GELU激活函数
                    nn.Linear(4096//2, 6*2),     # 输出6个路点的x,y坐标
                )
                # 使用MSE损失计算路点预测误差
                self.waypoints_loss = nn.MSELoss(reduction='none')
                
        # === 模型状态和推理配置 ===
        self.test_flag = False           # 测试模式标志
        self.planning_metric = None      # 规划指标
        
        # 混合精度推理配置
        if fp16_infer:
            self.img_backbone.half()     # 将图像骨干网络转为半精度
        self.fp16_infer = fp16_infer     # FP16推理标志
        self.fp16_eval = fp16_eval       # FP16评估标志
        
        # 验证FP16评估必须在FP16推理模式下进行
        assert fp16_infer if fp16_eval else True
        
        self.fp32_infer = fp32_infer     # FP32推理标志
        
        # 验证FP16和FP32推理不能同时启用
        assert not fp16_infer if fp32_infer else True

        # 其他模型配置
        self.freeze_backbone = freeze_backbone              # 是否冻结骨干网络
        self.temporal_prompt_input = temporal_prompt_input  # 时序提示输入配置

    @property
    def with_map_head(self):
        """判断检测器是否具有地图检测头。
        
        Returns:
            bool: 是否具有地图检测头
        """
        return hasattr(self,
                       'map_head') and self.map_head is not None
        
    @property
    def with_lm_head(self):
        """判断检测器是否具有语言模型头。
        
        Returns:
            bool: 是否具有语言模型头
        """
        return hasattr(self,
                       'lm_head') and self.lm_head is not None
        
    # @auto_fp16(apply_to=('img'), out_fp32=True)
    def extract_img_feat(self, img):
        """提取图像特征。
        
        该方法处理多视角图像输入，支持不同维度的输入格式。
        
        Args:
            img (torch.Tensor): 输入图像，可以是4D、5D或6D张量
                              - 4D: (N, C, H, W) 单视角
                              - 5D: (B, N, C, H, W) 多视角
                              - 6D: 需要先展平
        
        Returns:
            torch.Tensor: 提取的图像特征，形状为(B, N, C, H, W)
        """
        B = img.size(0)

        if img is not None:
            # 处理不同维度的输入
            if img.dim() == 6:  # 6D输入，展平前两个维度
                img = img.flatten(1, 2)
            if img.dim() == 5 and img.size(0) == 1:  # 5D输入，批次大小为1
                img.squeeze_()
            elif img.dim() == 5 and img.size(0) > 1:  # 5D输入，多批次
                B, N, C, H, W = img.size()
                img = img.reshape(B * N, C, H, W)  # 展平为4D进行处理
            
            # 应用网格掩码数据增强
            if self.use_grid_mask:
                img = self.grid_mask(img)

            # 使用骨干网络提取特征
            img_feats = self.img_backbone(img)
            if isinstance(img_feats, dict):
                img_feats = list(img_feats.values())
        else:
            return None
        
        # 如果有颈部网络，进一步处理特征
        if self.with_img_neck:
            img_feats = self.img_neck(img_feats)

        # 重新整形特征图以匹配多视角输入
        BN, C, H, W = img_feats[self.position_level].size()
        img_feats_reshaped = img_feats[self.position_level].view(B, int(BN/B), C, H, W)

        return img_feats_reshaped

    @auto_fp16(apply_to=('img'), out_fp32=True)
    def extract_feat(self, img):
        """从图像和点云中提取特征。
        
        在Orion中主要使用图像特征，不使用点云数据。
        
        Args:
            img (torch.Tensor): 输入图像
        
        Returns:
            torch.Tensor: 提取的图像特征
        """
        img_feats = self.extract_img_feat(img)
        return img_feats

    def prepare_location(self, img_metas, **data):
        """准备位置信息用于位置编码。
        
        该方法生成特征图上每个像素的位置坐标。
        
        Args:
            img_metas (list): 图像元数据
            **data: 其他数据，包含图像特征
        
        Returns:
            torch.Tensor: 位置坐标，形状为(BN, H, W, 2)
        """
        pad_h, pad_w, _ = img_metas[0]['pad_shape'][0]  # 获取图像填充后的尺寸
        bs, n = data['img_feats'].shape[:2]             # 批次大小和相机数量
        x = data['img_feats'].flatten(0, 1)             # 展平维度从(bs, n, c, h, w) 到 (bs*n, c, h, w)
        # 生成位置网格
        location = locations(x, self.stride, pad_h, pad_w)[None].repeat(bs*n, 1, 1, 1)
        return location

    def forward_roi_head(self, location, **data):
        """前向传播ROI棆测头。
        
        Args:
            location (torch.Tensor): 位置坐标
            **data: 其他数据
        
        Returns:
            dict: ROI检测结果
        """
        # 在推理时且仅使用2D辅助任务，或者没有ROI头时，返回空结果
        if (self.aux_2d_only and not self.training) or not self.with_img_roi_head:
            return {'topk_indexes':None}
        else:
            outs_roi = self.img_roi_head(location, **data)
            return outs_roi

    def position_embeding(self, data, memory_centers, img_metas):
        """生成位置编码用于3D检测。
        
        该方法将图像坐标转换为3D世界坐标，并生成位置编码。
        
        Args:
            data (dict): 输入数据，包含相机内参和外参
            memory_centers (torch.Tensor): 特征图上的位置中心
            img_metas (list): 图像元数据
        
        Returns:
            torch.Tensor: 3D位置编码，形状为(B, num_tokens, embed_dims)
        """
        eps = 1e-5
        BN, H, W, _ = memory_centers.shape
        B = data['cam_intrinsic'].size(0)

        # 提取相机内参中的焦距信息
        intrinsic = torch.stack([data['cam_intrinsic'][..., 0, 0], data['cam_intrinsic'][..., 1, 1]], dim=-1)
        intrinsic = torch.abs(intrinsic) / 1e3  # 归一化
        intrinsic = intrinsic.repeat(1, H*W, 1).view(B, -1, 2)
        LEN = intrinsic.size(1)

        num_sample_tokens = LEN

        # 获取图像填充尺寸并调整位置坐标
        pad_h, pad_w, _ = img_metas[0]['pad_shape'][0]
        memory_centers[..., 0] = memory_centers[..., 0] * pad_w
        memory_centers[..., 1] = memory_centers[..., 1] * pad_h

        D = self.coords_d.shape[0]  # 深度采样点数量

        # 扩展位置中心到所有深度
        memory_centers = memory_centers.detach().view(B, LEN, 1, 2)
        topk_centers = memory_centers.repeat(1, 1, D, 1)
        coords_d = self.coords_d.view(1, 1, D, 1).repeat(B, num_sample_tokens, 1 , 1)
        coords = torch.cat([topk_centers, coords_d], dim=-1)  # 拼接x,y,z坐标
        coords = torch.cat((coords, torch.ones_like(coords[..., :1])), -1)  # 添加齐次坐标
        
        # 处理深度为0的情况
        coords[..., :2] = coords[..., :2] * torch.maximum(coords[..., 2:3], torch.ones_like(coords[..., 2:3])*eps)

        coords = coords.unsqueeze(-1)

        # 使用相机外参将图像坐标转换为3D世界坐标
        img2lidars = data['lidar2img'].inverse()
        img2lidars = img2lidars.view(BN, 1, 1, 4, 4).repeat(1, H*W, D, 1, 1).view(B, LEN, D, 4, 4)

        coords3d = torch.matmul(img2lidars, coords).squeeze(-1)[..., :3]
        # 将3D坐标归一化到[0,1]范围
        coords3d[..., 0:3] = (coords3d[..., 0:3] - self.position_range[0:3]) / (self.position_range[3:6] - self.position_range[0:3])
        coords3d = coords3d.reshape(B, -1, D*3)
      
        # 使用反 sigmoid函数处理坐标
        pos_embed  = inverse_sigmoid(coords3d)
        # 使用位置编码器生成最终的位置编码
        coords_position_embeding = self.position_encoder(pos_embed)

        return coords_position_embeding

    # @force_fp32(apply_to=('img'))
    def forward(self, data, return_loss=True):
        """根据return_loss参数调用forward_train或forward_test。
        
        这是Orion的主要前向传播方法，根据是否为训练模式来决定调用哪个具体的前向传播函数。
        
        Args:
            data (dict): 输入数据，包含图像、标签等
            return_loss (bool): 是否返回损失
                - True: 训练模式，返回损失
                - False: 推理模式，返回检测结果
        
        Returns:
            dict: 训练时返回损失字典，推理时返回检测结果
        
        Note:
            当return_loss=True时，img和img_metas是单层嵌套的
            当return_loss=False时，img和img_metas是双层嵌套的，外层表示测试时增强
        """
        if return_loss:
            # 训练模式：计算损失
            losses = self.forward_train(**data)
            loss, log_vars = self._parse_losses(losses)
            outputs = dict(
                loss=loss, log_vars=log_vars, num_samples=len(data['img_metas']))
            return outputs
        else:
            # 推理模式：返回检测结果
            return self.forward_test(**data)
        
    def forward_train(self,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_attr_labels= None,
                      map_gt_bboxes_3d=None,
                      map_gt_labels_3d=None,
                      input_ids=None,
                      vlm_labels=None,
                      ego_fut_trajs = None,
                      **data):
        """前向训练函数
        
        这是Orion检测器的主要训练入口点，负责协调多模态数据的处理和训练流程。
        该函数处理视觉数据、语言输入和轨迹标签，然后调用forward_pts_train进行具体的训练。
        
        Args:
            img_metas (list[dict], optional): 每个样本的元信息，包含相机参数、坐标变换等
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional): 3D目标检测的真值边界框
            gt_labels_3d (list[torch.Tensor], optional): 3D边界框的真值类别标签
            gt_attr_labels (list[torch.Tensor], optional): 目标属性标签（如速度状态等）
            map_gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional): 地图元素的真值边界框
            map_gt_labels_3d (list[torch.Tensor], optional): 地图元素的真值类别标签
            input_ids (list[torch.Tensor], optional): 语言模型的输入token序列
            vlm_labels (list[torch.Tensor], optional): 视觉-语言模型的标签序列
            ego_fut_trajs (torch.Tensor, optional): 自车未来轨迹的真值数据
            **data: 其他训练数据，包括图像、点云等
            
        Returns:
            dict: 包含各个分支损失的字典，用于反向传播训练
        """
        if self.test_flag: # 用于间隔评估时的内存重置
            self.pts_bbox_head.reset_memory()
            self.test_flag = False
            
        # 处理语言模型的输入数据
        if self.tokenizer is not None:
            # 对input_ids进行padding，确保批处理时序列长度一致
            input_ids = torch.nn.utils.rnn.pad_sequence(
                input_ids, # 列表形式的token序列，例如[(76,)]
                batch_first=True,
                padding_value=self.tokenizer.pad_token_id) # 输出形状: (batch_size, max_length)
            
            # 对视觉-语言模型的标签进行padding
            vlm_labels = torch.nn.utils.rnn.pad_sequence(vlm_labels, # 列表形式的标签序列
                                                    batch_first=True,
                                                    padding_value=IGNORE_INDEX) # 使用IGNORE_INDEX填充，避免计算损失
            
            # 截断输入序列到模型最大长度，防止超出模型容量
            input_ids = input_ids[:, :self.tokenizer.model_max_length] # 默认为2048
            vlm_labels = vlm_labels[:, :self.tokenizer.model_max_length]
            
            # 生成注意力掩码，标记非填充位置为1，填充位置为0
            vlm_attn_mask = input_ids.ne(self.tokenizer.pad_token_id) # shape: (batch_size, sequence_length)
        else:
            # 如果没有语言模型，则设置为None
            input_ids = None
            vlm_labels = None
            vlm_attn_mask = None
            
        # 处理图像元数据，从嵌套列表中提取第一个元素
        img_metas = [img_meta[0] for img_meta in img_metas]

        # 提取图像特征，这是视觉理解的基础
        data['img_feats'] = self.extract_feat(data['img'])
        
        # 调用点云分支的训练函数，进行具体的多模态融合训练
        losses = self.forward_pts_train(gt_bboxes_3d, gt_labels_3d, gt_attr_labels,
                                       map_gt_bboxes_3d, map_gt_labels_3d, img_metas,
                                       input_ids, vlm_labels, vlm_attn_mask, ego_fut_trajs, **data)

        return losses


    def forward_pts_train(self,
                          gt_bboxes_3d,
                          gt_labels_3d,
                          gt_attr_labels,
                          map_gt_bboxes_3d,
                          map_gt_labels_3d,   
                          img_metas,
                          input_ids, 
                          vlm_labels, 
                          vlm_attn_mask,
                          ego_fut_trajs,
                          **data):
        """点云分支的前向训练函数
        
        这是Orion框架的核心训练函数，负责协调多个模块的训练：
        1. 3D目标检测模块：识别和定位周围车辆、行人等
        2. 地图理解模块：检测道路线、交通标志等地图元素
        3. 视觉-语言模块：理解驾驶场景并生成语义理解
        4. 轨迹规划模块：根据环境理解生成安全可行的驾驶轨迹
        
        Args:
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`]): 3D目标检测的真值边界框
            gt_labels_3d (list[torch.Tensor]): 3D边界框的真值类别标签
            gt_attr_labels (list[torch.Tensor]): 目标属性标签（如速度状态等）
            map_gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`]): 地图元素的真值边界框
            map_gt_labels_3d (list[torch.Tensor]): 地图元素的真值类别标签
            img_metas (list[dict]): 每个样本的元数据信息
            input_ids (torch.Tensor): 语言模型的输入token序列
            vlm_labels (torch.Tensor): 视觉-语言模型的标签序列
            vlm_attn_mask (torch.Tensor): 注意力掩码，标记有效token位置
            ego_fut_trajs (torch.Tensor): 自车未来轨迹的真值数据
            **data: 其他训练数据，包括图像特征、点云等
            
        Returns:
            dict: 包含各个模块损失的字典，用于整体的反向传播训练
        """
        # 获取批处理大小
        B = data['img'].shape[0]
        
        # 准备位置信息，包含相机坐标变换和空间位置编码
        location = self.prepare_location(img_metas, **data) # 输出形状: (6, 40, 40, 2)
        
        # 生成位置编码，为特征提供空间位置信息
        pos_embed = self.position_embeding(data, location, img_metas) # 输出形状: (1, 9600, 256)
        
        # 初始化损失字典，用于收集各个模块的损失
        losses = dict()

        # === 3D目标检测模块训练 ===
        if self.with_pts_bbox:
            # 调用3D检济头，进行目标检测和特征提取
            outs_bbox, det_query = self.pts_bbox_head(img_metas, pos_embed, **data) # det_query形状: (1, 257, 4096)
            
            # 克隆检测查询特征，用于后续的视觉理解
            vision_embeded_obj = det_query.clone()
            
            # 准备损失计算的输入参数
            loss_inputs = [gt_bboxes_3d, gt_labels_3d, outs_bbox, gt_attr_labels]
            
            # 如果需要预测交通灯状态，添加相关数据
            if self.pts_bbox_head.pred_traffic_light_state:
                loss_inputs.append(data['traffic_state'])
                loss_inputs.append(data['traffic_state_mask'])
                
            # 计算检测损失，区分是否使用碰撞损失
            if self.use_col_loss:
                # 带碰撞检测的损失计算，返回智能体输出用于轨迹规划
                loss, agent_outs = self.pts_bbox_head.loss(*loss_inputs)
            else:
                # 标准检测损失计算
                loss = self.pts_bbox_head.loss(*loss_inputs)
                
            # 将检测损失添加到总损失中
            losses.update(loss)
            
        # === 地图理解模块训练 ===    
        if self.with_map_head:
            # 调用地图检测头，检测道路线、交通标志等地图元素
            outs_lane, map_query = self.map_head(img_metas, pos_embed, **data)
            
            # 克隆地图查询特征，用于后续的视觉理解
            vision_embeded_map = map_query.clone()
            
            # 处理地图真值数据，参考VAD的转换方式
            device = gt_labels_3d[0].device
            map_gt_vecs_list = copy.deepcopy(map_gt_bboxes_3d)
            
            # 将地图元素的采样点转换为适合损失计算的格式
            # 在最后一个维度上添加一个维度，用于高度信息
            lane_pts = [F.pad(map_gt_bboxes.fixed_num_sampled_points.to(device),(0,1)) 
                       for map_gt_bboxes in map_gt_vecs_list]
            
            # 准备地图损失计算的输入参数
            loss_inputs = [lane_pts, map_gt_labels_3d, outs_lane, img_metas]

            # 调试代码：可用于保存地图数据进行分析
            if False:
                import pickle
                with open('lane_pts.pkl', 'wb') as file:
                    pickle.dump(lane_pts, file)
                    
            # 计算并更新地图理解损失
            losses.update(self.map_head.loss(*loss_inputs))

        # === 视觉-语言模块训练 ===
        if self.with_lm_head:
            # 检查是否使用生成式token模式（即是否需要生成轨迹）
            if self.use_gen_token:
                # 融合目标检测和地图理解的视觉特征
                # 连接目标特征和地图特征，形成统一的视觉表示
                vision_embeded = torch.cat([vision_embeded_obj, vision_embeded_map], dim=1) # 形状: (1, 513, 4096)
                
                # 调用语言模型，进行视觉-语言理解并提取自车特征
                vlm_loss, ego_feature = self.lm_head(input_ids=input_ids, 
                                                   attention_mask=vlm_attn_mask, 
                                                   labels=vlm_labels, 
                                                   images=vision_embeded, 
                                                   use_cache=False, 
                                                   return_ego_feature=True)
                
                # 处理混合QA训练模式
                if self.mix_qa_training:
                    # 创建虚拟的自车特征，用于没有路点token的情况
                    dummy_ego_feature = self.lm_head.get_model().embed_tokens(
                        torch.tensor([[self.lm_head.config.waypoint_token_idx] for _ in range(B)]).cuda())
                    dummy_ego_feature = dummy_ego_feature.squeeze(1)
                    
                    # 检查输入中是否包含路点token
                    valid_input_mask = (input_ids == self.lm_head.config.waypoint_token_idx).sum(dim=-1).to(torch.bool)
                    
                    # 只在有效输入位置替换为真实的自车特征
                    dummy_ego_feature[valid_input_mask] = ego_feature
                    ego_feature = dummy_ego_feature
                    
                    # 更新未来轨迹的掩码，在非有效情况下不计算损失
                    data['ego_fut_masks'][:,0,0] *= valid_input_mask.unsqueeze(-1)
                    
                # 更新视觉-语言模型损失
                losses.update(vlm_loss=vlm_loss[0])
                
                # 准备当前状态用于轨迹预测
                current_states = ego_feature.unsqueeze(1)

                # === VAE基础的轨迹预测 ===
                if not self.use_diff_decoder and not self.use_mlp_decoder:
                    # 初始化概率分布组件和噪声
                    distribution_comp = {}
                    noise = None
                    self.fut_ts = 6  # 未来时间步数
                    
                    # 在训练时准备未来轨迹的输入数据
                    if self.training:
                        future_distribution_inputs = ego_fut_trajs.reshape(B, ego_fut_trajs.shape[1], -1)
                        
                    # 如果使用概率模型，进行分布前向传播
                    if self.PROBABILISTIC:
                        sample, output_distribution = self.distribution_forward(
                            current_states, future_distribution_inputs, noise
                        )
                        distribution_comp = {**distribution_comp, **output_distribution}

                    # 预测未来状态，结合当前状态和采样结果
                    hidden_states = ego_feature.unsqueeze(1)
                    states_hs, future_states_hs = \
                        self.future_states_predict(B, sample, hidden_states, current_states)

                    # 提取自车查询特征，用于轨迹生成
                    ego_query_hs = \
                        states_hs[:, :, 0, :].unsqueeze(1).permute(0, 2, 1, 3)
                        
                    # 逐时间步生成未来轨迹
                    ego_fut_trajs_list = []
                    for i in range(self.fut_ts):
                        # 使用自车轨迹解码器生成每个时间步的位置
                        outputs_ego_trajs = self.ego_fut_decoder(ego_query_hs[i]).reshape(B, self.ego_fut_mode, 2)
                        ego_fut_trajs_list.append(outputs_ego_trajs)

                    # 将所有时间步的轨迹堆叠成最终的预浌结果
                    ego_fut_preds = torch.stack(ego_fut_trajs_list, dim=2)
                    # 处理道路线约束信息，用于轨迹规划的边界检查
                    lane_scores = outs_lane['all_lane_cls_one2one'][-1]  # 道路线置信度分数
                    lane_preds = outs_lane['all_lane_preds_one2one'][-1]  # 道路线预测结果
                    
                    # 对道路线预测结果进行边界约束，确保在有效范围内
                    for p in range(self.map_head.n_control):
                        # 对x坐标进行约束
                        lane_preds[..., 3 * p].clamp_(min=self.map_head.pc_range[0], max=self.map_head.pc_range[3])
                        # 对y坐标进行约束
                        lane_preds[..., 3 * p + 1].clamp_(min=self.map_head.pc_range[1], max=self.map_head.pc_range[4])
                        
                    # 重新整形道路线数据，只保留x、y坐标
                    lane_preds = lane_preds.reshape(lane_preds.shape[0],lane_preds.shape[1],-1,3)[...,:2]
                    
                    # 准备轨迹规划损失的输入参数
                    if self.with_bound_loss:
                        # 包含边界约束损失的情况
                        loss_plan_input = [ego_fut_preds, ego_fut_trajs[:,0], data['ego_fut_masks'][:,0,0], 
                                         data['ego_fut_cmd'][:,0,0], lane_preds, lane_scores]
                    else:
                        # 不包含边界约束损失的情况
                        loss_plan_input = [ego_fut_preds, ego_fut_trajs[:,0], data['ego_fut_masks'][:,0,0], 
                                         data['ego_fut_cmd'][:,0,0]]
                    
                    # 计算轨迹规划损失
                    if self.use_col_loss:
                        # 包含碰撞检测的规划损失
                        loss_planning_dict = self.loss_planning(*loss_plan_input, **agent_outs)
                    else:
                        # 标准规划损失
                        loss_planning_dict = self.loss_planning(*loss_plan_input)
                        
                    # 更新规划损失
                    losses.update(loss_planning_dict)
                    
                    # 计算VAE生成损失，用于正则化概率分布
                    loss_vae_gen = self.loss_vae_gen(distribution_comp, data['ego_fut_masks'][:,0,0])
                    loss_vae_gen = torch.nan_to_num(loss_vae_gen)  # 处理可能的NaN值
                    losses.update(loss_vae_gen=loss_vae_gen)
                # === 扩散模型基础的轨迹预测 ===
                elif self.use_diff_decoder:
                    bs = B
                    device = ego_feature.device
                    
                    # 1. 对轨迹锚点添加截断噪声
                    # 复制预定义的轨迹锚点作为初始点
                    plan_anchor = self.plan_anchor.unsqueeze(0).repeat(bs,1,1,1)
                    
                    # 对轨迹进行归一化处理
                    odo_info_fut = self.norm_odo(plan_anchor)
                    
                    # 随机生成时间步和噪声
                    timesteps = torch.randint(
                        0, 50, (bs,), device=device
                    )
                    noise = torch.randn(odo_info_fut.shape, device=device)
                    
                    # 使用扩散调度器添加噪声到原始轨迹
                    noisy_traj_points = self.diffusion_scheduler.add_noise(
                        original_samples=odo_info_fut,
                        noise=noise,
                        timesteps=timesteps,
                    ).float()
                    
                    # 将噪声轨迹约束在[-1, 1]范围内
                    noisy_traj_points = torch.clamp(noisy_traj_points, min=-1, max=1)
                    
                    # 反归一化处理，转换回原始坐标系
                    noisy_traj_points = self.denorm_odo(noisy_traj_points)

                    # 调试可视化代码（已注释）
                    # ============================================debug===========================================================
                    # self.noising_vis(self,plan_anchor,device)
                    # ============================================debug===========================================================
                    
                    ego_fut_mode = noisy_traj_points.shape[1]  # 获取未来轨迹模式数量
                    
                    # 2. 将噪声轨迹点投射到查询特征
                    # 为噪声轨迹生成正弦位置编码
                    traj_pos_embed = gen_sineembed_for_position(noisy_traj_points, hidden_dim=512)
                   
                    # 将位置编码展平并编码
                    traj_pos_embed = traj_pos_embed.flatten(-2)
                    traj_feature = self.plan_anchor_encoder(traj_pos_embed)
                    traj_feature = traj_feature.view(bs, ego_fut_mode, -1)
                    
                    # 3. 对时间步进行嵌入编码
                    time_embed = self.time_mlp(timesteps)
                    time_embed = time_embed.view(bs, 1, -1)

                    # 4. 开始堆叠的解码器处理
                    poses_reg_list, poses_cls_list = self.diff_decoder(traj_feature, noisy_traj_points, 
                                                                      current_states, time_embed)
                    
                    # 准备目标轨迹，计算累积位移
                    targets = torch.cumsum(ego_fut_trajs, dim=-2).squeeze(1)
                    trajectory_loss_dict = {}

                    # 处理道路线约束信息用于扩散轨迹规划
                    lane_scores = outs_lane['all_lane_cls_one2one'][-1]
                    lane_preds = outs_lane['all_lane_preds_one2one'][-1]
                    
                    # 对道路线预测结果进行边界约束
                    for p in range(self.map_head.n_control):
                        lane_preds[..., 3 * p].clamp_(min=self.map_head.pc_range[0], max=self.map_head.pc_range[3])
                        lane_preds[..., 3 * p + 1].clamp_(min=self.map_head.pc_range[1], max=self.map_head.pc_range[4])
                        
                    # 重新整形道路线数据，只保留x、y坐标
                    lane_preds = lane_preds.reshape(lane_preds.shape[0],lane_preds.shape[1],-1,3)[...,:2]
                    
                    # 遍历每个解码器层，计算对应的扩散损失
                    for idx, (poses_reg, poses_cls) in enumerate(zip(poses_reg_list, poses_cls_list)):
                        # 计算扩散轨迹规划的三类损失：分类损失、回归损失、边界约束损失
                        trajectory_cls_loss, trajectory_reg_loss, trajectory_bound_loss = \
                            self.loss_planning_diffusion(poses_reg, poses_cls, targets, plan_anchor, 
                                                        data['ego_fut_masks'][:,0,0], lane_preds, lane_scores)
                        
                        # 将每层的损失分别存储
                        trajectory_loss_dict[f"traj_diff_loss_cls_{idx}"] = trajectory_cls_loss
                        trajectory_loss_dict[f"traj_diff_loss_reg_{idx}"] = trajectory_reg_loss
                        trajectory_loss_dict[f"traj_diff_loss_bound_{idx}"] = trajectory_bound_loss
                        
                    # 更新扩散轨迹损失
                    losses.update(trajectory_loss_dict)
                # === MLP基础的轨迹预测 ===
                elif self.use_mlp_decoder:
                    # 使用简单的MLP解码器直接预测路点
                    waypoint = self.waypoint_decoder(current_states)
                    waypoint = waypoint.reshape(-1, 2)  # 将路点重新整形为(N, 2)
                    
                    # 计算路点预测损失
                    wp_loss = self.waypoints_loss(waypoint.to(torch.float32), 
                                                ego_fut_trajs.view(-1, 2).to(torch.float32))
                    
                    # 如果有未来轨迹掩码，则忽略无效的轨迹监督
                    if 'ego_fut_masks' in data:
                        wp_loss = (wp_loss * data['ego_fut_masks'].view(-1, 1)).mean()
                    else:
                        wp_loss = wp_loss.mean()
                        
                    # 处理可能的NaN值
                    wp_loss = torch.nan_to_num(wp_loss)
                    losses.update(wp_loss=wp_loss)
            else:
                # 不使用生成token模式，仅进行标准的视觉-语言模型训练
                waypoint = None
                
                # 融合目标检测和地图理解的视觉特征
                vision_embeded = torch.cat([vision_embeded_obj, vision_embeded_map], dim=1) # 形状: (1, 513, 4096)
                
                # 调用语言模型进行标准的视觉-语言理解训练
                vlm_loss = self.lm_head(input_ids=input_ids, 
                                      attention_mask=vlm_attn_mask, 
                                      labels=vlm_labels, 
                                      images=vision_embeded, 
                                      use_cache=False)
                # 更新视觉-语言模型损失
                losses.update(vlm_loss=vlm_loss[0])
                
        # 返回所有模块的损失字典
        return losses
    
    def forward_test(self, img_metas, **data):
        if not self.test_flag: #for interval evaluation
            if self.with_pts_bbox:
                self.pts_bbox_head.reset_memory()
            if self.with_map_head:
                self.map_head.reset_memory()
            self.test_flag = True
        for var, name in [(img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError('{} must be a list, but got {}'.format(
                    name, type(var)))
        for key in data:
            if key not in ['img', 'input_ids','gt_bboxes_3d','vlm_labels']:
                data[key] = data[key][0][0].unsqueeze(0)
            else:
                data[key] = data[key][0]
        return self.simple_test(img_metas[0], **data)

    def simple_test_pts(self, img_metas, **data):
        """Test function of point cloud branch."""
        B = 1
        mapped_class_names = [
        'car','van','truck','bicycle','traffic_sign','traffic_cone','traffic_light','pedestrian','others'
        ]

        location = self.prepare_location(img_metas, **data)
        outs_roi = self.forward_roi_head(location, **data)
        pos_embed = self.position_embeding(data, location, img_metas)
        bbox_results = []
        if self.with_pts_bbox:
            outs, det_query = self.pts_bbox_head(img_metas, pos_embed, **data)
            vision_embeded_obj = det_query.clone()
            if self.use_col_loss:
                bbox_list = self.pts_bbox_head.get_motion_bboxes(
                outs, img_metas)
                for bboxes, scores, labels, trajs in bbox_list:
                    bbox_result = bbox3d2result(bboxes, scores, labels)
                    bbox_result['trajs_3d'] = trajs.cpu()
                    bbox_results.append(bbox_result)
            else:
                bbox_list = self.pts_bbox_head.get_bboxes(
                    outs, img_metas)
                for bboxes, scores, labels in bbox_list:
                    bbox_results.append(bbox3d2result(bboxes, scores, labels))
        
        lane_results = None 
        if self.with_map_head:
            outs, map_query = self.map_head(img_metas, pos_embed, **data)
            vision_embeded_map = map_query.clone()
            lane_results = self.map_head.get_bboxes(outs, img_metas)
        generated_text = []
        metric_dict = {}
        if not (self.fp16_infer or self.fp32_infer) or self.fp16_eval :
            gt_attr_label = data['gt_attr_labels'][0].to('cpu')
            gt_bbox = data['gt_bboxes_3d'][0]
            fut_valid_flag = bool(data['fut_valid_flag'][0])
            gt_label = data['gt_labels_3d'][0].to('cpu')
            if self.use_col_loss:
                score_threshold = 0.6
                with torch.no_grad():
                    c_bbox_results = copy.deepcopy(bbox_results)
                    bbox_result = c_bbox_results[0]
                    # filter pred bbox by score_threshold
                    mask = bbox_result['scores_3d'] > score_threshold
                    bbox_result['boxes_3d'] = bbox_result['boxes_3d'][mask]
                    bbox_result['scores_3d'] = bbox_result['scores_3d'][mask]
                    bbox_result['labels_3d'] = bbox_result['labels_3d'][mask]
                    bbox_result['trajs_3d'] = bbox_result['trajs_3d'][mask]

                    matched_bbox_result = self.assign_pred_to_gt_vip3d(
                        bbox_result, gt_bbox, gt_label)

                    metric_dict = self.compute_motion_metric_vip3d(
                            gt_bbox, gt_label, gt_attr_label, bbox_result,
                            matched_bbox_result, mapped_class_names)
            
        if self.with_lm_head:
            history_input_output_id = []
            vision_embeded = torch.cat([vision_embeded_obj, vision_embeded_map], dim=1) # (1, 513, 4096)
            for i, input_ids in enumerate(data['input_ids'][0]):
                input_ids = input_ids.unsqueeze(0)
                special_token_inputs = False
                if not self.qa_pretrain:
                    if hasattr(self.lm_head.config,'waypoint_token_idx'):
                        if isinstance(self.lm_head.config.waypoint_token_idx,list):
                            for sptoken in self.lm_head.config.waypoint_token_idx:
                                if sptoken in input_ids:
                                    special_token_inputs = True
                                    break
                        else:
                            special_token_inputs = self.lm_head.config.waypoint_token_idx in input_ids
                if self.use_gen_token and special_token_inputs: # must be the final round conversation
                    history_input_output_id.append(input_ids)
                    context_input_ids = torch.cat(history_input_output_id,dim=-1)
                    ego_feature = self.lm_head.inference_ego(
                        inputs=context_input_ids,
                        images=vision_embeded,
                        do_sample=True,
                        temperature=0.1,
                        top_p=0.75,
                        num_beams=1,
                        max_new_tokens=320,
                        use_cache=True,
                        return_ego_feature=True
                    )
                    ego_feature = ego_feature.to(torch.float32)
                    current_states = ego_feature.unsqueeze(1)
                    if not self.use_diff_decoder and not self.use_mlp_decoder: # VAE-based generate 
                        distribution_comp = {}
                        noise = None
                        self.fut_ts = 6
                        if self.PROBABILISTIC:
                            # Do probabilistic computation
                            sample, output_distribution = self.distribution_forward(
                                current_states, None, noise
                            )
                            distribution_comp = {**distribution_comp, **output_distribution}

                        # 2. predict future state from distribution
                        hidden_states = ego_feature.unsqueeze(1)
                        states_hs, future_states_hs = \
                            self.future_states_predict(B, sample, hidden_states, current_states)

                        ego_query_hs = \
                            states_hs[:, :, 0, :].unsqueeze(1).permute(0, 2, 1, 3)
                        ego_fut_trajs_list = []
                        for i in range(self.fut_ts):
                            outputs_ego_trajs = self.ego_fut_decoder(ego_query_hs[i]).reshape(B, self.ego_fut_mode, 2)
                            ego_fut_trajs_list.append(outputs_ego_trajs)

                        ego_fut_preds = torch.stack(ego_fut_trajs_list, dim=2)
                    elif self.use_diff_decoder:
                        step_num = 2
                        bs = ego_feature.shape[0]
                        device = ego_feature.device
                        self.diffusion_scheduler.set_timesteps(1000, device)
                        step_ratio = 20 / step_num
                        roll_timesteps = (np.arange(0, step_num) * step_ratio).round()[::-1].copy().astype(np.int64)
                        roll_timesteps = torch.from_numpy(roll_timesteps).to(device)

                        # 1. add truncated noise to the plan anchor
                        plan_anchor = self.plan_anchor.unsqueeze(0).repeat(bs,1,1,1)
                        img = self.norm_odo(plan_anchor)
                        noise = torch.randn(img.shape, device=device)
                        trunc_timesteps = torch.ones((bs,), device=device, dtype=torch.long) * 8
                        img = self.diffusion_scheduler.add_noise(original_samples=img, noise=noise, timesteps=trunc_timesteps)
                        noisy_trajs = self.denorm_odo(img)
                        ego_fut_mode = img.shape[1]
                        for k in roll_timesteps[:]:
                            x_boxes = torch.clamp(img, min=-1, max=1)
                            noisy_traj_points = self.denorm_odo(x_boxes)

                            # 2. proj noisy_traj_points to the query
                            traj_pos_embed = gen_sineembed_for_position(noisy_traj_points,hidden_dim=512)
                            traj_pos_embed = traj_pos_embed.flatten(-2)
                            traj_feature = self.plan_anchor_encoder(traj_pos_embed)
                            traj_feature = traj_feature.view(bs,ego_fut_mode,-1)

                            timesteps = k
                            if not torch.is_tensor(timesteps):
                                # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
                                timesteps = torch.tensor([timesteps], dtype=torch.long, device=img.device)
                            elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
                                timesteps = timesteps[None].to(img.device)
                            
                            # 3. embed the timesteps
                            timesteps = timesteps.expand(img.shape[0])
                            time_embed = self.time_mlp(timesteps)
                            time_embed = time_embed.view(bs,1,-1)

                            # 4. begin the stacked decoder
                            poses_reg_list, poses_cls_list = self.diff_decoder(traj_feature, noisy_traj_points, current_states, time_embed)
                            poses_reg = poses_reg_list[-1]
                            poses_cls = poses_cls_list[-1]
                            x_start = poses_reg[...,:2]
                            x_start = self.norm_odo(x_start)
                            img = self.diffusion_scheduler.step(
                                model_output=x_start,
                                timestep=k,
                                sample=img
                            ).prev_sample
                        mode_idx = poses_cls.argmax(dim=-1)
                        mode_masks = torch.zeros(*poses_cls.shape[:2],device=poses_cls.device)
                        for mask, idx in zip(mode_masks, mode_idx):
                            mask[idx] = 1
                        mode_masks = mode_masks.to(torch.bool)
                        # best_reg = poses_reg[mode_masks]
                        ego_fut_preds = poses_reg
                    elif self.use_mlp_decoder:
                        waypoint = self.waypoint_decoder(current_states)
                        waypoint = waypoint.reshape(-1,2)
                else:
                    history_input_output_id.append(input_ids)
                    context_input_ids = torch.cat(history_input_output_id,dim=-1)
                    output_ids = self.lm_head.generate(
                        inputs=context_input_ids,
                        images=vision_embeded,
                        do_sample=True,
                        temperature=0.1,
                        top_p=0.75,
                        num_beams=1,
                        max_new_tokens=320,
                        use_cache=True
                    )
                    generated_text.append(
                        dict(
                        Q=img_metas[0]['vlm_labels'].data[i],
                        A=self.tokenizer.batch_decode(output_ids, skip_special_tokens=True),
                    ))
                    history_input_output_id.append(output_ids)
 
            full_match = False
            if not self.qa_pretrain:
                if self.use_gen_token:
                    if not self.use_diff_decoder and not self.use_mlp_decoder:
                        mask_active_cmd = data['ego_fut_cmd'][:,0,0] == 1
                        ego_fut_preds_inactive = ego_fut_preds[~mask_active_cmd].to('cpu')
                        ego_fut_preds = ego_fut_preds[mask_active_cmd].flatten(0,1).to('cpu') # (6, 2)
                    elif self.use_diff_decoder:
                        mask_active_cmd = mode_masks
                        ego_fut_preds_inactive = ego_fut_preds[~mask_active_cmd].to('cpu')
                        ego_fut_preds = ego_fut_preds[mask_active_cmd].flatten(0,1).to('cpu') # (6, 2)
                    elif self.use_mlp_decoder:
                        ego_fut_preds = waypoint.to('cpu')
                        ego_fut_preds_inactive = None
                else:
                    traj = generated_text[0]['A'][0]
                    full_match = re.search(r'\[PT, \((\+?[\d\.-]+, \+?[\d\.-]+)\)(, \(\+?[\d\.-]+, \+?[\d\.-]+\))*\]', traj)

                    if full_match:
                        coordinates_matches = re.findall(r'\(\+?[\d\.-]+, \+?[\d\.-]+\)', full_match.group(0))
                        coordinates = [tuple(map(float, re.findall(r'-?\d+\.\d+', coord))) for coord in coordinates_matches]
                        coordinates_array = np.array(coordinates)
                        ego_fut_preds = torch.tensor(coordinates_array)
                        if len(ego_fut_preds) != 6: # for unstable text outputs during close-loop evaluations
                            ego_fut_preds = torch.zeros(6,2)
                    else:
                        ego_fut_preds = torch.zeros(6,2) # for unstable text outputs during close-loop evaluations
                        full_match = True

            if self.use_gen_token or full_match:
                ego_fut_preds = ego_fut_preds.to(torch.float32) # for fp16 infer
                if not self.use_diff_decoder:
                    ego_fut_pred = ego_fut_preds.cumsum(dim=-2) 
                else:
                    ego_fut_pred = ego_fut_preds
                if not (self.fp16_infer or self.fp32_infer) or self.fp16_eval:
                    ego_fut_trajs = data['ego_fut_trajs'][0, 0]
                    ego_fut_trajs = ego_fut_trajs.cumsum(dim=-2)
                    metric_dict_planner_stp3 = self.compute_planner_metric_stp3(
                            pred_ego_fut_trajs = ego_fut_pred[None].to('cpu'),
                            gt_ego_fut_trajs = ego_fut_trajs[None].to('cpu'),
                            gt_agent_boxes = gt_bbox,
                            gt_agent_feats = gt_attr_label.unsqueeze(0),
                            fut_valid_flag = fut_valid_flag # 当前帧是否涵盖6个轨迹
                        )
                    metric_dict.update(metric_dict_planner_stp3)
                    lane_results[0]['fut_valid_flag'] = fut_valid_flag
                else:
                    metric_dict.update({'fut_valid_flag': False})
                    lane_results[0]['fut_valid_flag'] = False
                lane_results[0]['ego_fut_preds'] = torch.nan_to_num(ego_fut_pred)
                lane_results[0]['ego_fut_cmd'] = data['ego_fut_cmd']

            else:
                metric_dict.update({'fut_valid_flag': False})
                lane_results[0]['ego_fut_preds'] = torch.zeros((6, 2), dtype=torch.float32).to(location.device)
                lane_results[0]['ego_fut_cmd'] = data['ego_fut_cmd']
                lane_results[0]['fut_valid_flag'] = fut_valid_flag if not self.qa_pretrain else False

        return bbox_results, generated_text, lane_results, metric_dict
    
    def simple_test(self, img_metas, **data):
        """Test function without augmentaiton."""
        data['img_feats'] = self.extract_feat(data['img'])
        bbox_list = [dict() for i in range(len(img_metas))]
        if data['img'].dim() == 4: # (6,3,640,640)
            data['img'] = data['img'].unsqueeze(0)
        bbox_pts, generated_text, lane_results, metric_dict = self.simple_test_pts(
            img_metas, **data)
        for result_dict, pts_bbox in zip(bbox_list, bbox_pts):
            result_dict['pts_bbox'] = pts_bbox
            result_dict['metric_results'] = metric_dict
            # print(result_dict['metric_results']['fut_valid_flag']) for debug
        bbox_list[0]['text_out'] = generated_text
        bbox_list[0]['pts_bbox'].update(lane_results[0])
       
        return bbox_list

       def norm_odo(self, odo_info_fut):
        """轨迹数据归一化函数
        
        将轨迹坐标数据从原始空间映射到[-1, 1]区间，用于扩散模型的训练。
        这种归一化有助于稳定扩散过程的数值计算。
        
        Args:
            odo_info_fut (torch.Tensor): 原始轨迹数据，形状为(..., 2)，最后一维为[x, y]坐标
            
        Returns:
            torch.Tensor: 归一化后的轨迹数据，取值范围为[-1, 1]
        """
        # 分离 x 和 y 坐标
        odo_info_fut_x = odo_info_fut[..., 0:1]  # 提取 x 坐标
        odo_info_fut_y = odo_info_fut[..., 1:2]  # 提取 y 坐标

        # 对 x 坐标进行归一化：(x + offset) / scale * 2 - 1
        # 这里先加偏移量，再除以缩放因子，最后映射到[-1, 1]
        odo_info_fut_x = 2*(odo_info_fut_x + self.noise_x_offset)/self.noise_x_scale -1 
        
        # 对 y 坐标进行同样的归一化处理
        odo_info_fut_y = 2*(odo_info_fut_y + self.noise_y_offset)/self.noise_y_scale -1 
        
        # 将归一化后的 x 和 y 坐标拼接返回
        return torch.cat([odo_info_fut_x, odo_info_fut_y], dim=-1)

    def denorm_odo(self, odo_info_fut):
        """轨迹数据反归一化函数
        
        将归一化的轨迹数据从[-1, 1]区间恢复到原始坐标空间。
        这是norm_odo函数的逆过程，用于将扩散模型的输出转换回真实坐标。
        
        Args:
            odo_info_fut (torch.Tensor): 归一化的轨迹数据，形状为(..., 2)，取值范围[-1, 1]
            
        Returns:
            torch.Tensor: 反归一化后的轨迹数据，在原始坐标空间中
        """
        # 分离归一化后的 x 和 y 坐标
        odo_info_fut_x = odo_info_fut[..., 0:1]  # 提取归一化的 x 坐标
        odo_info_fut_y = odo_info_fut[..., 1:2]  # 提取归一化的 y 坐标

        # 对 x 坐标进行反归一化：(x + 1) / 2 * scale - offset
        # 这是norm_odo的逆过程：先从[-1,1]映射到[0,1]，再乘缩放因子，最后减去偏移量
        odo_info_fut_x = (odo_info_fut_x + 1)/2 * self.noise_x_scale - self.noise_x_offset
        
        # 对 y 坐标进行同样的反归一化处理
        odo_info_fut_y = (odo_info_fut_y + 1)/2 * self.noise_y_scale - self.noise_y_offset
        
        # 将反归一化后的 x 和 y 坐标拼接返回
        return torch.cat([odo_info_fut_x, odo_info_fut_y], dim=-1)

    def compute_planner_metric_stp3(
        self,
        pred_ego_fut_trajs,
        gt_ego_fut_trajs,
        gt_agent_boxes,
        gt_agent_feats,
        fut_valid_flag
    ):
        """计算与STP3相同的单样本规划指标
        
        这个函数评估自车轨迹规划的性能，包括L2距离误差和碰撞检测。
        评估时间范围为1秒、2秒和3秒，用于衡量不同时间范围内的规划准确性。
        
        Args:
            pred_ego_fut_trajs (torch.Tensor): 预测的自车未来轨迹，形状为(B, T, 2)
            gt_ego_fut_trajs (torch.Tensor): 真实的自车未来轨迹，形状为(B, T, 2)
            gt_agent_boxes (torch.Tensor): 真实的智能体边界框
            gt_agent_feats (torch.Tensor): 真实的智能体特征
            fut_valid_flag (bool): 未来轨迹是否有效的标志
            
        Returns:
            dict: 包含各种规划指标的字典，包括L2话离、目标碰撞率、边界框碰撞率
        """
        # 初始化指标字典，包含1-3秒的L2距离和碰撞指标
        metric_dict = {
            'plan_L2_1s':0,      # 1秒内的L2距离误差
            'plan_L2_2s':0,      # 2秒内的L2距离误差
            'plan_L2_3s':0,      # 3秒内的L2距离误差
            'plan_obj_col_1s':0, # 1秒内的目标碰撞率
            'plan_obj_col_2s':0, # 2秒内的目标碰撞率
            'plan_obj_col_3s':0, # 3秒内的目标碰撞率
            'plan_obj_box_col_1s':0, # 1秒内的边界框碰撞率
            'plan_obj_box_col_2s':0, # 2秒内的边界框碰撞率
            'plan_obj_box_col_3s':0, # 3秒内的边界框碰撞率
        }
        # 记录未来轨迹有效性标志
        metric_dict['fut_valid_flag'] = fut_valid_flag
        
        future_second = 3  # 评估未来3秒的轨迹
        # 验证批处理大小为1，仅支持单样本评估
        assert pred_ego_fut_trajs.shape[0] == 1, 'only support bs=1'
        
        # 初始化规划指标计算器
        if self.planning_metric is None:
            self.planning_metric = PlanningMetric()
            
        # 从真实数据中获取分割标签和行人标签
        segmentation, pedestrian = self.planning_metric.get_label(
            gt_agent_boxes, gt_agent_feats)
        # 合并分割和行人标签作为占用区域
        occupancy = torch.logical_or(segmentation, pedestrian)

        # 逐时间步计算规划指标（每0.5秒为一个时间步）
        for i in range(future_second):
            # 检查轨迹有效性或轨迹长度是否为6个时间步
            if fut_valid_flag or pred_ego_fut_trajs.size(1)==6 :
                cur_time = (i+1)*2  # 当前时间步数（每秒对应2个时间步）
                
                # 计算L2距离误差
                traj_L2 = self.planning_metric.compute_L2(
                    pred_ego_fut_trajs[0, :cur_time].detach().to(gt_ego_fut_trajs.device),
                    gt_ego_fut_trajs[0, :cur_time]
                )
                
                # 评估碰撞情况，分别计算目标碰撞和边界框碰撞
                obj_coll, obj_box_coll = self.planning_metric.evaluate_coll(
                    pred_ego_fut_trajs[:, :cur_time].detach(),
                    gt_ego_fut_trajs[:, :cur_time],
                    occupancy)
                    
                # 存储指标并处理可能的NaN值
                metric_dict['plan_L2_{}s'.format(i+1)] = np.nan_to_num(traj_L2)
                metric_dict['plan_obj_col_{}s'.format(i+1)] = np.nan_to_num(obj_coll.mean().item())
                metric_dict['plan_obj_box_col_{}s'.format(i+1)] = np.nan_to_num(obj_box_coll.mean().item())
            else:
                # 如果轨迹无效，则设置所有指标为0
                metric_dict['plan_L2_{}s'.format(i+1)] = 0.0
                metric_dict['plan_obj_col_{}s'.format(i+1)] = 0.0
                metric_dict['plan_obj_box_col_{}s'.format(i+1)] = 0.0
            
        return metric_dict
    def assign_pred_to_gt_vip3d(
        self,
        bbox_result,
        gt_bbox,
        gt_label,
        match_dis_thresh=2.0
    ):
        """根据目标中心预测在LCF坐标系下将预测框分配给真实框
        
        这个函数使用匈牙利算法进行最优匹配，为每个真实目标找到最合适的预测目标。
        只考虑动态目标（车辆类），忽略静态目标如交通标志等。
        
        Args:
            bbox_result (dict): 预测结果字典
                'boxes_3d': (LiDARInstance3DBoxes) 3D边界框
                'scores_3d': (Tensor) 预测置信度分数，形状为[num_pred_bbox]
                'labels_3d': (Tensor) 预测类别标签，形状为[num_pred_bbox]
                'trajs_3d': (Tensor) 预浌轨迹，形状为[fut_ts*2]
            gt_bbox (LiDARInstance3DBoxes): 真实的3D边界框
            gt_label (Tensor): 真实类别标签，形状为[num_gt_bbox]
            match_dis_thresh (float): 匹配距离阈值，用于判定正样本的最大距离

        Returns:
            matched_bbox_result (torch.Tensor): 每个真实目标对应的预测索引，形状为[num_gt_bbox]
                                               -1表示未分配到匹配的预测目标
        """
        # 定义动态目标类别列表（车辆类目标）
        dynamic_list = [0,1,3,4,6,7,8]  # 包括车辆、卡车、自行车、行人等
        
        # 初始化匹配结果，-1表示未分配
        matched_bbox_result = torch.ones(
            (len(gt_bbox)), dtype=torch.long) * -1
            
        # 提取真实目标和预测目标的中心点坐标（只考虑x,y）
        gt_centers = gt_bbox.center[:, :2]
        pred_centers = bbox_result['boxes_3d'].center[:, :2]
        
        # 计算每个预测目标与每个真实目标之间的欧几里得距离
        dist = torch.linalg.norm(pred_centers[:, None, :] - gt_centers[None, :, :], dim=-1)
        
        # 标记静态目标，将其距离设为很大的值以避免匹配
        pred_not_dyn = [label not in dynamic_list for label in bbox_result['labels_3d']]
        gt_not_dyn = [label not in dynamic_list for label in gt_label]
        
        # 将静态目标的距离设为无穷大，避免被选中
        dist[pred_not_dyn] = 1e6  # 预测中的静态目标
        dist[:, gt_not_dyn] = 1e6  # 真实中的静态目标
        
        # 将超出阈值的距离设为无穷大
        dist[dist > match_dis_thresh] = 1e6

        # 使用匈牙利算法进行最优分配，返回预测和真实目标的匹配对
        r_list, c_list = linear_sum_assignment(dist)

        # 遵循距离阈值约束，只保留满足距离要求的匹配
        for i in range(len(r_list)):
            if dist[r_list[i], c_list[i]] <= match_dis_thresh:
                matched_bbox_result[c_list[i]] = r_list[i]

        return matched_bbox_result
    
    def compute_motion_metric_vip3d(
        self,
        gt_bbox,
        gt_label,
        gt_attr_label,
        pred_bbox,
        matched_bbox_result,
        mapped_class_names,
        match_dis_thresh=2.0,
    ):
        """计算单个样本的EPA（Estimated Position Accuracy）指标
        
        EPA指标用于评估运动目标的轨迹预测准确性，包括平均位移误差（ADE）、
        最终位移误差（FDE）和遗漏率（MR）等关键指标。
        
        Args:
            gt_bbox (LiDARInstance3DBoxes): 真实的3D边界框
            gt_label (Tensor): 真实类别标签，形状为[num_gt_bbox]
            gt_attr_label (Tensor): 真实属性标签，包含轨迹和掩码信息
            pred_bbox (dict): 预测结果字典
                'boxes_3d': (LiDARInstance3DBoxes) 3D边界框
                'scores_3d': (Tensor) 预测置信度分数
                'labels_3d': (Tensor) 预测类别标签
                'trajs_3d': (Tensor) 预浌轨迹
            matched_bbox_result (torch.Tensor): 每个真实目标对应的预测索引
            mapped_class_names (list): 类别名称映射列表
            match_dis_thresh (float): 匹配距离阈值，用于判定正样本

        Returns:
            dict: 各个关注类别的EPA指标字典
        """
        # 定义运动目标类别名称（主要关注车辆和行人）
        motion_cls_names = ['car', 'pedestrian']
        
        # 定义运动指标名称
        motion_metric_names = ['gt', 'cnt_ade', 'cnt_fde', 'hit',
                               'fp', 'ADE', 'FDE', 'MR']
        # gt: 真实目标数量
        # cnt_ade: 参与ADE计算的目标数量
        # cnt_fde: 参与FDE计算的目标数量
        # hit: 命中目标数量（FDE在阈值内）
        # fp: 误检目标数量
        # ADE: 平均位移误差
        # FDE: 最终位移误差
        # MR: 遗漏率
        
        # 初始化指标字典
        metric_dict = {}
        for met in motion_metric_names:
            for cls in motion_cls_names:
                metric_dict[met+'_'+cls] = 0.0

        # 定义车辆类别列表（将多种车辆类型统一为车辆）
        veh_list = [0,1,2]  # car, van, truck
        
        # 定义需要忽略的类别（静态目标）
        ignore_list = ['traffic_sign', 'traffic_cone',
                       'traffic_light', 'others', 'bicycle']

        # 遍历所有预测目标，统计误检（FP）
        for i in range(pred_bbox['labels_3d'].shape[0]):
            # 将多种车辆类型统一为车辆（类别0）
            pred_bbox['labels_3d'][i] = 0 if pred_bbox['labels_3d'][i] in veh_list else pred_bbox['labels_3d'][i]
            box_name = mapped_class_names[pred_bbox['labels_3d'][i]]
            
            # 跳过需要忽略的类别
            if box_name in ignore_list:
                continue
                
            # 如果预测目标未被分配给任何真实目标，则计为误检
            if i not in matched_bbox_result:
                metric_dict['fp_'+box_name] += 1

        # 遍历所有真实目标，计算运动指标
        for i in range(gt_label.shape[0]):
            # 将多种车辆类型统一为车辆（类别0）
            gt_label[i] = 0 if gt_label[i] in veh_list else gt_label[i]
            box_name = mapped_class_names[gt_label[i]]
            
            # 跳过需要忽略的类别
            if box_name in ignore_list:
                continue
                
            # 提取未来轨迹的有效性掩码（后半部分为时间掩码）
            gt_fut_masks = gt_attr_label[i][self.fut_ts*2:self.fut_ts*3]
            # 计算有效时间步数量
            num_valid_ts = sum(gt_fut_masks==1)
            
            # 如果所有时间步都有效，则计入真实目标数量
            if num_valid_ts == self.fut_ts:
                metric_dict['gt_'+box_name] += 1
                
            # 如果该真实目标有匹配的预测目标且有效时间步大于0
            if matched_bbox_result[i] >= 0 and num_valid_ts > 0:
                # 计入ADE计算数量
                metric_dict['cnt_ade_'+box_name] += 1
                
                # 获取匹配的预测目标索引
                m_pred_idx = matched_bbox_result[i]
                
                # 提取并处理真实轨迹数据
                gt_fut_trajs = gt_attr_label[i][:self.fut_ts*2].reshape(-1, 2)
                gt_fut_trajs = gt_fut_trajs[:num_valid_ts]  # 只保留有效部分
                
                # 设置未来模式数量并提取预浌轨迹
                self.fut_mode = 6
                pred_fut_trajs = pred_bbox['trajs_3d'][m_pred_idx].reshape(self.fut_mode, self.fut_ts, 2)
                
                # 选择最佳模式（最高置信度的模式）
                best_mode_idxs = torch.argmax(pred_bbox['trajs_cls'][m_pred_idx] , dim=-1).tolist()
                pred_fut_trajs = pred_fut_trajs[best_mode_idxs]
                pred_fut_trajs = pred_fut_trajs[:num_valid_ts]  # 只保留有效部分
                
                # 将相对轨迹转换为累积位置（绝对坐标）
                gt_fut_trajs = gt_fut_trajs.cumsum(dim=-2)
                pred_fut_trajs = pred_fut_trajs.cumsum(dim=-2)
                
                # 加上初始位置，得到绝对坐标
                gt_fut_trajs = gt_fut_trajs + gt_bbox[i].center[0, :2]
                pred_fut_trajs = pred_fut_trajs + pred_bbox['boxes_3d'][int(m_pred_idx)].center[0, :2]

                # 计算预测和真实轨迹之间的欧几里得距离
                dist = torch.linalg.norm(gt_fut_trajs[None, :, :] - pred_fut_trajs[None, :, :], dim=-1)
                
                # 计算平均位移误差（ADE）
                ade = dist.sum(-1) / num_valid_ts
                ade = ade.min()  # 取最小值（最优模式）

                # 累加ADE指标
                metric_dict['ADE_'+box_name] += ade
                
                # 如果所有时间步都有效，计算最终位移误差（FDE）
                if num_valid_ts == self.fut_ts:
                    fde = dist[:, -1].min()  # 最后一个时间步的最小距离
                    metric_dict['cnt_fde_'+box_name] += 1  # FDE计算数量
                    metric_dict['FDE_'+box_name] += fde    # 累加FDE指标
                    
                    # 判定是否命中（FDE在阈值内）
                    if fde <= match_dis_thresh:
                        metric_dict['hit_'+box_name] += 1   # 命中数量
                    else:
                        metric_dict['MR_'+box_name] += 1    # 遗漏数量

        return metric_dict

    def future_states_predict(self, batch_size, sample, hidden_states, current_states):
        """预测未来状态函数（VAE模式）
        
        这个函数用于VAE模式下的未来状态预测，通过潜在空间采样和预测模型生成未来状态。
        结合当前状态和未来预测，为后续的轨迹生成提供状态特征。
        
        Args:
            batch_size (int): 批处理大小
            sample (torch.Tensor): 从潜在空间采样的结果，形状为(B, latent_dim)
            hidden_states (torch.Tensor): 隐藏状态，形状为(1, 4, 4096)
            current_states (torch.Tensor): 当前状态，形状为(B, 1, 4096)
            
        Returns:
            tuple: 包含组合状态和未来状态的元组
                states_hs: 组合后的状态特征，形状为(fut_ts, B, 1, feature_dim)
                future_states_hs: 未来状态特征，形状为(fut_ts, B, 1, 4096)
        """
        # 将采样结果扩展到所有未来时间步
        future_prediction_input = sample.unsqueeze(0).expand(self.fut_ts, -1, -1, -1)
        # 重新整形为适合预测模型的输入格式
        future_prediction_input = future_prediction_input.reshape(self.fut_ts, -1, self.latent_dim)

        # 调整隐藏状态的维度顺序
        hidden_states = hidden_states.permute(1,0,2) # (4, 1, 4096) -> (1, 4, 4096)
        # 重新整形隐藏状态以匹配层维度
        hidden_state = hidden_states.reshape(self.layer_dim, -1, int(4096/4)) # (4, 4, 1024)
        
        # 使用预测模型生成未来状态
        future_states = self.predict_model(future_prediction_input, hidden_state)

        # 将当前状态复制到所有未来时间步
        current_states_hs = current_states.unsqueeze(0).repeat(6, 1, 1, 1)
        # 重新整形未来状态
        future_states_hs = future_states.reshape(self.fut_ts, batch_size, -1, future_states.shape[2])

        # 根据配置决定是否组合当前和未来状态
        if self.with_cur:
            # 将当前状态和未来状态连接起来
            states_hs = torch.cat((current_states_hs, future_states_hs), dim=-1)
        else:
            # 只使用未来状态
            states_hs = future_states_hs

        return states_hs, future_states_hs

    def loss_planning(self,
                      ego_fut_preds,
                      ego_fut_gt,
                      ego_fut_masks,
                      ego_fut_cmd,
                      lane_preds = None,
                      lane_score_preds = None,
                      agent_preds= None,
                      agent_fut_preds= None,
                      agent_score_preds= None,
                      agent_fut_cls_preds= None
                      ):
        """自车轨迹规划的损失函数
        
        计算自车轨迹规划的多种损失，包括回归损失、边界约束损失和碰撞检测损失。
        这些损失函数共同作用，确保生成的轨迹既准确又安全可行。
        
        Args:
            ego_fut_preds (Tensor): 预测的自车未来轨迹，形状为[B, ego_fut_mode, fut_ts, 2]
            ego_fut_gt (Tensor): 真实的自车未来轨迹，形状为[B, fut_ts, 2]
            ego_fut_masks (Tensor): 未来轨迹的有效性掩码，形状为[B, fut_ts]
            ego_fut_cmd (Tensor): 自车未来指令，形状为[B, ego_fut_mode]
            lane_preds (Tensor, optional): 道路线预测结果，形状为[B, num_vec, num_pts, 2]
            lane_score_preds (Tensor, optional): 道路线置信度分数，形状为[B, num_vec, 3]
            agent_preds (Tensor, optional): 智能体位置预测，形状为[B, num_agent, 2]
            agent_fut_preds (Tensor, optional): 智能体未来轨迹预测，形状为[B, num_agent, fut_mode, fut_ts, 2]
            agent_score_preds (Tensor, optional): 智能体置信度分数，形状为[B, num_agent, 10]
            agent_fut_cls_preds (Tensor, optional): 智能体未来轨迹分类分数，形状为[B, num_agent, fut_mode]
            
        Returns:
            dict: 包含各种规划损失的字典
                loss_plan_reg: 轨迹回归损失
                loss_plan_bound: 地图边界约束损失
                loss_plan_col: 碰撞检测约束损失
        """
        # 将真实轨迹扩展到所有模式，以匹配预测结果的形状
        ego_fut_gt = ego_fut_gt.unsqueeze(1).repeat(1, self.ego_fut_mode, 1, 1)
        
        # 计算加权损失的权重矩阵，结合指令和有效性掩码
        loss_plan_l1_weight = ego_fut_cmd[..., None, None] * ego_fut_masks[:, None, :, None]
        # 将权重扩展到x,y两个坐标维度
        loss_plan_l1_weight = loss_plan_l1_weight.repeat(1, 1, 1, 2)

        # 计算轨迹回归损失（L1损失）
        loss_plan_l1 = self.loss_plan_reg(
            ego_fut_preds,
            ego_fut_gt,
            loss_plan_l1_weight
        )

        # 如果提供了道路线信息，计算边界约束损失
        if lane_preds is not None and lane_score_preds is not None:
            loss_plan_bound = self.loss_plan_bound(
                ego_fut_preds[ego_fut_cmd==1],  # 只对激活的模式计算损失
                lane_preds,
                lane_score_preds,
                weight=ego_fut_masks,
                denormalize=False,
            )
            
        # 如果启用了碰撞检测，计算碰撞损失
        if self.use_col_loss:
            loss_plan_col = self.loss_plan_col(
                ego_fut_preds[ego_fut_cmd==1],  # 只对激活的模式计算损失
                agent_preds,
                agent_fut_preds,
                agent_score_preds,
                agent_fut_cls_preds,
                weight=ego_fut_masks[:, :, None].repeat(1, 1, 2)
            )

        # 组装损失字典
        loss_plan_dict = dict()
        # 添加回归损失，并处理可能的NaN值
        loss_plan_dict['loss_plan_reg'] = torch.nan_to_num(loss_plan_l1)
        
        # 添加边界约束损失（如果有）
        if lane_preds is not None and lane_score_preds is not None:
            loss_plan_dict['loss_plan_bound'] = torch.nan_to_num(loss_plan_bound)
            
        # 添加碰撞检测损失（如果启用）
        if self.use_col_loss:
            loss_plan_dict['loss_plan_col'] = torch.nan_to_num(loss_plan_col)
            
        return loss_plan_dict
    
    def get_future_labels(self, gt_labels_3d, gt_attr_labels, ego_fut_trajs, device):
        """获取未来标签函数
        
        处理真实的3D标签和属性标签，为碰撞检测生成未来轨迹标签。
        这个函数将真实目标的未来轨迹与自车轨迹结合，形成完整的场景轨迹数据。
        主要用于碰撞检测损失计算中的真值准备。
        
        Args:
            gt_labels_3d (list): 每个批次的真实3D标签列表，包含目标类别信息
            gt_attr_labels (list): 每个批次的真实属性标签列表，包含轨迹和掩码信息
            ego_fut_trajs (torch.Tensor): 自车未来轨迹数据，形状为(B, modes, timesteps, 2)
            device (torch.device): 计算设备（CPU或GPU）
            
        Returns:
            torch.Tensor: 重塑后的轨迹数据，形状为(batch_size, total_agents, trajectory_dim)
                         包含所有智能体（其他车辆+自车）的未来轨迹信息
        """
        # 配置参数
        agent_dim = 300  # 智能体维度，表示最大支持的智能体数量
        veh_list = [0, 1, 2]  # 车辆类别列表：car, van, truck
        
        # 类别名称映射表，用于将数字标签转换为语义标签
        mapped_class_names = [
            'car','van','truck','bicycle','traffic_sign','traffic_cone','traffic_light','pedestrian','others'
        ]
        
        ignore_list = []  # 需要忽略的类别列表（当前为空，处理所有类别）
        batch_size = len(gt_labels_3d)  # 获取批处理大小
        gt_fut_trajs_bz_list = []  # 存储每个批次处理后的轨迹数据

        # 遍历批次中的每个样本
        for bz in range(batch_size):
            gt_fut_trajs_list = []  # 当前批次的轨迹列表
            gt_label = gt_labels_3d[bz]  # 当前批次的3D标签
            gt_attr_label = gt_attr_labels[bz]  # 当前批次的属性标签
            
            # 遍历当前批次中的每个目标
            for i in range(gt_label.shape[0]):
                # 将多种车辆类型统一为车辆类别（标签0）
                gt_label[i] = 0 if gt_label[i] in veh_list else gt_label[i]
                box_name = mapped_class_names[gt_label[i]]  # 获取类别名称
                
                # 跳过需要忽略的类别
                if box_name in ignore_list:
                    continue
                    
                # 提取未来轨迹的有效性掩码
                # gt_attr_label结构：[fut_ts*2个位移值, fut_ts个掩码值, ...]
                gt_fut_masks = gt_attr_label[i][self.fut_ts * 2:self.fut_ts * 3]
                num_valid_ts = sum(gt_fut_masks == 1)  # 计算有效时间步数量
                
                # 提取未来轨迹数据（前fut_ts*2个值为x,y位移）
                gt_fut_traj = gt_attr_label[i][:self.fut_ts * 2].reshape(-1, 2)
                gt_fut_traj = gt_fut_traj[:num_valid_ts]  # 只保留有效的时间步
                
                # 处理轨迹长度不足的情况
                if gt_fut_traj.shape[0] == 0:
                    # 如果没有有效轨迹，创建全零轨迹
                    gt_fut_traj = torch.zeros([self.fut_ts - gt_fut_traj.shape[0], 2], device=device)
                    
                if gt_fut_traj.shape[0] < self.fut_ts:
                    # 如果轨迹长度不足，用零向量填充到指定长度
                    gt_fut_traj = torch.cat(
                        (gt_fut_traj, torch.zeros([self.fut_ts - gt_fut_traj.shape[0], 2], device=device)), 0)
                        
                # 将处理后的轨迹添加到列表中
                gt_fut_trajs_list.append(gt_fut_traj)

            # 处理当前批次的轨迹数据
            if len(gt_fut_trajs_list) != 0 & len(gt_fut_trajs_list) < agent_dim:
                # 如果有轨迹但数量不足agent_dim，进行填充
                gt_fut_trajs = torch.cat(
                    (torch.stack(gt_fut_trajs_list),  # 堆叠现有轨迹
                     torch.zeros([agent_dim - len(gt_fut_trajs_list), self.fut_ts, 2], device=device)),  # 零填充
                    0)
            else:
                # 如果没有轨迹或数量超限，创建全零张量
                gt_fut_trajs = torch.zeros([agent_dim, self.fut_ts, 2], device=device)

            # 将当前批次的轨迹数据添加到批次列表中
            gt_fut_trajs_bz_list.append(gt_fut_trajs)

        # 组合所有智能体轨迹（其他车辆 + 自车）
        if len(gt_fut_trajs_bz_list) != 0:
            # 将其他车辆轨迹重复6次（对应6种模式）并与自车轨迹拼接
            gt_trajs = torch.cat((torch.stack(gt_fut_trajs_bz_list).repeat(1, 6, 1, 1), ego_fut_trajs), dim=1)
        else:
            # 如果没有其他车辆，只使用自车轨迹
            gt_trajs = ego_fut_trajs

        # 重塑为最终输出格式：(batch_size, total_agents, trajectory_flatten_dim)
        return gt_trajs.reshape(batch_size, gt_trajs.shape[1], -1)

    def distribution_forward(self, present_features, future_distribution_inputs=None, noise=None):
        """分布前向传播函数（VAE模式）
        
        这是VAE模型的核心分布计算函数，用于计算当前和未来状态的概率分布。
        通过重参数化技巧从分布中采样，为轨迹生成提供随机性和多样性。
        
        Args:
            present_features (torch.Tensor): 当前状态特征，形状为(B, C, feature_dim)
            future_distribution_inputs (torch.Tensor, optional): 未来分布输入，包含当前特征和真实轨迹
            noise (torch.Tensor, optional): 外部提供的噪声，用于重参数化
            
        Returns:
            tuple: 包含采样结果和分布参数的元组
                sample: 从分布中采样的结果，形状为(B, latent_dim, C)
                output_distribution: 包含各种分布参数的字典
        """
        # 获取批处理大小和通道数
        b = present_features.shape[0]
        c = present_features.shape[1]
        
        # 计算当前状态的分布参数（均值和对数标准差）
        present_mu, present_log_sigma = self.present_distribution(present_features)

        # 初始化未来分布参数
        future_mu, future_log_sigma = None, None
        
        # 如果提供了未来分布输入，计算未来状态的分布参数
        if future_distribution_inputs is not None:
            # 将当前特征和未来输入连接
            future_features = torch.cat([present_features, future_distribution_inputs], dim=2)
            future_mu, future_log_sigma = self.future_distribution(future_features)

        # 生成或使用提供的噪声
        if noise is None:
            if self.training:
                noise = torch.randn_like(present_mu)  # 训练时生成随机噪声
            else:
                noise = torch.randn_like(present_mu)  # 推理时也生成随机噪声
                
        # 根据训练状态选择使用哪个分布参数
        if self.training:
            # 训练时使用未来分布（有监督）
            mu = future_mu
            sigma = torch.exp(future_log_sigma)
        else:
            # 推理时使用当前分布（无监督）
            mu = present_mu
            sigma = torch.exp(present_log_sigma)
            
        # 重参数化技巧：sample = μ + σ * ε
        sample = mu + sigma * noise

        # 调整采样结果的维度并扩展
        sample = sample.permute(0, 2, 1).expand(b, self.latent_dim, c)

        # 组装输出分布参数字典
        output_distribution = {
            'present_mu': present_mu,           # 当前状态均值
            'present_log_sigma': present_log_sigma,  # 当前状态对数标准差
            'future_mu': future_mu,             # 未来状态均值
            'future_log_sigma': future_log_sigma,    # 未来状态对数标准差
        }

        return sample, output_distribution
