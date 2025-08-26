# ------------------------------------------------------------------------
# 版权所有 (c) 2022 megvii-model. 保留所有权利。
# ------------------------------------------------------------------------
# 修改自 DETR3D (https://github.com/WangYueFt/detr3d)
# 版权所有 (c) 2021 Wang, Yue
# ------------------------------------------------------------------------
# 修改自 mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# 版权所有 (c) OpenMMLab. 保留所有权利。
# ------------------------------------------------------------------------
#  修改者：Shihao Wang
# ------------------------------------------------------------------------
# 修改自 OmniDrive(https://github.com/NVlabs/OmniDrive)
# 版权所有 (c) 小米公司. 保留所有权利。
# ------------------------------------------------------------------------

# 基础深度学习库导入
import torch
import torch.nn as nn
from mmcv.models.bricks import Linear  # 线性层模块
from mmcv.models.utils import bias_init_with_prob  # 偏置初始化工具

# MMCV核心工具导入
from mmcv.utils import force_fp32  # 强制FP32精度装饰器
from mmcv.core import build_assigner, build_sampler  # 目标分配器和采样器构建
from mmcv.core.utils.dist_utils import reduce_mean  # 分布式训练均值约简
from mmcv.core.utils.misc import multi_apply  # 多重应用工具

# 模型构建相关导入
from mmcv.models.utils import build_transformer,xavier_init  # Transformer构建器和Xavier初始化
from mmcv.models import HEADS, build_loss  # 检测头注册器和损失函数构建器
from mmcv.models.dense_heads.anchor_free_head import AnchorFreeHead  # 无锚框检测头基类
from mmcv.models.utils.transformer import inverse_sigmoid  # 反sigmoid函数

# 边界框处理相关导入
from mmcv.core.bbox import build_bbox_coder  # 边界框编码器构建
from mmcv.core.bbox.util import normalize_bbox  # 边界框归一化
from mmcv.models.utils import NormedLinear  # 标准化线性层

# 位置编码和空间变换相关导入
from mmcv.models.utils.positional_encoding import pos2posemb3d, pos2posemb1d, nerf_positional_encoding  # 位置编码函数
from mmcv.utils.misc import MLN, topk_gather, transform_reference_points, memory_refresh, SELayer_Linear  # 辅助工具函数
from mmcv.ops.iou3d_det import nms_gpu  # GPU加速的3D NMS
from mmcv.core import xywhr2xyxyr  # 边界框格式转换
import os  # 操作系统接口
from mmcv.models.utils.functional import ts2tsemb1d  # 时间序列到嵌入转换

# Transformer相关导入
from mmcv.models.bricks.transformer import build_transformer_layer_sequence,build_positional_encoding  # Transformer层构建
import numpy as np  # 数值计算库
from torchvision.transforms.functional import rotate  # 图像旋转变换
import torch.nn.functional as F  # PyTorch函数式接口
from mmcv.utils import TORCH_VERSION, digit_version  # 版本工具
import copy  # 深拷贝工具
from mmcv.models.utils import build_transformer,xavier_init  # 重复导入（可能用于不同模块）

def _get_clones(module, N):
    """
    创建N个模块的深拷贝副本
    
    Args:
        module (nn.Module): 要复制的PyTorch模块
        N (int): 复制的数量
        
    Returns:
        nn.ModuleList: 包含N个模块副本的模块列表
    """
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])
            
@HEADS.register_module()
class OrionHead(AnchorFreeHead):
    """
    实现ORION系统中的Transformer检测头，基于QT-Former的自动驾驶检测头
    
    这是ORION端到端自动驾驶系统的核心组件，集成了时空推理能力。
    ORION（Omni-dimensional Reasoning for Intelligent Operations in Navigational systems）
    是一个全方位推理的智能导航系统，结合视觉语言模型进行自动驾驶决策。
    
    主要功能：
    1. 3D目标检测和分类 - 检测道路上的车辆、行人、交通标志等
    2. 时序建模和记忆管理 - 利用QT-Former聚合历史时序信息  
    3. 运动轨迹预测 - 预测动态物体的未来轨迹
    4. 交通灯状态识别 - 识别交通灯的红绿黄状态
    5. 视觉语言推理集成 - 结合大语言模型进行场景理解
    
    架构特点：
    - 基于DETR的端到端检测框架
    - 集成QT-Former进行时序建模
    - 支持去噪训练(Denoising Training)
    - 多模态轨迹预测
    - 场景记忆机制
    
    参考论文: 
    "End-to-End Object Detection with Transformers" <https://arxiv.org/pdf/2005.12872>
    
    Args:
        num_classes (int): 类别数量，不包括背景类
        in_channels (int): 输入特征图的通道数，默认256
        out_dims (int): 输出维度，用于视觉语言模型集成，默认4096
        embed_dims (int): 嵌入维度，默认256
        num_query (int): Transformer中的查询数量，默认100
        num_reg_fcs (int): 回归头中全连接层的数量，默认2
        memory_len (int): 记忆库长度，用于时序建模，默认1024
        topk_proposals (int): 保留的top-k提议数量，默认256
        num_propagated (int): 从历史帧传播的查询数量，默认256  
        num_extra (int): 额外查询数量，用于视觉语言推理，默认256
        n_control (int): 控制点数量，用于位置编码，默认11
        can_bus_len (int): CAN总线数据长度，默认2
        with_mask (bool): 是否使用注意力掩码，默认False
        with_dn (bool): 是否使用去噪训练，默认True
        with_ego_pos (bool): 是否使用自车位置信息，默认True
        match_with_velo (bool): 匹配时是否考虑速度，默认True
        match_costs: 匹配代价权重
        transformer: Transformer配置
        use_memory (bool): 是否使用场景记忆，默认False
        num_memory (int): 场景记忆查询数量，默认16
        scence_memory_len (int): 场景记忆长度，默认256
        memory_decoder_transformer: 记忆解码器配置
        use_col_loss (bool): 是否使用碰撞损失（轨迹预测），默认False
        motion_transformer_decoder: 运动解码器配置
        with_ego_pose (bool): 是否包含自车姿态，默认True
        sync_cls_avg_factor (bool): 是否同步分类平均因子，默认False
        code_weights: 编码权重
        bbox_coder: 边界框编码器
        loss_cls: 分类损失配置
        loss_traffic: 交通状态损失配置  
        loss_bbox: 回归损失配置
        loss_iou: IoU损失配置
        train_cfg: 训练配置
        test_cfg: 测试配置
        scalar (int): 去噪训练中的标量因子，默认5
        noise_scale (float): 噪声尺度，默认0.4
        noise_trans (float): 噪声平移，默认0.0
        dn_weight (float): 去噪权重，默认1.0
        split (float): 分割阈值，默认0.5
        init_cfg: 初始化配置
        normedlinear (bool): 是否使用标准化线性层，默认False
        class_agnostic_nms (bool): 是否使用类别无关NMS，默认False
        score_threshold (float): 分数阈值，默认0.0
        canbus_dropout (float): CAN总线dropout率，默认0.0
        fut_mode (int): 未来轨迹模态数量，默认6
        fut_ts (int): 未来时间步数，默认6
        use_pe (bool): 是否使用位置编码，默认False
        motion_det_score: 运动检测分数阈值
        valid_fut_ts (int): 有效未来时间步数，默认6
        loss_traj: 轨迹损失配置
        loss_traj_cls: 轨迹分类损失配置
        pred_traffic_light_state (bool): 是否预测交通灯状态，默认False
        state_velo_threshold (float): 状态速度阈值，默认0.5
        **kwargs: 其他参数
    """
    _version = 2  # 版本号，用于兼容性检查

    def __init__(self,
                 num_classes,  # 类别数量，不包括背景类
                 in_channels=256,  # 输入特征图的通道数，默认256
                 out_dims=4096,  # 输出维度，用于视觉语言模型集成，默认4096
                 embed_dims=256,  # 嵌入维度，默认256
                 num_query=100,  # Transformer中的查询数量，默认100
                 num_reg_fcs=2,  # 回归头中全连接层的数量，默认2
                 memory_len=1024,  # 记忆库长度，用于时序建模，默认1024
                 topk_proposals=256,  # 保留的top-k提议数量，默认256
                 num_propagated=256,  # 从历史帧传播的查询数量，默认256
                 num_extra=256,  # 额外查询数量，用于视觉语言推理，默认256
                 n_control=11,  # 控制点数量，用于位置编码，默认11
                 can_bus_len=2,  # CAN总线数据长度，默认2
                 with_mask=False,  # 是否使用注意力掩码，默认False
                 with_dn=True,  # 是否使用去噪训练，默认True
                 with_ego_pos=True,  # 是否使用自车位置信息，默认True
                 match_with_velo=True,  # 匹配时是否考虑速度，默认True
                 match_costs=None,  # 匹配代价权重
                 transformer=None,  # Transformer配置
                 use_memory = False,  # 是否使用场景记忆，默认False
                 num_memory = 16,  # 场景记忆查询数量，默认16
                 scence_memory_len=256,  # 场景记忆长度，默认256
                 memory_decoder_transformer = dict(  # 记忆解码器配置
                    type='CustomTransformerDecoder',
                    num_layers=1,
                    return_intermediate=False,
                    transformerlayers=dict(
                        type='BaseTransformerLayer',
                        attn_cfgs=[
                            dict(
                                type='MultiheadAttention',
                                embed_dims=256,
                                num_heads=8,
                                dropout=0.1),
                        ],
                    feedforward_channels=512,
                    ffn_dropout=0.1,
                    operation_order=('cross_attn', 'norm', 'ffn', 'norm'))),
                 use_col_loss = False,  # 是否使用碰撞损失（轨迹预测），默认False
                 motion_transformer_decoder=dict(  # 运动解码器配置
                    type='CustomTransformerDecoder',
                    num_layers=1,
                    return_intermediate=False,
                    transformerlayers=dict(
                        type='BaseTransformerLayer',
                        attn_cfgs=[
                            dict(
                                type='MultiheadAttention',
                                embed_dims=256,
                                num_heads=8,
                                dropout=0.0),
                        ],
                        feedforward_channels=512,
                        ffn_dropout=0.0,
                        operation_order=('cross_attn', 'norm', 'ffn', 'norm'))),
                 with_ego_pose = True,  # 是否包含自车姿态，默认True（与之前的ego pose对齐）
                 sync_cls_avg_factor=False,  # 是否同步分类平均因子，默认False
                 code_weights=None,  # 编码权重
                 bbox_coder=None,  # 边界框编码器
                 loss_cls=dict(  # 分类损失配置
                     type='CrossEntropyLoss',
                     bg_cls_weight=0.1,
                     use_sigmoid=False,
                     loss_weight=1.0,
                     class_weight=1.0),
                 loss_traffic=dict(  # 交通状态损失配置
                     type='CrossEntropyLoss',
                     bg_cls_weight=0.1,
                     use_sigmoid=False,
                     loss_weight=1.0,
                     class_weight=1.0),
                 loss_bbox=dict(type='L1Loss', loss_weight=5.0),  # 回归损失配置
                 loss_iou=dict(type='GIoULoss', loss_weight=2.0),  # IoU损失配置
                 train_cfg=dict(  # 训练配置
                     assigner=dict(
                         type='HungarianAssigner3D',
                         cls_cost=dict(type='ClassificationCost', weight=1.),
                         reg_cost=dict(type='BBoxL1Cost', weight=5.0),
                         iou_cost=dict(
                             type='IoUCost', iou_mode='giou', weight=2.0)),),
                 test_cfg=dict(max_per_img=100),  # 测试配置
                 scalar = 5,  # 去噪训练中的标量因子，默认5
                 noise_scale = 0.4,  # 噪声尺度，默认0.4
                 noise_trans = 0.0,  # 噪声平移，默认0.0
                 dn_weight = 1.0,  # 去噪权重，默认1.0
                 split = 0.5,  # 分割阈值，默认0.5
                 init_cfg=None,  # 初始化配置
                 normedlinear=False,  # 是否使用标准化线性层，默认False
                 class_agnostic_nms=False,  # 是否使用类别无关NMS，默认False
                 score_threshold=0.,  # 分数阈值，默认0.0
                 canbus_dropout=0.0,  # CAN总线dropout率，默认0.0
                 fut_mode=6,  # 未来轨迹模态数量，默认6
                 fut_ts = 6,  # 未来时间步数，默认6
                 use_pe=False,  # 是否使用位置编码，默认False
                 motion_det_score=None,  # 运动检测分数阈值
                 valid_fut_ts=6,  # 有效未来时间步数，默认6
                 loss_traj=dict(type='L1Loss', loss_weight=0.25),  # 轨迹损失配置
                 loss_traj_cls=dict(  # 轨迹分类损失配置
                     type='FocalLoss',
                     use_sigmoid=True,
                     gamma=2.0,
                     alpha=0.25,
                     loss_weight=0.8),
                 pred_traffic_light_state=False,  # 是否预测交通灯状态，默认False
                 state_velo_threshold=0.5,  # 状态速度阈值，默认0.5
                 **kwargs):  # 其他参数
        # 注意：这里使用`AnchorFreeHead`而不是`TransformerHead`，
        # 因为调用`AnchorFreeHead`的初始化会带来不便。
        
        # 设置编码尺寸（默认10维：x,y,z,w,l,h,yaw,vx,vy,vz）
        if 'code_size' in kwargs:
            self.code_size = kwargs['code_size']
        else:
            self.code_size = 10
            
        # 设置编码权重（用于损失计算时的加权）
        if code_weights is not None:
            self.code_weights = code_weights
        else:
            # 默认权重：位置和尺寸权重为1.0，速度权重为0.2
            self.code_weights = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2]

        # 截取到实际编码尺寸的权重
        self.code_weights = self.code_weights[:self.code_size]

        # 设置匹配代价权重（用于目标分配时的代价计算）
        if match_costs is not None:
            self.match_costs = match_costs
        else:
            self.match_costs = self.code_weights
            
        # 设置基本参数
        self.with_ego_pose = with_ego_pose  # 是否使用自车姿态
        self.bg_cls_weight = 0  # 背景类权重
        self.sync_cls_avg_factor = sync_cls_avg_factor  # 是否同步分类平均因子
        
        # 处理分类损失的类别权重
        class_weight = loss_cls.get('class_weight', None)
        # 处理分类损失的类别权重
        class_weight = loss_cls.get('class_weight', None)
        if class_weight is not None and (self.__class__ is OrionHead):
            assert isinstance(class_weight, float), 'Expected ' \
                'class_weight to have type float. Found ' \
                f'{type(class_weight)}.'
            # 注意：遵循Detr官方实现，bg_cls_weight表示无目标类的相对分类权重
            bg_cls_weight = loss_cls.get('bg_cls_weight', class_weight)
            assert isinstance(bg_cls_weight, float), 'Expected ' \
                'bg_cls_weight to have type float. Found ' \
                f'{type(bg_cls_weight)}.'
            # 为所有类别（包括背景类）设置权重
            class_weight = torch.ones(num_classes + 1) * class_weight
            # 将背景类设置为最后一个索引
            class_weight[num_classes] = bg_cls_weight
            loss_cls.update({'class_weight': class_weight})
            if 'bg_cls_weight' in loss_cls:
                loss_cls.pop('bg_cls_weight')
            self.bg_cls_weight = bg_cls_weight

        # 初始化目标分配器和采样器
        if train_cfg:
            assert 'assigner' in train_cfg, 'assigner should be provided '\
                'when train_cfg is set.'
            assigner = train_cfg['assigner']

            self.assigner = build_assigner(assigner)
            # DETR使用伪采样（sampling=False），所以使用PseudoSampler
            sampler_cfg = dict(type='PseudoSampler')
            self.sampler = build_sampler(sampler_cfg, context=self)

        # 存储基本配置参数
        self.output_dims = out_dims  # 输出维度，用于视觉语言模型集成
        self.n_control = n_control  # 控制点数量，用于位置编码
        self.num_query = num_query  # 查询数量
        self.num_classes = num_classes  # 类别数量
        self.in_channels = in_channels  # 输入通道数
        
        # 记忆和时序相关参数
        self.memory_len = memory_len  # 记忆库长度
        self.topk_proposals = topk_proposals  # 保留的top-k提议数量
        self.num_propagated = num_propagated  # 从历史帧传播的查询数量
        self.num_extra = num_extra  # 额外查询数量（用于视觉语言推理）
        
        # 训练策略相关参数
        self.with_dn = with_dn  # 是否使用去噪训练
        self.with_ego_pos = with_ego_pos  # 是否使用自车位置
        self.match_with_velo = match_with_velo  # 匹配时是否考虑速度
        self.with_mask = with_mask  # 是否使用注意力掩码
        
        # 网络结构参数
        self.num_reg_fcs = num_reg_fcs  # 回归头中全连接层数量
        self.train_cfg = train_cfg  # 训练配置
        self.test_cfg = test_cfg  # 测试配置
        self.embed_dims = embed_dims  # 嵌入维度
        
        # CAN总线和记忆相关参数
        self.can_bus_len = can_bus_len  # CAN总线数据长度
        self.use_memory = use_memory  # 是否使用场景记忆
        self.num_memory = num_memory  # 场景记忆查询数量
        self.scence_memory_len = scence_memory_len  # 场景记忆长度
        
        # 去噪训练相关参数
        self.scalar = scalar  # 去噪训练的标量因子
        self.bbox_noise_scale = noise_scale  # 边界框噪声尺度
        self.bbox_noise_trans = noise_trans  # 边界框噪声平移
        self.dn_weight = dn_weight  # 去噪权重
        self.split = split   # 分割阈值
        
        # 运动预测相关参数
        self.fut_mode = fut_mode  # 未来轨迹模态数量
        self.motion_transformer_decoder = motion_transformer_decoder  # 运动Transformer解码器配置
        self.use_col_loss = use_col_loss  # 是否使用碰撞损失（轨迹预测）
        self.use_pe = use_pe  # 是否使用位置编码
        self.fut_ts = fut_ts  # 未来时间步数
        self.motion_det_score= motion_det_score  # 运动检测分数阈值
        
        # 激活函数配置
        self.act_cfg = transformer.get('act_cfg',
                                       dict(type='ReLU', inplace=True))
        self.num_pred = 6  # 预测头数量（通常对应Transformer的层数）
        self.normedlinear = normedlinear  # 是否使用标准化线性层
        
        # 轨迹分类类别数设置
        if loss_traj_cls['use_sigmoid'] == True:
            self.traj_num_cls = 1  # 使用sigmoid时的类别数
        else:
          self.traj_num_cls = 2  # 不使用sigmoid时的类别数

        # 调用父类初始化方法
        super(OrionHead, self).__init__(num_classes, in_channels, init_cfg = init_cfg)
        
        # 构建各种损失函数
        self.loss_traj = build_loss(loss_traj)  # 轨迹预测损失
        self.loss_traj_cls = build_loss(loss_traj_cls)  # 轨迹分类损失
        self.loss_cls = build_loss(loss_cls)  # 目标分类损失
        self.loss_bbox = build_loss(loss_bbox)  # 边界框回归损失
        self.loss_iou = build_loss(loss_iou)  # IoU损失
        
        # 设置分类输出通道数
        if self.loss_cls.use_sigmoid:
            self.cls_out_channels = num_classes  # 使用sigmoid时，输出通道数等于类别数
        else:
            self.cls_out_channels = num_classes + 1  # 不使用sigmoid时，需要额外的背景类

        # 构建主要的Transformer网络
        self.transformer = build_transformer(transformer)

        # 将编码权重和匹配代价注册为不可训练参数
        self.code_weights = nn.Parameter(torch.tensor(
            self.code_weights), requires_grad=False)

        self.match_costs = nn.Parameter(torch.tensor(
            self.match_costs), requires_grad=False)

        # 构建边界框编码器
        self.bbox_coder = build_bbox_coder(bbox_coder)

        # 设置点云范围参数（不可训练）
        self.pc_range = nn.Parameter(torch.tensor(
            self.bbox_coder.pc_range), requires_grad=False)

        # 设置后处理参数
        self.class_agnostic_nms = class_agnostic_nms  # 类别无关NMS
        self.score_threshold = score_threshold  # 分数阈值
        self.valid_fut_ts = valid_fut_ts  # 有效的未来时间步数

        # 初始化碰撞检测相关组件（如果启用）
        if self.use_col_loss:
            # 构建运动Transformer解码器
            self.motion_decoder = build_transformer(self.motion_transformer_decoder)
            # 初始化运动模式查询嵌入
            self.motion_mode_query = nn.Embedding(self.fut_mode, self.embed_dims)	
            self.motion_mode_query.weight.requires_grad = True
            # 如果使用位置编码，初始化位置编码MLP
            if self.use_pe:
                self.pos_mlp_sa = nn.Linear(2, self.embed_dims)
                
        # 初始化场景记忆相关组件（如果启用）
        if self.use_memory:
            self.memory_decoder_transformer = memory_decoder_transformer
            # 记忆查询嵌入
            self.memory_query = nn.Embedding(self.num_memory, self.embed_dims)
            # 场景时间嵌入层（使用LayerNorm进行标准化）
            self.scene_time_embedding = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.LayerNorm(embed_dims)  # LayerNorm用于标准化时间嵌入特征，保证数值稳定性
            )
            # 构建两个记忆解码器：当前查询(cq)和记忆查询(mq)
            self.memory_decoder_cq = build_transformer(self.memory_decoder_transformer)
            self.memory_decoder_mq = build_transformer(self.memory_decoder_transformer)
            
        # 设置CAN总线dropout率
        self.canbus_dropout = canbus_dropout
        
        # 初始化交通灯状态预测相关组件
        self.pred_traffic_light_state = pred_traffic_light_state
        if self.pred_traffic_light_state:
            self.loss_traffic = build_loss(loss_traffic)
        self.state_velo_threshold = state_velo_threshold  # 状态速度阈值

        # 初始化网络层和重置记忆
        self._init_layers()
        self.reset_memory()

    def _init_layers(self):
        """
        初始化Transformer检测头的各个网络层
        包括分类头、回归头、轨迹预测头、交通灯预测头等
        """
        # 构建分类分支（多层MLP + 最终分类层）
        cls_branch = []
        for _ in range(self.num_reg_fcs):
            cls_branch.append(Linear(self.embed_dims, self.embed_dims))  # 线性层
            cls_branch.append(nn.LayerNorm(self.embed_dims))  # 层标准化
            cls_branch.append(nn.ReLU(inplace=True))  # ReLU激活函数
        # 最终分类层：根据是否使用标准化线性层来选择
        if self.normedlinear:
            cls_branch.append(NormedLinear(self.embed_dims, self.cls_out_channels))
        else:
            cls_branch.append(Linear(self.embed_dims, self.cls_out_channels))
        fc_cls = nn.Sequential(*cls_branch)

        # 构建回归分支（用于边界框预测）
        reg_branch = []
        for _ in range(self.num_reg_fcs):
            reg_branch.append(Linear(self.embed_dims, self.embed_dims))  # 线性层
            reg_branch.append(nn.ReLU())  # ReLU激活函数
        reg_branch.append(Linear(self.embed_dims, self.code_size))  # 最终输出层（输出边界框编码）
        reg_branch = nn.Sequential(*reg_branch)
        
        # 如果启用碰撞检测（轨迹预测），初始化相关组件
        if self.use_col_loss:
            # 构建轨迹预测分支
            traj_branch = []
            for _ in range(self.num_reg_fcs):
                # 注意：轨迹预测使用双倍嵌入维度（embed_dims*2）
                traj_branch.append(Linear(self.embed_dims*2, self.embed_dims*2))
                traj_branch.append(nn.ReLU())
            # 输出未来时间步数*2维度（x,y坐标）
            traj_branch.append(Linear(self.embed_dims*2, self.fut_ts*2))
            traj_branch = nn.Sequential(*traj_branch)
            motion_num_pred = 1  # 运动预测头数量
            # 复制轨迹预测分支
            self.traj_branches = _get_clones(traj_branch, motion_num_pred)
            self.traj_bg_cls_weight = 0  # 轨迹背景类权重
            
            # 构建轨迹分类分支
            traj_cls_branch = []
            for _ in range(self.num_reg_fcs):
                traj_cls_branch.append(Linear(self.embed_dims*2, self.embed_dims*2))
                traj_cls_branch.append(nn.LayerNorm(self.embed_dims*2))  # 使用LayerNorm进行标准化
                traj_cls_branch.append(nn.ReLU(inplace=True))
            traj_cls_branch.append(Linear(self.embed_dims*2, self.traj_num_cls))
            traj_cls_branch = nn.Sequential(*traj_cls_branch)
            # 复制轨迹分类分支
            self.traj_cls_branches = _get_clones(traj_cls_branch, motion_num_pred)

        # 为每个预测层创建分类和回归分支
        self.cls_branches = nn.ModuleList(
            [fc_cls for _ in range(self.num_pred)])
        self.reg_branches = nn.ModuleList(
            [reg_branch for _ in range(self.num_pred)])

        # 初始化输入投影层（将输入特征投影到嵌入维度）
        self.input_projection = nn.Linear(self.in_channels, self.embed_dims)
        
        # 如果指定了输出维度，初始化输出投影层（用于视觉语言模型集成）
        if self.output_dims is not None:
            self.output_projection = nn.Linear(self.embed_dims, self.output_dims)

        # 初始化参考点嵌入（用于查询初始化）
        self.reference_points = nn.Embedding(self.num_query, 3)  # 3D参考点(x,y,z)
        # 如果有从历史帧传播的查询，初始化伪参考点
        if self.num_propagated > 0:
            self.pseudo_reference_points = nn.Embedding(self.num_propagated, 3)

        # 初始化额外查询嵌入（用于视觉语言推理）
        # 初始化额外查询嵌入（用于视觉语言推理）
        self.query_embedding = nn.Embedding(self.num_extra, self.embed_dims)
        
        # 如果指定了输出维度，初始化CAN总线嵌入层
        if self.output_dims is not None:
            # CAN总线嵌入网络：处理CAN总线数据 + 命令 + 自车姿态
            # 输入89维：canbus(18) + command(1) + egopose(70) = 89维
            can_bus_layers = [
                    nn.Linear(89, self.embed_dims*4),  # 第一层：89 -> embed_dims*4
                    nn.Dropout(p=self.canbus_dropout if hasattr(self,"canbus_dropout") else 0.0),  # Dropout层
                    nn.ReLU(),  # 激活函数
                    nn.Linear(self.embed_dims*4, self.output_dims)]  # 输出层
            # 为了与早期没有dropout层的checkpoints兼容
            if not hasattr(self,"canbus_dropout") or (hasattr(self,"canbus_dropout") and self.canbus_dropout == 0):
                can_bus_layers.pop(1)  # 移除dropout层
            self.can_bus_embed = nn.Sequential(*can_bus_layers)

        # 初始化位置相关的网络组件（将在运行时设置）
        self.query_pos = None  # 查询位置编码器
        self.time_embedding = None  # 时间嵌入层
        self.ego_pose_pe = None  # 自车姿态位置编码器
        
        # 如果启用交通灯状态预测，初始化相关组件
        if hasattr(self,"pred_traffic_light_state") and self.pred_traffic_light_state:
            # 构建交通灯分类分支
            tl_branch = []
            for _ in range(self.num_reg_fcs):
                tl_branch.append(Linear(self.embed_dims, self.embed_dims))
                tl_branch.append(nn.LayerNorm(self.embed_dims))  # 使用LayerNorm进行标准化
                tl_branch.append(nn.ReLU(inplace=True))
            # 输出4维：3个交通灯状态（红、黄、绿）+ 1个影响自车标志
            tl_branch.append(Linear(self.embed_dims, 4))  # 3(红黄绿) + 1(影响自车)
            fc_tl = nn.Sequential(*tl_branch)
            # 为每个预测层创建交通灯分支
            self.tl_branches = nn.ModuleList(
                [fc_tl for _ in range(self.num_pred)])
            # 初始化偏置为小概率值
            bias_init = bias_init_with_prob(0.01)
            for m in self.tl_branches:
                nn.init.constant_(m[-1].bias, bias_init)


    def init_weights(self):
        """
        初始化Transformer检测头的权重
        这个初始化过程对Transformer的性能非常重要
        """
        # 初始化参考点嵌入权重为均匀分布[0,1]
        nn.init.uniform_(self.reference_points.weight.data, 0, 1)
        
        # 初始化伪参考点（如果存在）
        if self.num_propagated > 0:
            nn.init.uniform_(self.pseudo_reference_points.weight.data, 0, 1)
            self.pseudo_reference_points.weight.requires_grad = False  # 设置为不可训练
            
        # 初始化记忆相关组件（如果启用）
        if self.use_memory:
            # 初始化两个Transformer解码器：当前查询和记忆查询
            for p in self.memory_decoder_cq.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)  # 使用Xavier均匀初始化
            for p in self.memory_decoder_mq.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)  # 使用Xavier均匀初始化
                    
        # 初始化主Transformer网络
        self.transformer.init_weights()
        
        # 初始化分类头的偏置（如果使用sigmoid）
        if self.loss_cls.use_sigmoid:
            bias_init = bias_init_with_prob(0.01)  # 设置为小概率值
            for m in self.cls_branches:
                nn.init.constant_(m[-1].bias, bias_init)
                
        # 初始化运动相关组件（如果启用碰撞检测）
        if self.use_col_loss:
            # 初始化运动解码器
            for p in self.motion_decoder.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)  # 使用Xavier均匀初始化
            # 初始化运动模式查询为正交矩阵
            nn.init.orthogonal_(self.motion_mode_query.weight)
            # 初始化位置编码MLP（如果使用）
            if self.use_pe:
                xavier_init(self.pos_mlp_sa, distribution='uniform', bias=0.)
    def reset_memory(self):
        """
        重置记忆系统的所有状态
        在新场景开始或模型初始化时调用
        """
        self.memory_embedding = None  # 记忆嵌入特征
        self.memory_reference_point = None  # 记忆参考点
        self.memory_timestamp = None  # 记忆时间戳
        self.memory_egopose = None  # 记忆中的自车姿态
        self.memory_velo = None  # 记忆中的速度信息
        self.sample_time = None  # 采样时间
        self.memory_canbus = None  # 记忆中的CAN总线数据
        self.memory_scene_tokens = None  # 记忆中的场景标识
        self.his_memory_canbus_len = None  # 历史CAN总线数据长度

    def pre_update_memory(self, img_metas, data):
        """
        在前向传播之前预更新记忆系统
        这个方法处理时序信息和场景转换，确保记忆系统的一致性
        
        Args:
            img_metas (list): 图像元数据列表，包含场景标识等信息
            data (dict): 包含图像特征、时间戳、姿态等数据的字典
        """
        B = data['img_feats'].size(0)  # 批次大小
        
        # 当场景发生变化时刷新记忆系统
        if self.memory_embedding is None:
            # 第一次初始化，创建所有记忆组件
            self.memory_embedding = data['img_feats'].new_zeros(B, self.memory_len, self.embed_dims)
            self.memory_reference_point = data['img_feats'].new_zeros(B, self.memory_len, 3)
            self.memory_timestamp = data['img_feats'].new_zeros(B, self.memory_len, 1)
            self.memory_egopose = data['img_feats'].new_zeros(B, self.memory_len, 4, 4)
            self.memory_velo = data['img_feats'].new_zeros(B, self.memory_len, 2)
            self.sample_time = data['timestamp'].new_zeros(B)
            self.memory_canbus = data['img_feats'].new_zeros(B, self.can_bus_len, 19)
            self.his_memory_canbus_len = data['timestamp'].new_zeros(B).to(torch.int64)
            x = self.sample_time.to(data['img_feats'].dtype)
            # 初始化场景标识
            self.memory_scene_tokens = ['' for meta in img_metas]
            # 如果使用场景记忆，初始化相关组件
            if self.use_memory:
                self.memory_scene_query = data['img_feats'].new_zeros(B, self.scence_memory_len, self.embed_dims)
                self.scene_memory_timestamp = data['img_feats'].new_zeros(B, self.scence_memory_len, 1)      
        else:
            self.memory_timestamp += data['timestamp'].unsqueeze(-1).unsqueeze(-1)
            self.sample_time += data['timestamp']
            x = (torch.abs(self.sample_time) < 2.0)
            y = [meta['scene_token'] == memory_tokens for meta, memory_tokens in zip(img_metas, self.memory_scene_tokens)]
            y = torch.tensor(y,device=x.device)
            x = torch.logical_and(x,y).to(data['img_feats'].dtype)
            if self.use_memory:
                self.scene_memory_timestamp += data['timestamp'].unsqueeze(-1).unsqueeze(-1)
                self.scene_memory_timestamp = memory_refresh(self.scene_memory_timestamp[:, :self.scence_memory_len], x)
            self.memory_egopose = data['ego_pose_inv'].unsqueeze(1) @ self.memory_egopose
            self.memory_reference_point = transform_reference_points(self.memory_reference_point, data['ego_pose_inv'], reverse=False)
            self.memory_timestamp = memory_refresh(self.memory_timestamp[:, :self.memory_len], x)
            self.memory_reference_point = memory_refresh(self.memory_reference_point[:, :self.memory_len], x)
            self.memory_embedding = memory_refresh(self.memory_embedding[:, :self.memory_len], x)
            self.memory_egopose = memory_refresh(self.memory_egopose[:, :self.memory_len], x)
            self.memory_velo = memory_refresh(self.memory_velo[:, :self.memory_len], x)
            for i, his_len in enumerate(self.his_memory_canbus_len):
                self.memory_canbus[i:i+1, :his_len.to(torch.int64), 1:4] -= data['can_bus'][i:i+1, :3].unsqueeze(1)
                self.memory_canbus[i:i+1, :his_len.to(torch.int64), -1] -= data['can_bus'][i:i+1, -1].unsqueeze(1)
            self.memory_canbus = memory_refresh(self.memory_canbus[:, :self.can_bus_len], x)
            self.his_memory_canbus_len = memory_refresh(self.his_memory_canbus_len, x)
            self.sample_time = data['timestamp'].new_zeros(B)
            if self.use_memory:
                self.memory_scene_query = memory_refresh(self.memory_scene_query[:, :self.scence_memory_len], x) 
        # for the first frame, padding pseudo_reference_points (non-learnable)
        if self.num_propagated > 0:
            pseudo_reference_points = self.pseudo_reference_points.weight * (self.pc_range[3:6] - self.pc_range[0:3]) + self.pc_range[0:3]
            self.memory_reference_point[:, :self.num_propagated]  = self.memory_reference_point[:, :self.num_propagated] + (1 - x).view(B, 1, 1) * pseudo_reference_points
            self.memory_egopose[:, :self.num_propagated]  = self.memory_egopose[:, :self.num_propagated] + (1 - x).view(B, 1, 1, 1) * torch.eye(4, device=x.device)

    def post_update_memory(self, img_metas, data, rec_ego_pose, all_cls_scores, all_bbox_preds, outs_dec, mask_dict, rec_can_bus, history_query=None):
        """
        在前向传播后更新记忆系统
        将当前帧的检测结果和特征存储到记忆库中，并更新时空状态
        
        Args:
            img_metas: 图像元数据
            data: 输入数据字典
            rec_ego_pose: 记录的自车姿态
            all_cls_scores: 所有层的分类分数
            all_bbox_preds: 所有层的边界框预测
            outs_dec: 解码器输出特征
            mask_dict: 去噪训练掩码字典
            rec_can_bus: 记录的CAN总线数据
            history_query: 历史查询特征（可选）
        """
        # 根据训练状态和去噪掩码决定如何提取特征
        if self.training and mask_dict and mask_dict['pad_size'] > 0:
            # 训练模式且有去噪掩码：从非填充区域提取特征
            rec_reference_points = all_bbox_preds[:, :, mask_dict['pad_size']:, :3][-1]  # 提取参考点(x,y,z)
            rec_velo = all_bbox_preds[:, :, mask_dict['pad_size']:, -2:][-1]  # 提取速度信息(vx,vy)
            out_memory = outs_dec[:, :, mask_dict['pad_size']:, :][-1]  # 提取记忆特征
            rec_score = all_cls_scores[:, :, mask_dict['pad_size']:, :][-1].sigmoid().topk(1, dim=-1).values[..., 0:1]  # 计算置信度分数
            rec_timestamp = torch.zeros_like(rec_score, dtype=torch.float64)  # 初始化时间戳为零
        else:
            # 推理模式或无去噪掩码：直接从输出中提取特征
            rec_reference_points = all_bbox_preds[..., :3][-1]  # 提取最后一层的参考点
            rec_velo = all_bbox_preds[..., -2:][-1]  # 提取最后一层的速度
            out_memory = outs_dec[-1]  # 提取最后一层的解码特征
            rec_score = all_cls_scores[-1].sigmoid().topk(1, dim=-1).values[..., 0:1]  # 计算最后一层的置信度
            rec_timestamp = torch.zeros_like(rec_score, dtype=torch.float64)  # 初始化时间戳
        
        # 选择top-k个最高置信度的提议
        _, topk_indexes = torch.topk(rec_score, self.topk_proposals, dim=1)  # 获取top-k索引
        rec_timestamp = topk_gather(rec_timestamp, topk_indexes)  # 收集对应的时间戳
        rec_reference_points = topk_gather(rec_reference_points, topk_indexes).detach()  # 收集参考点并分离梯度
        rec_memory = topk_gather(out_memory, topk_indexes).detach()  # 收集记忆特征并分离梯度
        rec_ego_pose = topk_gather(rec_ego_pose, topk_indexes)  # 收集自车姿态
        rec_velo = topk_gather(rec_velo, topk_indexes).detach()  # 收集速度信息并分离梯度
        
        # 更新各种记忆组件：将新信息添加到记忆库前端
        self.memory_embedding = torch.cat([rec_memory, self.memory_embedding], dim=1)  # 更新记忆嵌入
        self.memory_timestamp = torch.cat([rec_timestamp, self.memory_timestamp], dim=1)  # 更新记忆时间戳
        
        # 如果启用场景记忆，更新场景记忆时间戳
        if self.use_memory:
            # 在前端添加新的场景记忆时间戳（初始化为零）
            self.scene_memory_timestamp = torch.cat([torch.zeros_like(self.scene_memory_timestamp[:, :self.num_memory,:], dtype=torch.float64), self.scene_memory_timestamp], dim=1)
            self.scene_memory_timestamp -= data['timestamp'].unsqueeze(-1).unsqueeze(-1)  # 更新相对时间
            
        # 更新其他记忆组件
        self.memory_egopose= torch.cat([rec_ego_pose, self.memory_egopose], dim=1)  # 更新记忆中的自车姿态
        self.memory_reference_point = torch.cat([rec_reference_points, self.memory_reference_point], dim=1)  # 更新参考点
        self.memory_velo = torch.cat([rec_velo, self.memory_velo], dim=1)  # 更新速度信息
        self.memory_canbus = torch.cat([rec_can_bus, self.memory_canbus], dim=1)  # 更新CAN总线数据
        self.his_memory_canbus_len += 1   # 增加历史CAN总线数据长度计数
        
        # 变换记忆中的参考点到当前坐标系
        self.memory_reference_point = transform_reference_points(self.memory_reference_point, data['ego_pose'], reverse=False)
        # 更新所有记忆的相对时间戳
        self.memory_timestamp -= data['timestamp'].unsqueeze(-1).unsqueeze(-1)
        self.sample_time -= data['timestamp']  # 更新采样时间
        # 更新记忆中的自车姿态到当前坐标系
        self.memory_egopose = data['ego_pose'].unsqueeze(1) @ self.memory_egopose
        
        # 更新历史CAN总线数据的坐标变换
        for i, his_len in enumerate(self.his_memory_canbus_len):
            # 更新位置信息(x,y,z)
            self.memory_canbus[i:i+1, :his_len.to(torch.int64), 1:4] += data['can_bus'][i:i+1, :3].unsqueeze(1)
            # 更新航向角
            self.memory_canbus[i:i+1, :his_len.to(torch.int64), -1] += data['can_bus'][i:i+1, -1].unsqueeze(1)
            
        # 更新场景标识符
        self.memory_scene_tokens = [meta['scene_token'] for meta in img_metas]
        
        # 如果使用场景记忆，更新场景查询
        if self.use_memory:
            self.memory_scene_query = torch.cat([history_query.detach(), self.memory_scene_query], dim=1)
            
        return out_memory  # 返回输出记忆特征

    def temporal_alignment(self, query_pos, tgt, reference_points):
        """
        时序对齐方法：将当前帧查询与历史记忆进行时空对齐
        这是QT-Former的核心方法，实现了长时序上下文的聚合
        
        Args:
            query_pos: 查询位置编码
            tgt: 目标查询特征
            reference_points: 参考点坐标
            
        Returns:
            tuple: 对齐后的查询、位置编码、参考点、临时记忆、临时位置、自车姿态
        """
        B = query_pos.size(0)  # 获取批次大小

        # 将记忆中的参考点归一化到[0,1]范围
        temp_reference_point = (self.memory_reference_point - self.pc_range[:3]) / (self.pc_range[3:6] - self.pc_range[0:3])
        # 为记忆中的参考点生成位置编码（使用NeRF风格的位置编码）
        temp_pos = self.query_pos(nerf_positional_encoding(temp_reference_point.repeat(1, 1, self.n_control))) 
        temp_memory = self.memory_embedding  # 获取记忆嵌入特征
        # 为当前帧初始化自车姿态矩阵（单位矩阵）
        rec_ego_pose = torch.eye(4, device=query_pos.device).unsqueeze(0).unsqueeze(0).repeat(B, query_pos.size(1), 1, 1)
        
        # 如果启用自车位置编码，添加自车运动信息
        if self.with_ego_pos:
            # 为当前帧构建自车运动信息（时间戳+姿态矩阵）
            rec_ego_motion = torch.cat([torch.zeros_like(reference_points[...,:1]), rec_ego_pose[..., :3, :].flatten(-2)], dim=-1)
            rec_ego_motion = nerf_positional_encoding(rec_ego_motion)  # 对当前运动信息进行位置编码
            # 为记忆中的自车运动构建信息（时间戳+姿态矩阵）
            memory_ego_motion = torch.cat([self.memory_timestamp, self.memory_egopose[..., :3, :].flatten(-2)], dim=-1).float()
            memory_ego_motion = nerf_positional_encoding(memory_ego_motion)  # 对记忆运动信息进行位置编码
            # 使用自车姿态位置编码器更新临时位置
            temp_pos = self.ego_pose_pe(temp_pos, memory_ego_motion)

        # 为当前查询添加时间编码（当前时间为0）
        query_pos += self.time_embedding(pos2posemb1d(torch.zeros_like(reference_points[...,:1])))
        # 为记忆中的查询添加时间编码（使用记忆时间戳）
        temp_pos += self.time_embedding(pos2posemb1d(self.memory_timestamp).float())

        # 如果有从历史帧传播的查询，将它们添加到当前查询中
        if self.num_propagated > 0:
            # 将传播的记忆特征添加到目标查询中
            tgt = torch.cat([tgt, temp_memory[:, :self.num_propagated]], dim=1)
            # 将传播的位置编码添加到查询位置中
            query_pos = torch.cat([query_pos, temp_pos[:, :self.num_propagated]], dim=1)
            # 将传播的参考点添加到参考点中
            reference_points = torch.cat([reference_points, temp_reference_point[:, :self.num_propagated]], dim=1)
            # 更新自车姿态矩阵的尺寸以匹配新的查询数量
            rec_ego_pose = torch.eye(4, device=query_pos.device).unsqueeze(0).unsqueeze(0).repeat(B, query_pos.shape[1]+self.num_propagated, 1, 1)
            # 移除已经传播的部分，保留剩余的记忆
            temp_memory = temp_memory[:, self.num_propagated:]
            temp_pos = temp_pos[:, self.num_propagated:]
            
        return tgt, query_pos, reference_points, temp_memory, temp_pos, rec_ego_pose

    def prepare_for_dn(self, batch_size, reference_points, img_metas):
        # 检查是否处于训练模式且启用了去噪训练
        if self.training and self.with_dn:
            # 从图像元数据中提取真实目标框（包含重心和其他属性）
            targets = [torch.cat((img_meta['gt_bboxes_3d']._data.gravity_center, img_meta['gt_bboxes_3d']._data.tensor[:, 3:]),dim=1) for img_meta in img_metas ]
            # 提取真实标签
            labels = [img_meta['gt_labels_3d']._data for img_meta in img_metas ]
            # 为每个标签创建全1掩码（表示所有目标都是已知的）
            known = [(torch.ones_like(t)).cuda() for t in labels]
            # 保存已知目标的索引
            know_idx = known
            # 创建统一的掩码用于边界框和标签
            unmask_bbox = unmask_label = torch.cat(known)
            # 计算每个批次中真实目标的数量
            known_num = [t.size(0) for t in targets]
        
            # 将所有标签连接成一个张量
            labels = torch.cat([t for t in labels])
            # 将所有目标框连接成一个张量
            boxes = torch.cat([t for t in targets])
            # 创建批次索引，记录每个目标属于哪个批次
            batch_idx = torch.cat([torch.full((t.size(0), ), i) for i, t in enumerate(targets)])
        
            # 找到所有非零的已知目标索引
            known_indice = torch.nonzero(unmask_label + unmask_bbox)
            known_indice = known_indice.view(-1)
            # 为了增加噪声，将已知索引重复scalar倍
            known_indice = known_indice.repeat(self.scalar, 1).view(-1)
            # 重复标签以匹配噪声数量
            known_labels = labels.repeat(self.scalar, 1).view(-1).long().to(reference_points.device)
            # 重复批次索引
            known_bid = batch_idx.repeat(self.scalar, 1).view(-1)
            # 重复边界框
            known_bboxs = boxes.repeat(self.scalar, 1).to(reference_points.device)
            # 如果需要预测交通灯状态
            if self.pred_traffic_light_state:
                # 提取交通灯状态掩码
                traffic_state_mask = [img_meta['traffic_state_mask']._data for img_meta in img_metas]
                # 提取交通灯状态
                traffic_state = [img_meta['traffic_state']._data for img_meta in img_metas]
                # 连接所有交通灯状态掩码
                traffic_state_mask  = torch.cat([t for t in traffic_state_mask])
                # 连接所有交通灯状态
                traffic_state = torch.cat([t for t in traffic_state])
                # 重复交通灯状态掩码以匹配噪声数量
                known_traffic_state_mask = traffic_state_mask.repeat(self.scalar, 1).view(-1).long().to(reference_points.device)
                # 重复交通灯状态
                known_traffic_state = traffic_state.repeat(self.scalar, 1).long().to(reference_points.device)
                pass #TODO @DIANKUN
            # 提取已知边界框的中心坐标
            known_bbox_center = known_bboxs[:, :3].clone()
            # 提取已知边界框的尺度
            known_bbox_scale = known_bboxs[:, 3:6].clone()

            # 如果设置了边界框噪声尺度，则添加噪声
            if self.bbox_noise_scale > 0:
                # 计算噪声的扩散范围（边界框尺度的一半加上噪声平移）
                diff = known_bbox_scale / 2 + self.bbox_noise_trans
                # 生成[-1, 1]范围内的随机概率
                rand_prob = torch.rand_like(known_bbox_center) * 2 - 1.0
                # 在边界框中心添加噪声
                known_bbox_center += torch.mul(rand_prob,
                                            diff) * self.bbox_noise_scale
                # 将边界框中心坐标归一化到[0, 1]范围
                known_bbox_center[..., 0:3] = (known_bbox_center[..., 0:3] - self.pc_range[0:3]) / (self.pc_range[3:6] - self.pc_range[0:3])

                # 将坐标限制在[0, 1]范围内
                known_bbox_center = known_bbox_center.clamp(min=0.0, max=1.0)
                # 如果随机向量的L2范数大于split阈值，将标签设为背景类
                mask = torch.norm(rand_prob, 2, 1) > self.split
                known_labels[mask] = self.num_classes
            
            # 计算单个批次的填充大小（最大目标数量）
            single_pad = int(max(known_num))
            # 计算总填充大小（单个填充大小乘以标量因子）
            pad_size = int(single_pad * self.scalar)
            # 创建填充用的零向量
            padding_bbox = torch.zeros(pad_size, 3).to(reference_points.device)
            # 将填充向量与参考点连接，并为每个批次复制
            padded_reference_points = torch.cat([padding_bbox, reference_points], dim=0).unsqueeze(0).repeat(batch_size, 1, 1)

            # 如果有已知目标数量
            if len(known_num):
                # 创建映射索引，为每个批次的目标分配连续索引
                map_known_indice = torch.cat([torch.tensor(range(num)) for num in known_num])  # [1,2, 1,2,3]
                # 为每个标量副本添加偏移
                map_known_indice = torch.cat([map_known_indice + single_pad * i for i in range(self.scalar)]).long()
            # 如果有批次索引
            if len(known_bid):
                # 将已知边界框中心放置到对应的填充参考点位置
                padded_reference_points[(known_bid.long(), map_known_indice)] = known_bbox_center.to(reference_points.device)

            # 计算注意力掩码的目标大小
            tgt_size = pad_size + self.num_query + self.num_extra
            # 初始化注意力掩码（全False）
            attn_mask = torch.ones(tgt_size, tgt_size).to(reference_points.device) < 0
            # 匹配查询不能看到重构查询
            attn_mask[pad_size:, :pad_size] = True
            # 重构查询之间不能相互看到
            for i in range(self.scalar):
                if i == 0:
                    # 第一个重构组不能看到后面的重构组
                    attn_mask[single_pad * i:single_pad * (i + 1), single_pad * (i + 1):pad_size] = True
                if i == self.scalar - 1:
                    # 最后一个重构组不能看到前面的重构组
                    attn_mask[single_pad * i:single_pad * (i + 1), :single_pad * i] = True
                else:
                    # 中间的重构组不能看到其他重构组
                    attn_mask[single_pad * i:single_pad * (i + 1), single_pad * (i + 1):pad_size] = True
                    attn_mask[single_pad * i:single_pad * (i + 1), :single_pad * i] = True
             
            # 为时序建模更新去噪掩码
            query_size = pad_size + self.num_query + self.num_propagated + self.num_extra
            tgt_size = pad_size + self.num_query + self.memory_len + self.num_extra
            # 创建时序注意力掩码
            temporal_attn_mask = torch.ones(query_size, tgt_size).to(reference_points.device) < 0
            # 复制原有的注意力掩码到时序掩码的对应位置
            temporal_attn_mask[:attn_mask.size(0), :attn_mask.size(1)] = attn_mask 
            # 确保填充部分不被关注
            temporal_attn_mask[pad_size:, :pad_size] = True
            # 如果启用掩码，额外的查询不能看到额外的键
            if self.with_mask:
                temporal_attn_mask[pad_size+self.num_extra:, pad_size:pad_size+self.num_extra] = True
            # 更新注意力掩码
            attn_mask = temporal_attn_mask

            # 创建掩码字典，包含所有去噪训练所需的信息
            mask_dict = {
                'known_indice': torch.as_tensor(known_indice).long(),
                'batch_idx': torch.as_tensor(batch_idx).long(),
                'map_known_indice': torch.as_tensor(map_known_indice).long(),
                'known_lbs_bboxes': (known_labels, known_bboxs),
                'know_idx': know_idx,
                'pad_size': pad_size
            }
            # 如果预测交通灯状态，添加相关信息到掩码字典
            if self.pred_traffic_light_state:
                mask_dict.update(dict(known_lbs_bboxes=(known_labels, known_bboxs, known_traffic_state, known_traffic_state_mask)))
            
        else:
            # 非训练模式或未启用去噪训练
            attn_mask = None
            # 如果启用掩码机制
            if self.with_mask:
                # 计算掩码尺寸
                tgt_size = self.num_query + self.memory_len + self.num_extra
                query_size = self.num_query + self.num_propagated + self.num_extra
                # 创建基础注意力掩码
                attn_mask = torch.ones(query_size, tgt_size).to(reference_points.device) < 0
                # 额外查询不能看到额外键
                attn_mask[self.num_extra:, :self.num_extra] = True
            # 简单复制参考点到每个批次
            padded_reference_points = reference_points.unsqueeze(0).repeat(batch_size, 1, 1)
            # 无掩码字典
            mask_dict = None

        return padded_reference_points, attn_mask, mask_dict

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """load checkpoints."""
        # NOTE here use `AnchorFreeHead` instead of `TransformerHead`,
        # since `AnchorFreeHead._load_from_state_dict` should not be
        # called here. Invoking the default `Module._load_from_state_dict`
        # is enough.

        # Names of some parameters in has been changed.
        version = local_metadata.get('version', None)
        if (version is None or version < 2) and self.__class__ is OrionHead:
            convert_dict = {
                '.self_attn.': '.attentions.0.',
                # '.ffn.': '.ffns.0.',
                '.multihead_attn.': '.attentions.1.',
                '.decoder.norm.': '.decoder.post_norm.'
            }
            state_dict_keys = list(state_dict.keys())
            for k in state_dict_keys:
                for ori_key, convert_key in convert_dict.items():
                    if ori_key in k:
                        convert_key = k.replace(ori_key, convert_key)
                        state_dict[convert_key] = state_dict[k]
                        del state_dict[k]

        super(AnchorFreeHead,
              self)._load_from_state_dict(state_dict, prefix, local_metadata,
                                          strict, missing_keys,
                                          unexpected_keys, error_msgs)
    
    def forward(self, img_metas, pos_embed, **data):
        """
        ORION检测头的前向传播函数
        
        这是ORION系统的核心前向推理过程，集成了：
        1. 时序记忆管理
        2. 视觉语言推理 
        3. 3D目标检测
        4. 运动轨迹预测
        5. 交通灯状态识别
        
        Args:
            img_metas (list): 图像元数据列表，包含场景信息、相机参数等
            pos_embed (Tensor): 位置编码特征
            **data: 其他数据，包括：
                - img_feats: 图像特征 (B, N, C, H, W)
                - timestamp: 时间戳
                - ego_pose: 自车姿态
                - can_bus: CAN总线数据
                - command: 驾驶命令
        
        Returns:
            tuple: 包含以下元素的元组
                - outs (dict): 检测结果，包括分类分数、边界框、轨迹等
                - vlm_memory (Tensor): 视觉语言模型的记忆特征
        """
        # 首先调用预更新记忆函数，初始化和更新记忆系统状态
        self.pre_update_memory(img_metas, data)
        # 提取图像特征数据
        x = data['img_feats']
        # 获取特征的维度信息：批次大小、相机数量、通道数、高度、宽度
        B, N, C, H, W = x.shape
        # 计算总的令牌数量（相机数量 × 高度 × 宽度）
        num_tokens = N * H * W
        # 将特征重新排列并重塑为序列格式：(B, num_tokens, C)
        memory = x.permute(0, 1, 3, 4, 2).reshape(B, num_tokens, C)

        # 通过输入投影层将特征映射到模型的隐藏维度
        memory = self.input_projection(memory)

        # 获取学习到的参考点权重
        reference_points = self.reference_points.weight
        # 在参考点前面添加额外的零向量，用于特殊查询
        reference_points = torch.cat([torch.zeros_like(reference_points[:self.num_extra]), reference_points], dim=0)
        # 为去噪训练准备参考点、注意力掩码和掩码字典
        reference_points, attn_mask, mask_dict = self.prepare_for_dn(B, reference_points, img_metas)
        # 生成查询位置编码，使用NeRF风格的位置编码
        query_pos = self.query_pos(nerf_positional_encoding(reference_points.repeat(1, 1, self.n_control)))
        # 初始化目标查询为与查询位置编码相同形状的零张量
        tgt = torch.zeros_like(query_pos)

        # 使用多层感知机进行时序对齐，准备目标查询和查询位置编码
        tgt, query_pos, reference_points, temp_memory, temp_pos, rec_ego_pose = self.temporal_alignment(query_pos, tgt, reference_points)
        
        # 如果启用了记忆机制
        if self.use_memory :    
            # 获取当前查询，形状为 (B, 16, 256)
            current_query = self.memory_query.weight.unsqueeze(0).repeat(B,1,1) # (4, 16, 256)
            # 获取临时场景查询，形状为 (4, 256, 256)
            temp_scene_query = self.memory_scene_query # (4, 256, 256)
            # 为场景记忆生成时间嵌入编码
            time_embeding = self.scene_time_embedding(pos2posemb1d(self.scene_memory_timestamp).float()) # (4, 256, 1)  -> (4, 256, 256) 
            # 为当前查询创建零时间嵌入
            cur_time_embeding = torch.zeros_like(current_query) # (4, 16, 256) 
            # 使用记忆解码器提取历史查询信息
            # 场景查询与记忆场景查询之间的交互
            temp_query_embedding = self.memory_decoder_mq(
                query=current_query,
                key=temp_scene_query,
                # value=temp_scene_query.permute(1, 0, 2), # (256, bs, 256)
                query_pos=cur_time_embeding,
                key_pos=time_embeding,
                # key_padding_mask=None
                )
        
        # 根据掩码字典的存在和填充大小来设置查询嵌入
        if mask_dict and mask_dict['pad_size'] > 0:
            # 如果有去噪训练的填充，在填充区域后设置额外查询的嵌入
            tgt[:, mask_dict['pad_size']:mask_dict['pad_size']+self.num_extra, :] = self.query_embedding.weight.unsqueeze(0)
            # 将额外查询的位置编码设为零
            query_pos[:, mask_dict['pad_size']:mask_dict['pad_size']+self.num_extra, :] = query_pos[:, mask_dict['pad_size']:mask_dict['pad_size']+self.num_extra, :] * 0
        else:
            # 如果没有填充，直接在开头设置额外查询的嵌入
            tgt[:, :self.num_extra, :] = self.query_embedding.weight.unsqueeze(0)
            # 将额外查询的位置编码设为零
            query_pos[:, :self.num_extra, :] = query_pos[:, :self.num_extra, :] * 0
                  

        # 运行Transformer，这里的实现与PETR略有不同
        outs_dec = self.transformer(tgt, memory, query_pos, pos_embed, attn_mask, temp_memory, temp_pos)
        # 根据掩码字典调整参考点，移除额外查询对应的参考点
        if mask_dict and mask_dict['pad_size'] > 0:
            reference_points = torch.cat([reference_points[:, :mask_dict['pad_size'], :], reference_points[:, mask_dict['pad_size']+self.num_extra:, :]], dim=-2)
        else:
            reference_points = reference_points[:, self.num_extra:, :]

        # 将NaN值替换为0，确保数值稳定性
        outs_dec = torch.nan_to_num(outs_dec)
        # 根据掩码字典处理VLM记忆特征的提取
        if mask_dict and mask_dict['pad_size'] > 0: # mask_dict['pad_size']: 100, self.num_extra: 256
            # 从解码器输出中提取VLM记忆部分
            vlm_memory = outs_dec[-1, :, mask_dict['pad_size']:mask_dict['pad_size']+self.num_extra, :] # (6, 1, 1256, 256) -> (256, 256)
            # 移除额外查询部分，保留主要的检测查询
            outs_dec = torch.cat([outs_dec[:, :, :mask_dict['pad_size'], :], outs_dec[:, :, mask_dict['pad_size']+self.num_extra:, :]], dim=-2) # (6, 1, 1256, 256) -> # (6, 1, 1000, 256)
        else:
            # 直接提取前面的额外查询作为VLM记忆
            vlm_memory = outs_dec[-1, :, :self.num_extra, :]
            # 移除额外查询部分
            outs_dec = outs_dec[:, :, self.num_extra:, :]
        # 如果启用记忆机制，进行当前查询与场景查询的交互
        if self.use_memory :
            # 使用记忆解码器提取当前查询的信息
            # 场景查询与场景查询之间的交互
            history_query = self.memory_decoder_cq(
                query=temp_query_embedding,
                key=vlm_memory,
                # value=vlm_memory.permute(1, 0, 2), # (256, bs, 256)
                query_pos=None,
                key_pos=None,
                )
        
        # 初始化输出列表，用于存储各层的预测结果
        outputs_classes = []
        outputs_coords = []
        # 如果启用协作损失，初始化轨迹相关的输出列表
        if self.use_col_loss:
            outputs_trajs = []
            outputs_trajs_classes = []
        # 初始化交通状态输出列表
        outputs_traffic_states = []
        # 遍历解码器的每一层，生成预测结果
        for lvl in range(outs_dec.shape[0]):
            # 对参考点应用逆Sigmoid变换
            reference = inverse_sigmoid(reference_points.clone())
            # 确保参考点的最后一维是3（x, y, z坐标）
            assert reference.shape[-1] == 3
            # 通过分类分支生成类别预测
            outputs_class = self.cls_branches[lvl](outs_dec[lvl])
            # 如果需要预测交通灯状态
            if self.pred_traffic_light_state:
                # 通过交通灯分支生成交通状态预测
                outputs_traffic_state = self.tl_branches[lvl](outs_dec[lvl])
                outputs_traffic_states.append(outputs_traffic_state)
            # 通过回归分支生成边界框预测
            tmp = self.reg_branches[lvl](outs_dec[lvl])

            # 将预测的位置偏移添加到参考点上
            tmp[..., 0:3] += reference[..., 0:3]
            # 对位置坐标应用Sigmoid激活函数，将其限制在[0,1]范围内
            tmp[..., 0:3] = tmp[..., 0:3].sigmoid()

            # 保存当前层的坐标预测
            outputs_coord = tmp
            # 将当前层的预测结果添加到输出列表
            outputs_classes.append(outputs_class)
            outputs_coords.append(outputs_coord)
        # 如果预测交通灯状态，将所有层的交通状态预测堆叠
        if self.pred_traffic_light_state:
            all_traffic_states = torch.stack(outputs_traffic_states)
        # 将所有层的分类和坐标预测堆叠
        all_cls_scores = torch.stack(outputs_classes)
        all_bbox_preds = torch.stack(outputs_coords)
        # 将归一化的边界框坐标转换回实际的3D空间坐标
        all_bbox_preds[..., 0:3] = (all_bbox_preds[..., 0:3] * (self.pc_range[3:6] - self.pc_range[0:3]) + self.pc_range[0:3])

        # 处理CAN总线数据，用于记录和后续处理
        rec_can_bus = data['can_bus'].clone()
        # 将位置信息（前3个元素）设为0
        rec_can_bus[:, :3] = 0
        # 将最后一个元素设为0
        rec_can_bus[:, -1] = 0
        # 将驾驶命令与处理后的CAN总线数据连接
        rec_can_bus = torch.cat([data['command'].unsqueeze(-1), rec_can_bus], dim=-1) # (1, 1+18)
        # 重塑记忆中的自车姿态数据并展平
        memory_ego_pose = self.memory_egopose.reshape(B, -1, self.topk_proposals, 4, 4).flatten(-2)
        # 如果定义了输出维度，进行特征投影和嵌入处理
        if self.output_dims is not None:
            # 如果使用记忆机制，将VLM记忆与历史查询连接
            if self.use_memory:
                vlm_memory = torch.cat((vlm_memory, history_query), dim=1)
            # 将VLM记忆投影到指定的输出维度
            vlm_memory = self.output_projection(vlm_memory) # (B, 256, 256) -> (B, 256, 4096)
            # 构建CAN总线输入，包含命令、记忆CAN总线数据和自车姿态
            can_bus_input = torch.cat([rec_can_bus, self.memory_canbus.flatten(-2), memory_ego_pose.mean(-2).flatten(-2)], dim=-1) # (1, 19+19*2+16*2)
            # 确保CAN总线输入为float32类型
            can_bus_input = can_bus_input.to(torch.float32)
            # 通过CAN总线嵌入层处理输入
            can_bus_embed = self.can_bus_embed(can_bus_input) # (1, 89) -> (1, 4096)
            # 根据配置决定是否包含自车姿态信息
            if self.with_ego_pose: 
                # 将CAN总线嵌入添加到VLM记忆中
                vlm_memory = torch.cat([vlm_memory, can_bus_embed.unsqueeze(-2)], dim=-2) # (1, 257, 4096)
            else:
                # 不引入多余的CAN总线信息
                vlm_memory = vlm_memory # 不引入多余的can bus信息
            
        # 如果启用协作损失，处理运动轨迹预测
        if self.use_col_loss:
            # 获取批次大小和智能体数量
            batch_size, num_agent = outs_dec[-1].shape[:2]
            # 重新排列运动查询的维度：[A, B, D]
            motion_query = outs_dec[-1].permute(1, 0, 2)  # [A, B, D]
            # 获取运动模式查询：[fut_mode, D]
            mode_query = self.motion_mode_query.weight  # [fut_mode, D]
            # 结合运动查询和模式查询，生成多模态运动查询：[M, B, D], M=A*fut_mode
            motion_query = (motion_query[:, None, :, :] + mode_query[None, :, None, :]).flatten(0, 1)
            # 根据配置决定是否使用位置编码
            if self.use_pe:
                print('not use use_pe')
                pass
            else:
                motion_pos = None

            # 如果设置了运动检测分数阈值，过滤低置信度的预测
            if self.motion_det_score is not None:
                # 获取最后一层的分类分数
                motion_score = outputs_classes[-1]
                # 计算每个预测的最大分类分数
                max_motion_score = motion_score.max(dim=-1)[0]
                # 标记低于阈值的预测为无效
                invalid_motion_idx = max_motion_score < self.motion_det_score  # [B, A]
                # 扩展无效索引以匹配多模态维度
                invalid_motion_idx = invalid_motion_idx.unsqueeze(2).repeat(1, 1, self.fut_mode).flatten(1, 2)
            else:
                invalid_motion_idx = None

            # 调整运动查询维度为批次优先
            motion_query = motion_query.permute(1, 0, 2) # batch first
            # 通过运动解码器处理运动查询
            motion_hs = self.motion_decoder(
                query=motion_query,
                key=motion_query,
                # value=motion_query,
                query_pos=motion_pos,
                key_pos=motion_pos,
                # key_padding_mask=invalid_motion_idx
                attn_mask=invalid_motion_idx
                )

            # 准备交叉注意力运动查询
            ca_motion_query = motion_hs.flatten(0, 1).unsqueeze(0)
            
            # 重新组织运动隐藏状态的维度
            motion_hs = motion_hs.unflatten(
                dim=1, sizes=(num_agent, self.fut_mode)
            )
            # 重新组织交叉注意力查询的维度
            ca_motion_query = ca_motion_query.squeeze(0).unflatten(
                dim=0, sizes=(batch_size, num_agent, self.fut_mode)
            )
            # 连接运动隐藏状态和交叉注意力查询
            motion_hs = torch.cat([motion_hs, ca_motion_query], dim=-1)  # [B, A, fut_mode, 2D]
        

            # 通过轨迹分支生成轨迹预测
            outputs_traj = self.traj_branches[0](motion_hs)
            outputs_trajs.append(outputs_traj)
            # 通过轨迹分类分支生成轨迹分类预测
            outputs_traj_class = self.traj_cls_branches[0](motion_hs)
            outputs_trajs_classes.append(outputs_traj_class.squeeze(-1))
            # 获取批次大小和智能体数量
            (batch, num_agent) = motion_hs.shape[:2]
            # 堆叠轨迹预测和分类结果
            outputs_trajs = torch.stack(outputs_trajs)
            outputs_trajs_classes = torch.stack(outputs_trajs_classes)

            
        # 更新记忆库
        if self.use_memory:
            # 如果使用记忆机制，包含历史查询信息更新记忆
            out_memory = self.post_update_memory(img_metas, data, rec_ego_pose, all_cls_scores, all_bbox_preds, outs_dec, mask_dict, rec_can_bus.unsqueeze(-2), history_query)
        else:
            # 不使用记忆机制时的标准记忆更新
            out_memory = self.post_update_memory(img_metas, data, rec_ego_pose, all_cls_scores, all_bbox_preds, outs_dec, mask_dict, rec_can_bus.unsqueeze(-2))
        # 根据掩码字典处理最终输出
        if mask_dict and mask_dict['pad_size'] > 0:
            # 如果有去噪训练的填充，分离已知和未知的预测
            output_known_class = all_cls_scores[:, :, :mask_dict['pad_size'], :]
            output_known_coord = all_bbox_preds[:, :, :mask_dict['pad_size'], :]
            # 提取未知部分的预测（实际用于检测的部分）
            outputs_class = all_cls_scores[:, :, mask_dict['pad_size']:, :]
            outputs_coord = all_bbox_preds[:, :, mask_dict['pad_size']:, :]
            # 如枟启用协作损失，同样处理轨迹预测
            if self.use_col_loss:
                outputs_trajs = outputs_trajs[:, :, mask_dict['pad_size']:, :]
                outputs_trajs_classes = outputs_trajs_classes[:, :, mask_dict['pad_size']:, :]
                # 更新掩码字典中的已知预测
                mask_dict['output_known_lbs_bboxes']=(output_known_class, output_known_coord)
                # 构建包含轨迹信息的输出字典
                outs = {
                    'all_cls_scores': outputs_class,
                    'all_bbox_preds': outputs_coord,
                    'dn_mask_dict':mask_dict,
                    'all_traj_preds': outputs_trajs.repeat(outputs_coord.shape[0], 1, 1, 1, 1),
                    'all_traj_cls_scores': outputs_trajs_classes.repeat(outputs_coord.shape[0], 1, 1, 1),
                }
            else:
                # 不启用协作损失时的基础输出
                mask_dict['output_known_lbs_bboxes']=(output_known_class, output_known_coord)
                outs = {
                    'all_cls_scores': outputs_class,
                    'all_bbox_preds': outputs_coord,
                    'dn_mask_dict':mask_dict,
                }
            # 如果预测交通灯状态，添加相关信息
            if self.pred_traffic_light_state:
                output_known_traffic_states = all_traffic_states[:, :, :mask_dict['pad_size'], :]
                outputs_traffic_states = all_traffic_states[:, :, mask_dict['pad_size']:, :]
                mask_dict['output_known_lbs_bboxes']=(output_known_class, output_known_coord, output_known_traffic_states)
                outs.update(dict(dn_mask_dict = mask_dict))
                outs.update(dict(all_traffic_states = outputs_traffic_states))
        else:
            # 没有去噪训练填充时的直接输出
            if self.use_col_loss:
                # 包含轨迹预测的完整输出
                outs = {
                    'all_cls_scores': all_cls_scores,
                    'all_bbox_preds': all_bbox_preds,
                    'dn_mask_dict':None,
                    'all_traj_preds': outputs_trajs.repeat(all_bbox_preds.shape[0], 1, 1, 1, 1),
                    'all_traj_cls_scores': outputs_trajs_classes.repeat(all_bbox_preds.shape[0], 1, 1, 1),
                    }
            else:   
                # 基础检测输出
                outs = {
                    'all_cls_scores': all_cls_scores,
                    'all_bbox_preds': all_bbox_preds,
                    'dn_mask_dict':None,
                }
            # 如果预测交通灯状态，添加到输出中
            if self.pred_traffic_light_state:
                outs.update(dict(all_traffic_states = all_traffic_states))

        # 返回检测结果和VLM记忆特征
        return outs, vlm_memory
    
    def prepare_for_loss(self, mask_dict):
        """
        为损失计算准备去噪组件
        从去噪掩码字典中提取和重组已知目标的预测结果和真实值，用于计算去噪训练损失。
        Args:
            mask_dict: 包含去噪信息的字典，包含已知目标的各种信息
        """
        # 根据是否预测交通灯状态来提取不同的数据
        if self.pred_traffic_light_state:
            # 如果预测交通灯状态，提取包含交通灯信息的输出
            output_known_class, output_known_coord, output_known_traffic_state = mask_dict['output_known_lbs_bboxes']
            # 提取包含交通灯信息的已知真实值
            known_labels, known_bboxs, known_traffic_state, known_traffic_state_mask = mask_dict['known_lbs_bboxes']
        else:
            # 不预测交通灯状态时，只提取基础的分类和坐标信息
            output_known_class, output_known_coord = mask_dict['output_known_lbs_bboxes']
            # 提取基础的已知标签和边界框
            known_labels, known_bboxs = mask_dict['known_lbs_bboxes']
        # 获取映射的已知目标索引并转换为长整型
        map_known_indice = mask_dict['map_known_indice'].long()
        # 获取已知目标索引并转移到CPU（用于索引操作）
        known_indice = mask_dict['known_indice'].long().cpu()
        # 获取批次索引
        batch_idx = mask_dict['batch_idx'].long()
        # 根据已知目标索引获取对应的批次ID
        bid = batch_idx[known_indice]
        # 如果存在已知分类输出，则重新排列张量维度以匹配目标格式
        if len(output_known_class) > 0:
            # 重排列已知分类输出：先转置维度，然后根据批次ID和映射索引选择，最后再转置回来
            output_known_class = output_known_class.permute(1, 2, 0, 3)[(bid, map_known_indice)].permute(1, 0, 2)
            # 重排列已知坐标输出：同样的操作流程
            output_known_coord = output_known_coord.permute(1, 2, 0, 3)[(bid, map_known_indice)].permute(1, 0, 2)
            # 如果预测交通灯状态，同样重排列交通灯输出
            if self.pred_traffic_light_state:
                output_known_traffic_state = output_known_traffic_state.permute(1, 2, 0, 3)[(bid, map_known_indice)].permute(1, 0, 2)
        # 计算目标数量（已知目标索引的元素个数）
        num_tgt = known_indice.numel()
        # 根据是否预测交通灯状态返回不同的结果组合
        if self.pred_traffic_light_state:
            # 返回包含交通灯信息的完整结果
            return known_labels, known_bboxs, known_traffic_state, known_traffic_state_mask, output_known_class, output_known_coord, num_tgt, output_known_traffic_state
        else:
            # 返回基础的结果（不包含交通灯信息）
            return known_labels, known_bboxs, output_known_class, output_known_coord, num_tgt


    def _get_target_single(self,
                           cls_score,
                           bbox_pred,
                           gt_labels,
                           gt_bboxes,
                           gt_attr_labels,
                           traffic_pred=None, 
                           gt_traffic_state=None, 
                           gt_traffic_mask=None,
                           gt_bboxes_ignore=None):
        """"为单个图像计算回归和分类目标。
        使用来自单个解码器层的单个特征级别的输出。
        这是ORION系统中目标分配和采样的核心函数，处理单个样本的目标生成。
        Args:
            cls_score (Tensor): 来自单个解码器层的单个图像的框得分logits。
                形状 [num_query, cls_out_channels]。
            bbox_pred (Tensor): 来自单个解码器层的单个图像的Sigmoid输出，
                具有归一化坐标 (cx, cy, w, h)，形状 [num_query, 4]。
            gt_bboxes (Tensor): 单个图像的真实边界框，
                形状 (num_gts, 4)，格式为 [tl_x, tl_y, br_x, br_y]。
            gt_labels (Tensor): 单个图像的真实类别索引，
                形状 (num_gts, )。
            gt_attr_labels: 真实属性标签，包含轨迹信息。
            traffic_pred: 交通灯预测结果。
            gt_traffic_state: 真实交通灯状态。
            gt_traffic_mask: 交通灯状态的有效性掩码。
            gt_bboxes_ignore (Tensor, optional): 可以忽略的边界框。默认 None。
        Returns:
            tuple[Tensor]: 包含以下内容的单个图像的元组。
                - labels (Tensor): 每个图像的标签。
                - label_weights (Tensor): 每个图像的标签权重。
                - bbox_targets (Tensor): 每个图像的边界框目标。
                - bbox_weights (Tensor): 每个图像的边界框权重。
                - pos_inds (Tensor): 每个图像的采样正样本索引。
                - neg_inds (Tensor): 每个图像的采样负样本索引。
        """

        # 获取预测边界框的数量（查询数量）
        num_bboxes = bbox_pred.size(0)
        # 分配器和采样器的预处理
        # 如果使用协作损失，需要处理轨迹相关数据
        if self.use_col_loss:
            # 提取未来轨迹数据（前 fut_ts*2 列为x,y坐标）
            gt_fut_trajs = gt_attr_labels[:, :self.fut_ts*2]
            # 提取未来轨迹掩码（第 fut_ts*2 列到第 fut_ts*3 列）
            gt_fut_masks = gt_attr_labels[:, self.fut_ts*2:self.fut_ts*3]
            # 获取真实边界框数量和轨迹特征维度
            num_gt_bbox, gt_traj_c = gt_fut_trajs.shape

        # 使用分配器进行目标分配，将预测框与真实框匹配
        # 分配器会根据分类分数、边界框预测和真实标签来计算匹配成本
        assign_result = self.assigner.assign(bbox_pred, cls_score, gt_bboxes,
                                                gt_labels, gt_bboxes_ignore, self.match_costs, self.match_with_velo)
        # 使用采样器从分配结果中采样正负样本
        sampling_result = self.sampler.sample(assign_result, bbox_pred,
                                              gt_bboxes)
        # 获取正样本的索引（与真实目标匹配的预测框）
        pos_inds = sampling_result.pos_inds
        # 获取负样本的索引（背景或未匹配的预测框）
        neg_inds = sampling_result.neg_inds

        # 初始化标签目标
        # 创建标签张量，初始化为背景类（self.num_classes）
        labels = gt_bboxes.new_full((num_bboxes, ),
                                    self.num_classes,
                                    dtype=torch.long)
        # 创建标签权重张量，初始化为1（所有样本权重相等）
        label_weights = gt_bboxes.new_ones(num_bboxes)
        # 创建交通灯状态标签张量，形状为(num_bboxes, 2)，初始化为0
        label_traffic_state = gt_bboxes.new_zeros(num_bboxes,2).to(torch.long)
        # 创建交通灯状态掩码，初始化为False（无效）
        label_traffic_mask =  gt_bboxes.new_zeros(num_bboxes).to(torch.bool)
        # 初始化边界框目标
        # 获取真实边界框的编码大小（特征维度）
        code_size = gt_bboxes.size(1)
        # 创建边界框目标张量，形状与预测相同但只取前 code_size 个特征
        bbox_targets = torch.zeros_like(bbox_pred)[..., :code_size]
        # 创建边界框权重张量，初始化为0
        bbox_weights = torch.zeros_like(bbox_pred)
        # 如果使用协作损失，处理轨迹目标
        if self.use_col_loss:
            # 创建轨迹目标张量，形状为(num_bboxes, gt_traj_c)
            traj_targets = torch.zeros((num_bboxes, gt_traj_c), dtype=torch.float32, device=bbox_pred.device)
            # 创建轨迹权重张量，初始化为0
            traj_weights = torch.zeros_like(traj_targets)
            # 为正样本设置轨迹目标（从对应的真实轨迹中获取）
            traj_targets[pos_inds] = gt_fut_trajs[sampling_result.pos_assigned_gt_inds]
            # 为正样本设置轨迹权重为1.0
            traj_weights[pos_inds] = 1.0

            # 过滤无效的未来轨迹
            # 创建轨迹掩码，用于标记哪些时间步的轨迹是有效的
            traj_masks = torch.zeros_like(traj_targets)  # [num_bboxes, fut_ts*2]
            # 将真实轨迹掩码扩展以匹配x,y坐标：从(num_gt_bbox, fut_ts)到(num_gt_bbox, fut_ts*2)
            gt_fut_masks = gt_fut_masks.unsqueeze(-1).repeat(1, 1, 2).view(num_gt_bbox, -1)  # [num_gt_bbox, fut_ts*2]
            # 为正样本设置轨迹掩码
            traj_masks[pos_inds] = gt_fut_masks[sampling_result.pos_assigned_gt_inds]
            # 将轨迹权重与掩码相乘，只保留有效时间步的权重
            traj_weights = traj_weights * traj_masks

            # 额外的未来时间戳掩码，用于控制预测时间范围
            # 创建未来时间戳掩码，形状为(num_bboxes, fut_ts, 2)
            fut_ts_mask = torch.zeros((num_bboxes, self.fut_ts, 2),
                                    dtype=torch.float32, device=bbox_pred.device)
            # 只为前 valid_fut_ts 个时间步设置为1.0（有效）
            fut_ts_mask[:, :self.valid_fut_ts, :] = 1.0
            # 将掩码重塑为(num_bboxes, fut_ts*2)以匹配轨迹目标的形状
            fut_ts_mask = fut_ts_mask.view(num_bboxes, -1)
            # 将轨迹权重与时间戳掩码相乘，进一步限制有效时间范围
            traj_weights = traj_weights * fut_ts_mask

        # DETR风格的目标分配：为正样本设置真实目标值
        if sampling_result.num_gts > 0:
            # 为正样本设置真实边界框目标
            bbox_targets[pos_inds] = sampling_result.pos_gt_bboxes
            # 为正样本设置边界框权重为1.0
            bbox_weights[pos_inds] = 1.0
            # 为正样本设置真实类别标签
            labels[pos_inds] = gt_labels[sampling_result.pos_assigned_gt_inds]
            # 如果提供了真实交通状态，为正样本设置交通状态目标
            if gt_traffic_state is not None:
                label_traffic_state[pos_inds] = gt_traffic_state[sampling_result.pos_assigned_gt_inds]
                label_traffic_mask[pos_inds] = gt_traffic_mask[sampling_result.pos_assigned_gt_inds]
        # 根据是否使用协作损失返回不同的结果组合
        if self.use_col_loss:
            # 返回包含轨迹信息的完整结果元组
            # 注意：traj_masks被重塑为(-1, fut_ts, 2)并只取x坐标的掩码
            return (labels, label_weights, bbox_targets, label_traffic_state, label_traffic_mask, bbox_weights, traj_targets,
                    traj_weights, traj_masks.view(-1, self.fut_ts, 2)[..., 0],
                    pos_inds, neg_inds)
        else:        
            # 返回不包含轨迹信息的基础结果元组
            return (labels, label_weights, bbox_targets, label_traffic_state, label_traffic_mask, bbox_weights, pos_inds, neg_inds)





    def get_targets(self,
                    cls_scores_list,
                    bbox_preds_list,
                    gt_bboxes_list,
                    gt_labels_list,
                    gt_attr_labels_list,
                    traffic_pred_list, 
                    gt_traffic_state_list, 
                    gt_traffic_mask_list,
                    gt_bboxes_ignore_list=None):
        """"为批次图像计算回归和分类目标。
        使用来自单个解码器层的单个特征级别的输出。
        Args:
            cls_scores_list (list[Tensor]): 来自单个解码器层的每个图像的框得分logits，
                形状为[num_query, cls_out_channels]。
            bbox_preds_list (list[Tensor]): 来自单个解码器层的每个图像的Sigmoid输出，
                具有归一化坐标(cx, cy, w, h)，形状为[num_query, 4]。
            gt_bboxes_list (list[Tensor]): 每个图像的真实边界框，
                形状为(num_gts, 4)，格式为[tl_x, tl_y, br_x, br_y]。
            gt_labels_list (list[Tensor]): 每个图像的真实类别索引，
                形状为(num_gts, )。
            gt_bboxes_ignore_list (list[Tensor], optional): 每个图像可以忽略的边界框。
                默认为None。
        Returns:
            tuple: 包含以下目标的元组。
                - labels_list (list[Tensor]): 所有图像的标签。
                - label_weights_list (list[Tensor]): 所有图像的标签权重。
                - bbox_targets_list (list[Tensor]): 所有图像的边界框目标。
                - bbox_weights_list (list[Tensor]): 所有图像的边界框权重。
                - num_total_pos (int): 所有图像中正样本的数量。
                - num_total_neg (int): 所有图像中负样本的数量。
        """
        # 确保gt_bboxes_ignore_list设置为None，这是当前唯一支持的设置
        assert gt_bboxes_ignore_list is None, \
            'Only supports for gt_bboxes_ignore setting to None.'
        # 获取图像数量
        num_imgs = len(cls_scores_list)
        # 为每个图像创建忽略框列表（全部为None）
        gt_bboxes_ignore_list = [
            gt_bboxes_ignore_list for _ in range(num_imgs)
        ]
        # 如果没有提供交通状态真值，为每个图像创建None列表
        if gt_traffic_state_list is None:
            traffic_pred_list = [None for _ in cls_scores_list]
            gt_traffic_state_list = [None for _ in cls_scores_list]
            gt_traffic_mask_list = [None for _ in cls_scores_list]
        # 如果没有提供属性标签真值，为每个图像创建None列表
        if gt_attr_labels_list is None:
            gt_attr_labels_list = [None for _ in cls_scores_list]
        # 如果启用了协作损失（轨迹预测）
        if self.use_col_loss:
            # 使用multi_apply并行处理所有图像，返回包含轨迹相关目标的完整结果
            (labels_list, label_weights_list, bbox_targets_list, traffic_targets_list, traffic_mask_list,
            bbox_weights_list, traj_targets_list, traj_weights_list,
            gt_fut_masks_list, pos_inds_list, neg_inds_list) = multi_apply(
                self._get_target_single, cls_scores_list, bbox_preds_list,
                gt_labels_list, gt_bboxes_list, gt_attr_labels_list, 
                traffic_pred_list, gt_traffic_state_list, gt_traffic_mask_list, 
                gt_bboxes_ignore_list)
            # 计算所有图像中正样本的总数
            num_total_pos = sum((inds.numel() for inds in pos_inds_list))
            # 计算所有图像中负样本的总数
            num_total_neg = sum((inds.numel() for inds in neg_inds_list))
            # 返回包含轨迹信息的完整目标元组
            return (labels_list, label_weights_list, bbox_targets_list, traffic_targets_list, traffic_mask_list, bbox_weights_list,
                    traj_targets_list, traj_weights_list, gt_fut_masks_list, num_total_pos, num_total_neg)
        else:
            # 不使用协作损失时，只处理基础的检测目标
            (labels_list, label_weights_list, bbox_targets_list, traffic_targets_list, traffic_mask_list,
            bbox_weights_list, pos_inds_list, neg_inds_list) = multi_apply(
                self._get_target_single, cls_scores_list, bbox_preds_list,
                gt_labels_list, gt_bboxes_list, gt_attr_labels_list,
                traffic_pred_list, gt_traffic_state_list, gt_traffic_mask_list, 
                gt_bboxes_ignore_list)
            # 计算所有图像中正样本的总数
            num_total_pos = sum((inds.numel() for inds in pos_inds_list))
            # 计算所有图像中负样本的总数
            num_total_neg = sum((inds.numel() for inds in neg_inds_list))
            # 返回基础的目标元组（不包含轨迹信息）
            return (labels_list, label_weights_list, bbox_targets_list, traffic_targets_list, traffic_mask_list,
                    bbox_weights_list, num_total_pos, num_total_neg)

    def loss_single(self,
                    cls_scores,
                    bbox_preds,
                    gt_bboxes_list,
                    gt_labels_list,
                    traj_preds=None,
                    traj_cls_preds = None,
                    gt_attr_labels_list = None,
                    traffic_preds=None, 
                    gt_traffic_state_list=None,
                    gt_traffic_mask_list=None,
                    gt_bboxes_ignore_list=None):
        """"计算来自单个解码器层的单个特征级别输出的损失函数。
        Args:
            cls_scores (Tensor): 来自单个解码器层的框得分logits，
                对于所有图像。形状 [bs, num_query, cls_out_channels]。
            bbox_preds (Tensor): 来自单个解码器层的Sigmoid输出，
                对于所有图像，具有归一化坐标 (cx, cy, w, h)，
                形状 [bs, num_query, 4]。
            gt_bboxes_list (list[Tensor]): 每个图像的真实边界框，
                形状 (num_gts, 4)，格式为 [tl_x, tl_y, br_x, br_y]。
            gt_labels_list (list[Tensor]): 每个图像的真实类别索引，
                形状 (num_gts, )。
            gt_bboxes_ignore_list (list[Tensor], optional): 每个图像可以
                忽略的边界框。默认 None。
        Returns:
            dict[str, Tensor]: 来自单个解码器层的损失组件字典。
        """
        # 获取批次中的图像数量
        num_imgs = cls_scores.size(0)
        # 将批次的分类分数分解为各个图像的列表
        cls_scores_list = [cls_scores[i] for i in range(num_imgs)]
        # 将批次的边界框预测分解为各个图像的列表
        bbox_preds_list = [bbox_preds[i] for i in range(num_imgs)]
        # 处理交通灯预测列表，如果没有则设为None
        traffic_pred_list = [traffic_preds[i] if traffic_preds is not None else None for i in range(num_imgs) ]

        # 调用get_targets方法获取分类和回归目标
        cls_reg_targets = self.get_targets(cls_scores_list, bbox_preds_list,
                                        gt_bboxes_list, gt_labels_list, gt_attr_labels_list,
                                        traffic_pred_list, gt_traffic_state_list, gt_traffic_mask_list,
                                        gt_bboxes_ignore_list)
        # 根据是否使用协作损失来解包目标结果
        if self.use_col_loss:
            # 使用协作损失时，解包包含轨迹目标的完整结果
            (labels_list, label_weights_list, bbox_targets_list, traffic_targets_list, traffic_mask_list, bbox_weights_list,
            traj_targets_list, traj_weights_list, gt_fut_masks_list,
            num_total_pos, num_total_neg) = cls_reg_targets
        else:  
            # 不使用协作损失时，解包基础目标结果
            (labels_list, label_weights_list, bbox_targets_list, traffic_targets_list, traffic_mask_list, bbox_weights_list,
            num_total_pos, num_total_neg) = cls_reg_targets

        # 将所有图像的标签连接成一个张量
        labels = torch.cat(labels_list, 0)
        # 将所有图像的标签权重连接成一个张量
        label_weights = torch.cat(label_weights_list, 0)
        # 将所有图像的边界框目标连接成一个张量
        bbox_targets = torch.cat(bbox_targets_list, 0)
        # 将所有图像的边界框权重连接成一个张量
        bbox_weights = torch.cat(bbox_weights_list, 0)
        # 如果使用协作损失，连接轨迹相关的目标
        if self.use_col_loss:
            traj_targets = torch.cat(traj_targets_list, 0)
            traj_weights = torch.cat(traj_weights_list, 0)
            gt_fut_masks = torch.cat(gt_fut_masks_list, 0)

        # 计算分类损失
        # 将分类分数重塑为(-1, 类别数)
        cls_scores = cls_scores.reshape(-1, self.cls_out_channels)
        # 构造加权平均因子以匹配官方DETR仓库
        cls_avg_factor = num_total_pos * 1.0 + \
            num_total_neg * self.bg_cls_weight
        # 如果启用同步分类平均因子，进行跨GPU平均
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                cls_scores.new_tensor([cls_avg_factor]))

        # 确保平均因子至少为1，避免除零错误
        cls_avg_factor = max(cls_avg_factor, 1)
        # 计算分类损失
        loss_cls = self.loss_cls(
            cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        # 初始化交通灯和影响损失为0
        loss_traffic = torch.tensor(0.,device=loss_cls.device)
        loss_affect = torch.tensor(0.,device=loss_cls.device)
        # 如果需要预测交通灯状态
        if self.pred_traffic_light_state:
            # 连接所有图像的交通状态标签
            traffic_state_label = torch.cat(traffic_targets_list)
            # 连接所有图像的交通状态掩码
            traffic_state_mask = torch.cat(traffic_mask_list)
            # 重塑交通状态预测为(-1, 特征数)
            traffic_state_pred = traffic_preds.reshape(-1, traffic_preds.shape[-1])
            # 提取交通灯状态标签（第0列）
            traffic_light_label = traffic_state_label[:,0]
            # 提取交通影响目标（第1列）
            traffic_affect_target = traffic_state_label[:,1]
            # 提取交通灯预测（前3列）
            traffic_light_pred = traffic_state_pred[:,:3]
            # 提取交通影响预测（第3列及以后）
            traffic_affect_pred = traffic_state_pred[:,3:]
            # 计算交通状态的平均因子（有效掩码的数量）
            traffic_avg_factor = traffic_state_mask.sum()
            # 如果有有效的交通状态样本
            if traffic_state_mask.sum():
                # 计算交通灯损失（多分类）
                loss_traffic = self.loss_traffic(traffic_light_pred[traffic_state_mask.to(torch.bool)], 
                                    traffic_light_label[traffic_state_mask.to(torch.bool)].to(torch.long), avg_factor=traffic_avg_factor) # multi-class
                # 计算交通影响损失（单分类）
                loss_affect = self.loss_traffic(traffic_affect_pred[traffic_state_mask.to(torch.bool)], 
                                    torch.logical_not(traffic_affect_target[traffic_state_mask.to(torch.bool)]).to(torch.long))  # single-class
                # 将NaN值转换为0
                loss_traffic = torch.nan_to_num(loss_traffic)
                loss_affect = torch.nan_to_num(loss_affect)
            else:
                # 没有有效样本时，设置为虚拟损失（为0）
                loss_traffic = traffic_light_pred.sum() * 0. # dummy loss 
                loss_affect = traffic_light_pred.sum() * 0.

        # 计算所有GPU上真实框的平均数量，用于归一化
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        # 计算回归L1损失
        # 重塑边界框预测为(-1, 特征数)
        bbox_preds = bbox_preds.reshape(-1, bbox_preds.size(-1))
        # 将边界框目标归一化到点云范围
        normalized_bbox_targets = normalize_bbox(bbox_targets, self.pc_range)
        # 检查哪些目标是有效的（非无穷大或NaN）
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
        # 将边界框权重与编码权重相乘
        bbox_weights = bbox_weights * self.code_weights

        # 计算边界框回归损失（只使用前10个特征）
        loss_bbox = self.loss_bbox(
                bbox_preds[isnotnan, :10], normalized_bbox_targets[isnotnan, :10], bbox_weights[isnotnan, :10], avg_factor=num_total_pos)

        # 将NaN值转换为0以确保数值稳定性
        loss_cls = torch.nan_to_num(loss_cls)
        loss_bbox = torch.nan_to_num(loss_bbox)
        # 如果使用协作损失，计算轨迹相关损失
        if self.use_col_loss:
            # 获取最优轨迹预测（从多模态中选择最佳的）
            best_traj_preds = self.get_best_fut_preds(
                traj_preds.reshape(-1, self.fut_mode, self.fut_ts, 2),
                traj_targets.reshape(-1, self.fut_ts, 2), gt_fut_masks)

            # 找到负样本的索引（边界框权重为0的样本）
            neg_inds = (bbox_weights[:, 0] == 0)
            # 获取轨迹分类目标
            traj_labels = self.get_traj_cls_target(
                traj_preds.reshape(-1, self.fut_mode, self.fut_ts, 2),
                traj_targets.reshape(-1, self.fut_ts, 2),
                gt_fut_masks, neg_inds)

            # 计算轨迹回归损失
            loss_traj = self.loss_traj(
                best_traj_preds[isnotnan],
                traj_targets[isnotnan],
                traj_weights[isnotnan],
                avg_factor=num_total_pos)

            # 轨迹学习率热身选项（当前被禁用）
            if False:
                loss_scale_factor = get_traj_warmup_loss_weight(self.epoch, self.tot_epoch)
                loss_traj = loss_scale_factor * loss_traj

            # 计算轨迹分类损失
            # 重塑轨迹分类分数
            traj_cls_scores = traj_cls_preds.reshape(-1, self.fut_mode)
            # 构造加权平均因子以匹配官方DETR仓库
            traj_cls_avg_factor = num_total_pos * 1.0 + \
                num_total_neg * self.traj_bg_cls_weight
            # 如果启用同步分类平均因子，进行跨GPU平均
            if self.sync_cls_avg_factor:
                traj_cls_avg_factor = reduce_mean(
                    traj_cls_scores.new_tensor([traj_cls_avg_factor]))

            # 确保平均因子至少为1
            traj_cls_avg_factor = max(traj_cls_avg_factor, 1)
            # 计算轨迹分类损失
            loss_traj_cls = self.loss_traj_cls(
                traj_cls_scores, traj_labels, label_weights, avg_factor=traj_cls_avg_factor
            )

            # 如果PyTorch版本大于等于1.8，将NaN值转换为0
            if digit_version(TORCH_VERSION) >= digit_version('1.8'):
                loss_traj = torch.nan_to_num(loss_traj)
                loss_traj_cls = torch.nan_to_num(loss_traj_cls)
        else:
            # 不使用协作损失时，设置轨迹损失为0
            loss_traj = torch.zeros_like(loss_cls)
            loss_traj_cls = torch.zeros_like(loss_cls)

        # 返回所有损失组件
        return loss_cls, loss_bbox, loss_traffic, loss_affect, loss_traj, loss_traj_cls
   
    def dn_loss_single(self,
                    cls_scores,
                    bbox_preds,
                    traffic_scores,
                    known_bboxs,
                    known_labels,
                    known_traffic_state, 
                    known_traffic_state_mask,
                    num_total_pos=None):
        """"计算来自单个解码器层的单个特征级别输出的去噪损失函数。
        用于计算去噪训练中已知目标的损失。
        Args:
            cls_scores (Tensor): 来自单个解码器层的框得分logits，
                对于所有图像。形状 [bs, num_query, cls_out_channels]。
            bbox_preds (Tensor): 来自单个解码器层的Sigmoid输出，
                对于所有图像，具有归一化坐标 (cx, cy, w, h)，
                形状 [bs, num_query, 4]。
            traffic_scores (Tensor): 交通灯状态预测分数。
            known_bboxs (Tensor): 已知的边界框目标。
            known_labels (Tensor): 已知的类别标签。
            known_traffic_state (Tensor): 已知的交通状态。
            known_traffic_state_mask (Tensor): 交通状态的有效性掩码。
            num_total_pos (int, optional): 总正样本数量。
        Returns:
            tuple: 包含去噪损失组件的元组。
        """
        # 计算去噪分类损失
        # 重塑分类分数为(-1, 类别数)
        cls_scores = cls_scores.reshape(-1, self.cls_out_channels)
        # 构造加权平均因子，使用特定的公式计算正样本率
        cls_avg_factor = num_total_pos * 3.14159 / 6 * self.split * self.split  * self.split ### positive rate
        # 如果启用同步分类平均因子，进行跨GPU平均
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                cls_scores.new_tensor([cls_avg_factor]))
        # 创建边界框权重（全部为1）
        bbox_weights = torch.ones_like(bbox_preds)
        # 创建标签权重（全部为1）
        label_weights = torch.ones_like(known_labels)
        # 确保平均因子至少为1
        cls_avg_factor = max(cls_avg_factor, 1)
        # 计算去噪分类损失
        loss_cls = self.loss_cls(
            cls_scores, known_labels.long(), label_weights, avg_factor=cls_avg_factor)

        # 初始化交通灯和影响损失为0
        loss_traffic = torch.tensor(0.,device=loss_cls.device)
        loss_affect = torch.tensor(0.,device=loss_cls.device)
        # 如果提供了交通灯分数
        if traffic_scores is not None:
            # 确保交通状态和掩码不为None
            assert known_traffic_state is not None and known_traffic_state_mask is not None
            # 计算交通状态的平均因子（有效掩码的数量）
            traffic_avg_factor = known_traffic_state_mask.sum()
            # 如果有有效的交通状态样本
            if traffic_avg_factor:
                # 计算交通灯损失（除去最后一列）
                loss_traffic = self.loss_traffic(traffic_scores[known_traffic_state_mask.to(torch.bool)][:,:-1], 
                                    known_traffic_state[known_traffic_state_mask.to(torch.bool)][:,0].to(torch.long), avg_factor=traffic_avg_factor)
                # 计算交通影响损失（只使用最后一列）
                loss_affect = self.loss_traffic(traffic_scores[known_traffic_state_mask.to(torch.bool)][:,-1:], 
                                    torch.logical_not(known_traffic_state[known_traffic_state_mask.to(torch.bool)][:,1]).to(torch.long), avg_factor=traffic_avg_factor)
            else:
                # 没有有效样本时，设置为虚拟损失（为0）
                loss_traffic = traffic_scores.sum() * 0. # dummy loss 
                loss_affect = traffic_scores.sum() * 0.
        # 计算所有GPU上真实框的平均数量，用于归一化
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        # 计算去噪回归L1损失
        # 重塑边界框预测为(-1, 特征数)
        bbox_preds = bbox_preds.reshape(-1, bbox_preds.size(-1))
        # 将已知边界框归一化到点云范围
        normalized_bbox_targets = normalize_bbox(known_bboxs, self.pc_range)
        # 检查哪些目标是有效的（非无穷大或NaN）
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)

        # 将边界框权重与编码权重相乘
        bbox_weights = bbox_weights * self.code_weights

        # 计算去噪边界框回归损失（只使用前10个特征）
        loss_bbox = self.loss_bbox(
                bbox_preds[isnotnan, :10], normalized_bbox_targets[isnotnan, :10], bbox_weights[isnotnan, :10], avg_factor=num_total_pos)

        # 将所有损失的NaN值转换为0以确保数值稳定性
        loss_cls = torch.nan_to_num(loss_cls)
        loss_bbox = torch.nan_to_num(loss_bbox)
        loss_traffic = torch.nan_to_num(loss_traffic)
        loss_affect = torch.nan_to_num(loss_affect)
        
        # 返回所有去噪损失，乘以去噪权重
        return self.dn_weight * loss_cls, self.dn_weight * loss_bbox, self.dn_weight * loss_traffic, self.dn_weight * loss_affect
    
    @force_fp32(apply_to=('preds_dicts'))
    def loss(self,
             gt_bboxes_list,
             gt_labels_list,
             preds_dicts,
             gt_attr_labels,
             gt_traffic_state=None,
             gt_traffic_state_mask=None,
             gt_bboxes_ignore=None):
        """"主损失函数。
        计算ORION检测头的所有损失组件，包括分类、回归、轨迹和交通灯损失。
        Args:
            gt_bboxes_list (list[Tensor]): 每个图像的真实边界框，
                形状 (num_gts, 4)，格式为 [tl_x, tl_y, br_x, br_y]。
            gt_labels_list (list[Tensor]): 每个图像的真实类别索引，
                形状 (num_gts, )。
            preds_dicts: 预测结果字典，包含：
                all_cls_scores (Tensor): 所有解码器层的分类分数，
                    形状 [nb_dec, bs, num_query, cls_out_channels]。
                all_bbox_preds (Tensor): 所有解码器层的Sigmoid回归输出。
                    形状 [nb_dec, bs, num_query, 4]，归一化坐标格式 (cx, cy, w, h)。
            gt_attr_labels: 真实属性标签，用于轨迹预测。
            gt_traffic_state: 真实交通灯状态。
            gt_traffic_state_mask: 交通灯状态的有效性掩码。
            gt_bboxes_ignore (list[Tensor], optional): 每个图像可以
                忽略的边界框。默认 None。
        Returns:
            dict[str, Tensor]: 损失组件字典。
        """
        # 确保不支持忽略边界框功能
        assert gt_bboxes_ignore is None, \
            f'{self.__class__.__name__} only supports ' \
            f'for gt_bboxes_ignore setting to None.'

        # 从预测字典中提取分类和回归结果
        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']

        # 获取解码器层数
        num_dec_layers = len(all_cls_scores)
        # 获取设备信息
        device = gt_labels_list[0].device
        # 将真实边界框转换为所需格式（重心 + 其他属性）
        gt_bboxes_list = [torch.cat(
            (gt_bboxes.gravity_center, gt_bboxes.tensor[:, 3:]),
            dim=1).to(device) for gt_bboxes in gt_bboxes_list]

        # 为每个解码器层创建真实边界框列表（所有层使用相同的真实值）
        all_gt_bboxes_list = [gt_bboxes_list for _ in range(num_dec_layers)]
        # 为每个解码器层创建真实标签列表
        all_gt_labels_list = [gt_labels_list for _ in range(num_dec_layers)]
        # 为每个解码器层创建忽略边界框列表（全部为None）
        all_gt_bboxes_ignore_list = [
            gt_bboxes_ignore for _ in range(num_dec_layers)
        ]
        # 处理交通灯状态相关数据
        if self.pred_traffic_light_state:
            # 如果需要预测交通灯状态，提取交通灯预测结果
            all_traffic_preds = preds_dicts['all_traffic_states']
            # 为每个解码器层复制真实交通状态
            all_gt_traffic_state = [gt_traffic_state for _ in range(num_dec_layers)]
            # 为每个解码器层复制交通状态掩码
            all_gt_traffic_mask = [gt_traffic_state_mask for _ in range(num_dec_layers)]
        else:
            # 不预测交通灯状态时，设置为None
            all_traffic_preds = [None for _ in range(num_dec_layers)]
            all_gt_traffic_state = [None for _ in range(num_dec_layers)]
            all_gt_traffic_mask = [None for _ in range(num_dec_layers)]
        # 处理轨迹预测相关数据
        if self.use_col_loss:
            # 如果使用协作损失，提取轨迹预测结果
            all_traj_preds = preds_dicts['all_traj_preds'] # ([6, 4, 1120, 6, 12])
            # 提取轨迹分类分数
            all_traj_cls_scores = preds_dicts['all_traj_cls_scores']# ([6, 4, 1120, 6])
            # 为每个解码器层复制真实属性标签
            all_gt_attr_labels_list = [gt_attr_labels for _ in range(num_dec_layers)]
        else:
            # 不使用协作损失时，设置为None
            all_traj_preds = [None for _ in range(num_dec_layers)]
            all_traj_cls_scores = [None for _ in range(num_dec_layers)]
            all_gt_attr_labels_list = [None for _ in range(num_dec_layers)] 

        # 使用multi_apply并行计算所有解码器层的损失
        # 返回的是每个层的各类损失列表
        losses_cls, losses_bbox, losses_traffic, losses_affect, loss_traj, loss_traj_cls= multi_apply(
            self.loss_single, all_cls_scores, all_bbox_preds,
            all_gt_bboxes_list, all_gt_labels_list, all_traj_preds,
            all_traj_cls_scores,all_gt_attr_labels_list,
            all_traffic_preds, all_gt_traffic_state, all_gt_traffic_mask,
            all_gt_bboxes_ignore_list)

        # 初始化损失字典
        loss_dict = dict()

        # 来自最后一个解码器层的主要损失（用于反向传播）
        loss_dict['loss_cls'] = losses_cls[-1]  # 分类损失
        loss_dict['loss_bbox'] = losses_bbox[-1]  # 边界框回归损失
        # 如果使用协作损失，添加轨迹相关损失
        if self.use_col_loss:
            loss_dict['loss_traj'] = loss_traj[-1]  # 轨迹回归损失
            loss_dict['loss_traj_cls'] = loss_traj_cls[-1]  # 轨迹分类损失

            # 准备规划损失所需的数据
            batch, num_agent = all_traj_preds[-1].shape[:2]
            # 重塑智能体未来轨迹预测：(batch, num_agent, fut_mode, fut_ts, 2)
            agent_fut_preds = all_traj_preds[-1].view(batch, num_agent, self.fut_mode, self.fut_ts, 2)
            # 重塑智能体未来轨迹分类预测：(batch, num_agent, fut_mode)
            agent_fut_cls_preds = all_traj_cls_scores[-1].view(batch, num_agent, self.fut_mode)
        # 如果预测交通灯状态，添加交通灯损失
        if self.pred_traffic_light_state:
            loss_dict['loss_traffic'] = losses_traffic[-1]  # 交通灯状态损失
            loss_dict['loss_affect'] = losses_affect[-1]  # 交通影响损失


        # 来自其他解码器层的损失（用于辅助监督）
        num_dec_layer = 0
        # 遍历除了最后一层以外的所有解码器层
        for loss_cls_i, loss_bbox_i, loss_traffic_i, loss_affect_i in zip(losses_cls[:-1],
                                           losses_bbox[:-1],
                                           losses_traffic[:-1],
                                           losses_affect[:-1],
                                           ):
            # 为每个中间层添加分类损失
            loss_dict[f'd{num_dec_layer}.loss_cls'] = loss_cls_i
            # 为每个中间层添加边界框损失
            loss_dict[f'd{num_dec_layer}.loss_bbox'] = loss_bbox_i
            # 如果预测交通灯状态，添加相关损失
            if self.pred_traffic_light_state:
                loss_dict[f'd{num_dec_layer}.loss_traffic'] = loss_traffic_i
                loss_dict[f'd{num_dec_layer}.loss_affect'] = loss_affect_i
            # 层索引递增
            num_dec_layer += 1
        
        # 处理去噪训练损失
        if preds_dicts['dn_mask_dict'] is not None:
            # 如果存在去噪掩码字典，准备去噪损失所需的数据
            if self.pred_traffic_light_state:
                # 如果预测交通灯状态，提取包含交通信息的数据
                known_labels, known_bboxs, known_traffic_state, known_traffic_state_mask, output_known_class, output_known_coord, num_tgt, output_known_traffic_state = self.prepare_for_loss(preds_dicts['dn_mask_dict'])
            else:
                # 不预测交通灯状态时的基础数据提取
                known_labels, known_bboxs, output_known_class, output_known_coord, num_tgt = self.prepare_for_loss(preds_dicts['dn_mask_dict'])
            # 为每个解码器层复制已知边界框
            all_known_bboxs_list = [known_bboxs for _ in range(num_dec_layers)]
            # 为每个解码器层复制已知标签
            all_known_labels_list = [known_labels for _ in range(num_dec_layers)]
            # 为每个解码器层复制目标数量
            all_num_tgts_list = [
                num_tgt for _ in range(num_dec_layers)
            ]
            # 处理交通灯状态相关数据
            if self.pred_traffic_light_state:
                all_known_traffic_state_list = [known_traffic_state for _ in range(num_dec_layers)]
                all_known_traffic_state_mask_list = [known_traffic_state_mask for _ in range(num_dec_layers)]
            else:
                all_known_traffic_state_list = [None for _ in range(num_dec_layers)]
                all_known_traffic_state_mask_list = [None for _ in range(num_dec_layers)]
                output_known_traffic_state = [None for _ in range(num_dec_layers)]
            # 使用multi_apply计算所有层的去噪损失
            dn_losses_cls, dn_losses_bbox, dn_losses_traffic, dn_losses_affect = multi_apply(
                self.dn_loss_single, output_known_class, output_known_coord, output_known_traffic_state,
                all_known_bboxs_list, all_known_labels_list, all_known_traffic_state_list, all_known_traffic_state_mask_list,
                all_num_tgts_list)
            # 添加最后一层的去噪损失到损失字典
            loss_dict['dn_loss_cls'] = dn_losses_cls[-1]
            loss_dict['dn_loss_bbox'] = dn_losses_bbox[-1]
            if self.pred_traffic_light_state:
                loss_dict['dn_loss_traffic'] = dn_losses_traffic[-1]
                loss_dict['dn_loss_affect'] = dn_losses_affect[-1]
            # 添加中间层的去噪损失
            num_dec_layer = 0
            for loss_cls_i, loss_bbox_i, loss_traffic_i, loss_affect_i in zip(dn_losses_cls[:-1],
                                            dn_losses_bbox[:-1],
                                            dn_losses_traffic[:-1],
                                            dn_losses_affect[:-1]):
                loss_dict[f'd{num_dec_layer}.dn_loss_cls'] = loss_cls_i
                loss_dict[f'd{num_dec_layer}.dn_loss_bbox'] = loss_bbox_i
                if self.pred_traffic_light_state:
                    loss_dict[f'd{num_dec_layer}.dn_loss_traffic'] = loss_traffic_i
                    loss_dict[f'd{num_dec_layer}.dn_loss_affect'] = loss_affect_i
                num_dec_layer += 1
                
        # 处理启用去噪训练但没有掩码字典的情况
        elif self.with_dn:
            # 使用正常的loss_single函数计算去噪损失作为参考
            dn_losses_cls, dn_losses_bbox = multi_apply(
                self.loss_single, all_cls_scores, all_bbox_preds,
                all_gt_bboxes_list, all_gt_labels_list, 
                all_gt_bboxes_ignore_list)
            # 添加无梯度的去噪损失（使用detach()）
            loss_dict['dn_loss_cls'] = dn_losses_cls[-1].detach()
            loss_dict['dn_loss_bbox'] = dn_losses_bbox[-1].detach()     
            num_dec_layer = 0
            # 为中间层添加无梯度的去噪损失
            for loss_cls_i, loss_bbox_i in zip(dn_losses_cls[:-1],
                                            dn_losses_bbox[:-1]):
                loss_dict[f'd{num_dec_layer}.dn_loss_cls'] = loss_cls_i.detach()     
                loss_dict[f'd{num_dec_layer}.dn_loss_bbox'] = loss_bbox_i.detach()     
                num_dec_layer += 1
        # 根据是否使用协作损失返回不同的结果
        if self.use_col_loss:
            # 构建智能体输出结果字典
            agent_outs = {
                    'agent_preds': all_bbox_preds[-1][..., 0:2],  # 智能体位置预测（只取x,y）
                    'agent_fut_preds': agent_fut_preds,  # 智能体未来轨迹预测
                    'agent_score_preds':all_cls_scores[-1].sigmoid(),  # 智能体分类分数（sigmoid后）
                    'agent_fut_cls_preds': agent_fut_cls_preds.sigmoid(),  # 智能体未来轨迹分类分数
                }
            # 返回损失字典和智能体输出
            return loss_dict, agent_outs
        else:
            # 只返回损失字典
            return loss_dict

    @force_fp32(apply_to=('preds_dicts'))
    def get_motion_bboxes(self, preds_dicts, img_metas, rescale=False):
        """从边界框头预测生成包含轨迹信息的边界框。
        与get_bboxes类似，但包含轨迹预测信息。
        Args:
            preds_dicts (tuple[list[dict]]): 预测结果。
            img_metas (list[dict]): 点云和图像的元信息。
            rescale (bool): 是否重新缩放。默认False。
        Returns:
            list[dict]: NMS后的解码边界框、分数、标签和轨迹。
        """
        # 使用边界框编码器解码预测结果
        preds_dicts = self.bbox_coder.decode(preds_dicts)
        # 获取样本数量
        num_samples = len(preds_dicts)

        # 根据环境变量决定分数阈值
        if os.getenv('DEBUG_SHOW_PRED', None) is not None:
            # 调试模式下使用配置的分数阈值
            score_threshold = self.score_threshold
        else:
            # 正常模式下使用零阈值
            score_threshold = 0.
        # 处理不同类型的分数阈值设置
        if isinstance(score_threshold, list):
            # 列表形式：确保长度与类别数相等
            assert len(score_threshold) == self.num_classes, \
                "score_threshold length must = class_names, len class_names: {}".format(self.num_classes)
        elif isinstance(score_threshold, dict):
            # 字典形式：根据距离范围设置不同阈值
            for dist_range, cls_scores_thr in score_threshold.items():
                assert len(cls_scores_thr) == self.num_classes, \
                "dist_range ---> score_threshold length must = class_names, class_names: {}".format(self.num_classes)
        else:
            # 标量形式：为所有类别使用相同阈值
            score_threshold = [score_threshold] * self.num_classes

        # 初始化返回结果列表
        ret_list = []
        # 遍历每个样本进行后处理
        for i in range(num_samples):
            # 获取当前样本的预测结果字典
            preds = preds_dicts[i]
            # 提取边界框预测结果
            bboxes = preds['bboxes']
            # 调整边界框的Z坐标：将中心点Z坐标调整为底面中心（减去高度的一半）
            bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5
            # 使用图像元数据中指定的3D边界框类型包装边界框
            bboxes = img_metas[i]['box_type_3d'](bboxes, bboxes.size(-1))
            # 提取分类置信度分数
            scores = preds['scores']
            # 提取类别标签
            labels = preds['labels']
            # 提取运动轨迹预测（包含未来轨迹信息）
            trajs = preds['trajs']

            # 初始化当前样本的分类别结果存储列表
            cur_bboxes = []  # 存储当前样本各类别的边界框
            cur_labels = []  # 存储当前样本各类别的标签
            cur_scores = []  # 存储当前样本各类别的分数
            cur_trajs = []   # 存储当前样本各类别的轨迹
            # 遍历所有类别，对每个类别单独应用分数阈值过滤
            for cid in range(self.num_classes):
                # 创建当前类别的掩码
                cid_mask = labels == cid
                # 为当前类别创建分数阈值张量（所有元素都是该类别的阈值）
                score_thrs = scores.new_ones(scores.shape) * score_threshold[cid]
                # 创建超过分数阈值的掩码
                score_mask = scores > score_thrs
                # 结合类别掩码和分数掩码，得到最终的有效检测掩码
                mask = cid_mask & score_mask
                # 根据掩码提取当前类别的有效边界框
                cur_bboxes.append(bboxes[mask].tensor)
                # 根据掩码提取当前类别的有效标签
                cur_labels.append(labels[mask])
                # 根据掩码提取当前类别的有效分数
                cur_scores.append(scores[mask])
                # 根据掩码提取当前类别的有效轨迹
                cur_trajs.append(trajs[mask])

            # 将所有类别的边界框拼接成一个张量
            bboxes = torch.cat(cur_bboxes)
            # 将所有类别的分数拼接成一个张量
            scores = torch.cat(cur_scores)
            # 将所有类别的标签拼接成一个张量
            labels = torch.cat(cur_labels)
            # 将所有类别的轨迹拼接成一个张量
            trajs =  torch.cat(cur_trajs)
            # 重新用3D边界框类型包装拼接后的边界框
            bboxes = img_metas[i]['box_type_3d'](bboxes, bboxes.size(-1))

            # 如果启用了类别无关的NMS且处于调试模式
            if self.class_agnostic_nms and os.getenv('DEBUG_SHOW_DIR_PRED', None) is not None:
                # 初始化分数权重张量，为每个检测框分配权重
                score_weight = torch.zeros_like(labels).float()
                # 如果NMS配置是字典形式，包含特定类别和补偿值
                if isinstance(self.class_agnostic_nms, dict):
                    # 获取需要特殊处理的类别列表
                    class_list = self.class_agnostic_nms['classes']
                    # 获取对应的补偿值列表
                    compensate = self.class_agnostic_nms['compensate']
                    # 初始化类别索引列表
                    class_idxes = list()
                    # 创建布尔掩码，标记哪些检测框属于特殊类别
                    mask = torch.zeros_like(labels).bool()
                    # 遍历所有标签，为特殊类别分配补偿权重
                    for i, l in enumerate(labels):
                        # 检查当前标签是否在特殊类别列表中
                        for tgt_label, comp in zip(class_list, compensate):
                            if l == tgt_label:
                                # 为匹配的类别分配补偿权重
                                score_weight[i] = comp
                                break
                    # 为特殊类别创建掩码
                    for l in class_list:
                        # 使用按位或操作合并掩码
                        mask = torch.bitwise_or(mask, labels == l)
                    # 获取需要进行NMS处理的索引
                    class_idxes = torch.where(mask)[0]
                    # 获取不需要NMS处理的索引（直接保留）
                    keep_idxes = torch.where(torch.bitwise_not(mask))[0]
                else:
                    # 如果不是字典形式配置，对所有检测框进行NMS
                    class_idxes = torch.arange(start=0, end=labels.size()[0], step=1, device=labels.device).long()
                    # 没有需要直接保留的索引
                    keep_idxes = None
                # 如果存在需要NMS处理的检测框
                if class_idxes.size()[0]:
                    # 将3D边界框转换为2D鸟瞰图坐标格式用于NMS
                    boxes_for_nms = xywhr2xyxyr(bboxes.bev[class_idxes])
                    # 计算用于NMS的分数（原始分数加上权重补偿）
                    scores_for_nms = scores[class_idxes] + score_weight
                    # 3D检测中的NMS主要用于移除重叠的边界框
                    nms_thr = self.class_agnostic_nms['nms_thr']
                    # 如果NMS阈值是范围形式，随机选择一个值
                    if isinstance(nms_thr, (list, tuple)):
                        min_score, max_score = nms_thr
                        # 在最小值和最大值之间随机选择NMS阈值
                        nms_thr = np.random.rand()*(max_score - min_score) + min_score
                    # 执行GPU加速的非最大值抑制
                    selected = nms_gpu(
                        boxes_for_nms.cuda(),  # 转移到GPU的边界框
                        scores_for_nms.cuda(),  # 转移到GPU的分数
                        thresh=nms_thr,  # NMS阈值
                        pre_maxsize=self.class_agnostic_nms['pre_max_size'],  # NMS前的最大保留数量
                        post_max_size=self.class_agnostic_nms['post_max_size'])  # NMS后的最大保留数量
                    # 合并NMS选择的索引和直接保留的索引
                    if keep_idxes is not None:
                        # 将经过NMS筛选的索引和直接保留的索引合并
                        selected = torch.cat([class_idxes[selected], keep_idxes], 0)
                    else:
                        # 如果没有直接保留的索引，只使用NMS结果
                        selected = class_idxes[selected]
                    # 根据选择的索引更新边界框
                    bboxes = bboxes[selected]
                    # 根据选择的索引更新分数
                    scores = scores[selected]
                    # 根据选择的索引更新标签
                    labels = labels[selected]
                    # 根据选择的索引更新轨迹
                    trajs = trajs[selected]

            ret_list.append([bboxes, scores, labels, trajs])
        return ret_list

    @force_fp32(apply_to=('preds_dicts'))
    def get_bboxes(self, preds_dicts, img_metas, rescale=False):
        """从边界框头预测生成边界框。
        从输出的预测结果中解码并生成最终的检测边界框、分数和标签。
        Args:
            preds_dicts (tuple[list[dict]]): 预测结果字典。
            img_metas (list[dict]): 点云和图像的元信息。
        Returns:
            list[dict]: 经过NMS后解码的边界框、分数和标签。
        """
        # 使用边界框编码器解码预测结果
        preds_dicts = self.bbox_coder.decode(preds_dicts)
        # 获取样本数量
        num_samples = len(preds_dicts)

        # 根据环境变量决定分数阈值设置
        if os.getenv('DEBUG_SHOW_PRED', None) is not None:
            # 调试模式下使用配置的分数阈值
            score_threshold = self.score_threshold
        else:
            # 正常模式下使用零阈值
            score_threshold = 0.
        # 处理不同类型的分数阈值设置
        if isinstance(score_threshold, list):
            # 列表形式：确保长度与类别数相等
            assert len(score_threshold) == self.num_classes, \
                "score_threshold length must = class_names, len class_names: {}".format(self.num_classes)
        elif isinstance(score_threshold, dict):
            # 字典形式：根据距离范围设置不同阈值
            for dist_range, cls_scores_thr in score_threshold.items():
                assert len(cls_scores_thr) == self.num_classes, \
                "dist_range ---> score_threshold length must = class_names, class_names: {}".format(self.num_classes)
        else:
            # 标量形式：为所有类别使用相同阈值
            score_threshold = [score_threshold] * self.num_classes

        # 初始化返回结果列表
        ret_list = []
        # 遍历每个样本进行后处理
        for i in range(num_samples):
            # 获取当前样本的预测结果字典
            preds = preds_dicts[i]
            # 提取边界框预测结果
            bboxes = preds['bboxes']
            # 调整边界框的Z坐标：将中心点Z坐标调整为底面中心（减去高度的一半）
            bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5
            # 使用图像元数据中指定的3D边界框类型包装边界框
            bboxes = img_metas[i]['box_type_3d'](bboxes, bboxes.size(-1))
            # 提取分类置信度分数
            scores = preds['scores']
            # 提取类别标签
            labels = preds['labels']

            # 初始化当前样本的分类别结果存储列表
            cur_bboxes = []  # 存储当前样本各类别的边界框
            cur_labels = []  # 存储当前样本各类别的标签
            cur_scores = []  # 存储当前样本各类别的分数
            # 遍历所有类别，对每个类别单独应用分数阈值过滤
            for cid in range(self.num_classes):
                # 创建当前类别的掩码
                cid_mask = labels == cid
                # 为当前类别创建分数阈值张量（所有元素都是该类别的阈值）
                score_thrs = scores.new_ones(scores.shape) * score_threshold[cid]
                # 创建超过分数阈值的掩码
                score_mask = scores > score_thrs
                # 结合类别掩码和分数掩码，得到最终的有效检测掩码
                mask = cid_mask & score_mask
                # 根据掩码提取当前类别的有效边界框
                cur_bboxes.append(bboxes[mask].tensor)
                # 根据掩码提取当前类别的有效标签
                cur_labels.append(labels[mask])
                # 根据掩码提取当前类别的有效分数
                cur_scores.append(scores[mask])

            # 将所有类别的边界框拼接成一个张量
            bboxes = torch.cat(cur_bboxes)
            # 将所有类别的分数拼接成一个张量
            scores = torch.cat(cur_scores)
            # 将所有类别的标签拼接成一个张量
            labels = torch.cat(cur_labels)
            # 重新用3D边界框类型包装拼接后的边界框
            bboxes = img_metas[i]['box_type_3d'](bboxes, bboxes.size(-1))

            # 如果启用了类别无关的NMS且处于调试模式
            if self.class_agnostic_nms and os.getenv('DEBUG_SHOW_DIR_PRED', None) is not None:
                # 初始化分数权重张量，为每个检测框分配权重
                score_weight = torch.zeros_like(labels).float()
                # 如果NMS配置是字典形式，包含特定类别和补偿值
                if isinstance(self.class_agnostic_nms, dict):
                    # 获取需要特殊处理的类别列表
                    class_list = self.class_agnostic_nms['classes']
                    # 获取对应的补偿值列表
                    compensate = self.class_agnostic_nms['compensate']
                    # 初始化类别索引列表
                    class_idxes = list()
                    # 创建布尔掩码，标记哪些检测框属于特殊类别
                    mask = torch.zeros_like(labels).bool()
                    # 遍历所有标签，为特殊类别分配补偿权重
                    for i, l in enumerate(labels):
                        # 检查当前标签是否在特殊类别列表中
                        for tgt_label, comp in zip(class_list, compensate):
                            if l == tgt_label:
                                # 为匹配的类别分配补偿权重
                                score_weight[i] = comp
                                break
                    # 为特殊类别创建掩码
                    for l in class_list:
                        # 使用按位或操作合并掩码
                        mask = torch.bitwise_or(mask, labels == l)
                    # 获取需要进行NMS处理的索引
                    class_idxes = torch.where(mask)[0]
                    # 获取不需要NMS处理的索引（直接保留）
                    keep_idxes = torch.where(torch.bitwise_not(mask))[0]
                else:
                    # 如果不是字典形式配置，对所有检测框进行NMS
                    class_idxes = torch.arange(start=0, end=labels.size()[0], step=1, device=labels.device).long()
                    # 没有需要直接保留的索引
                    keep_idxes = None
                # 如果存在需要NMS处理的检测框
                if class_idxes.size()[0]:
                    # 将3D边界框转换为2D鸟瞰图坐标格式用于NMS
                    boxes_for_nms = xywhr2xyxyr(bboxes.bev[class_idxes])
                    # 计算用于NMS的分数（原始分数加上权重补偿）
                    scores_for_nms = scores[class_idxes] + score_weight
                    # 3D检测中的NMS主要用于移除重叠的边界框
                    nms_thr = self.class_agnostic_nms['nms_thr']
                    # 如果NMS阈值是范围形式，随机选择一个值
                    if isinstance(nms_thr, (list, tuple)):
                        min_score, max_score = nms_thr
                        # 在最小值和最大值之间随机选择NMS阈值
                        nms_thr = np.random.rand()*(max_score - min_score) + min_score
                    # 执行GPU加速的非最大值抑制
                    selected = nms_gpu(
                        boxes_for_nms.cuda(),  # 转移到GPU的边界框
                        scores_for_nms.cuda(),  # 转移到GPU的分数
                        thresh=nms_thr,  # NMS阈值
                        pre_maxsize=self.class_agnostic_nms['pre_max_size'],  # NMS前的最大保留数量
                        post_max_size=self.class_agnostic_nms['post_max_size'])  # NMS后的最大保留数量
                    # 合并NMS选择的索引和直接保留的索引
                    if keep_idxes is not None:
                        # 将经过NMS筛选的索引和直接保留的索引合并
                        selected = torch.cat([class_idxes[selected], keep_idxes], 0)
                    else:
                        # 如果没有直接保留的索引，只使用NMS结果
                        selected = class_idxes[selected]
                    # 根据选择的索引更新边界框
                    bboxes = bboxes[selected]
                    # 根据选择的索引更新分数
                    scores = scores[selected]
                    # 根据选择的索引更新标签
                    labels = labels[selected]

            # 将当前样本的结果添加到返回列表中
            ret_list.append([bboxes, scores, labels])
        # 返回所有样本的检测结果列表
        return ret_list

    def get_best_fut_preds(self,
             traj_preds,
             traj_targets,
             gt_fut_masks):
        """"从所有模式中选择最佳轨迹预测。
        根据与真实轨迹的位移误差选择最优的轨迹模式。
        Args:
            traj_preds (Tensor): 多模态轨迹预测，形状 (num_box_preds, fut_mode, fut_ts, 2)。
            traj_targets (Tensor): 每个预测框的真实轨迹，形状 (num_box_preds, fut_ts, 2)。
            gt_fut_masks (Tensor): 真实轨迹掩码，形状 (num_box_preds, fut_ts)。

        Returns:
            best_traj_preds (Tensor): 最佳轨迹预测（与真实值位移误差最小），
                形状 (num_box_preds, fut_ts*2)。
        """

        # 计算累积轨迹（从相对位移转换为绝对位置）
        cum_traj_preds = traj_preds.cumsum(dim=-2)
        cum_traj_targets = traj_targets.cumsum(dim=-2)

        # 获取最小预测模式的索引
        # 计算每个模式与真实值之间的距离：(num_box_preds, fut_mode, fut_ts)
        dist = torch.linalg.norm(cum_traj_targets[:, None, :, :] - cum_traj_preds, dim=-1)
        # 应用掩码，将无效时间步的距离设为0
        dist = dist * gt_fut_masks[:, None, :]
        # 只考虑最后一个时间步的距离（最终位置的误差）
        dist = dist[..., -1]
        # 将NaN值设为0以避免数值问题
        dist[torch.isnan(dist)] = dist[torch.isnan(dist)] * 0
        # 找到每个预测框距离最小的模式索引
        min_mode_idxs = torch.argmin(dist, dim=-1).tolist()
        # 创建相应的框索引
        box_idxs = torch.arange(traj_preds.shape[0]).tolist()
        # 根据最优模式索引提取最佳轨迹预测
        best_traj_preds = traj_preds[box_idxs, min_mode_idxs, :, :].reshape(-1, self.fut_ts*2)

        return best_traj_preds

    def get_traj_cls_target(self,
             traj_preds,
             traj_targets,
             gt_fut_masks,
             neg_inds):
        """获取轨迹模式分类目标。
        为轨迹模式分类任务生成目标标签，选择与真实轨迹最接近的预测模式作为正标签。
        Args:
            traj_preds (Tensor): 多模态轨迹预测，形状 (num_box_preds, fut_mode, fut_ts, 2)。
            traj_targets (Tensor): 每个预测框的真实轨迹，形状 (num_box_preds, fut_ts, 2)。
            gt_fut_masks (Tensor): 真实轨迹掩码，形状 (num_box_preds, fut_ts)。
            neg_inds (Tensor): 负样本索引，形状 (num_box_preds,)。

        Returns:
            traj_labels (Tensor): 轨迹分类标签 (num_box_preds,)。
        """

        # 计算累积轨迹（从相对位移转换为绝对位置坐标）
        # 对预测轨迹在时间维度上进行累积求和，得到绝对位置轨迹
        cum_traj_preds = traj_preds.cumsum(dim=-2)
        # 对真实轨迹在时间维度上进行累积求和，得到绝对位置轨迹
        cum_traj_targets = traj_targets.cumsum(dim=-2)

        # 获取与真实轨迹距离最小的预测模式索引
        # 计算每个预测模式与真实轨迹之间的欧几里得距离
        # 形状: (num_box_preds, fut_mode, fut_ts)
        dist = torch.linalg.norm(cum_traj_targets[:, None, :, :] - cum_traj_preds, dim=-1)
        # 应用真实轨迹掩码，将无效时间步的距离设为0
        dist = dist * gt_fut_masks[:, None, :]
        # 只考虑最后一个时间步的距离（最终位置的误差）
        dist = dist[..., -1]
        # 将NaN值替换为0，避免数值计算问题
        dist[torch.isnan(dist)] = dist[torch.isnan(dist)] * 0
        # 找到每个预测框距离最小的模式索引，作为该框的轨迹分类标签
        traj_labels = torch.argmin(dist, dim=-1)
        # 将负样本的轨迹标签设为背景类（self.fut_mode）
        traj_labels[neg_inds] = self.fut_mode

        return traj_labels