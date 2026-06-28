"""
分类模型模块

复用 HTS-AT Backbone + MoE 混合专家适配器，
替换输出头为分类头，用于猪咳嗽二分类任务。
"""
import torch
import torch.nn as nn

from models.components.htsat import HTSAT_Swin_Transformer
from models.components.utils import interpolate


class HTSAT_Classifier(nn.Module):
    """基于 HTS-AT 的音频分类器
    
    复用 SELD 模型的 HTS-AT 编码器（含 MoE 适配器），
    替换输出头为全局平均池化 + 全连接层分类。
    
    Args:
        cfg: 配置对象
        num_classes: 分类类别数（默认2，猪咳嗽/非猪咳嗽）
        in_channels: 输入通道数（默认1，单通道logmel）
        audioset_pretrain: 是否使用 AudioSet 预训练权重
        pretrained_path: 预训练模型路径
        **kwargs: 传递给 HTSAT_Swin_Transformer 的其他参数
    """
    def __init__(self, cfg, num_classes, in_channels=1, audioset_pretrain=True,
                 pretrained_path=None, **kwargs):
        super().__init__()
        
        data = cfg.data
        mel_bins = cfg.data.n_mels
        cfg_adapt = cfg.adapt
        self.label_res = 0.1
        self.num_classes = num_classes
        self.in_channels = in_channels
        
        # 标量归一化层 - 每个通道一个 BatchNorm2d
        self.scalar = nn.ModuleList([nn.BatchNorm2d(mel_bins) for _ in range(in_channels)])
        
        # 编码器 - HTS-AT Swin Transformer (含 MoE 适配器)
        self.encoder = HTSAT_Swin_Transformer(
            in_channels, mel_bins=mel_bins,
            cfg_adapt=cfg_adapt, **kwargs)
        
        # 分类头 - 全局平均池化 + 全连接层
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(self.encoder.num_features, num_classes)
        )
        
        # 冻结/适配器处理
        if pretrained_path:
            print(f'Loading pretrained model from {pretrained_path}...')
            self.load_ckpts(pretrained_path, audioset_pretrain)
        
        # 根据适配器方法冻结层
        self.freeze_layers_if_needed(cfg_adapt.get('method', ''))
        # 分类头始终可训练
        self.classifier.requires_grad_(True)
    
    def freeze_layers_if_needed(self, adapt_method):
        """根据适配方法冻结模型参数"""
        
        if adapt_method == 'last_layer_only':
            print('\n Last Layer Only: Freezing all layers except the classifier...')
            self.requires_grad_(False)
            for name, param in self.named_parameters():
                if 'classifier' in name:
                    param.requires_grad_(True)
                    print(f'param {name} is trainable')
            return
        
        if adapt_method == 'bitfit':
            print('\n BitFit: Freezing all layers except bias parameters...')
            self.requires_grad_(False)
            for name, param in self.named_parameters():
                if 'bias' in name:
                    param.requires_grad_(True)
                    print(f'param {name} is trainable')
            return
        
        if 'adapter' not in adapt_method:
            return
        
        ADAPTER = False
        self.requires_grad_(False)
        print('\n Freezing the model...')
        
        for name, param in self.named_parameters():
            if 'adapter' in name or 'lora' in name:
                ADAPTER = True
                param.requires_grad_(True)
                print(f'param {name} is trainable')
            if 'bias' in name and adapt_method != 'adapter_frozen_bias':
                param.requires_grad_(True)
                print(f'param {name} is trainable')
        
        if adapt_method == 'mono_adapter' and not ADAPTER:
            print('No adapter found, all parameters are trainable')
            self.requires_grad_(True)
    
    def load_ckpts(self, pretrained_path, audioset_pretrain=True):
        """加载预训练权重
        
        支持两种模式：
        1. AudioSet 预训练权重（原始 HTS-AT checkpoint）
        2. SELD 预训练权重（mACCDOA checkpoint）
        """
        if audioset_pretrain:
            print('正在加载 AudioSet 预训练模型...')
            htsat_ckpts = torch.load(pretrained_path, map_location='cpu')['state_dict']
            htsat_ckpts = {k.replace('sed_model.', ''): v for k, v in htsat_ckpts.items()}
            
            for key, value in self.encoder.state_dict().items():
                try:
                    if key == 'patch_embed.proj.weight':
                        paras = htsat_ckpts[key].repeat(1, self.in_channels, 1, 1) / self.in_channels
                        value.data.copy_(paras)
                    elif 'tscam_conv' not in key and 'head' not in key and 'adapter' not in key:
                        value.data.copy_(htsat_ckpts[key])
                    else:
                        print(f'跳过 {key}...')
                except:
                    print(f'{key} 加载失败，跳过...')
            
            for ich in range(self.in_channels):
                try:
                    self.scalar[ich].weight.data.copy_(htsat_ckpts['bn0.weight'])
                    self.scalar[ich].bias.data.copy_(htsat_ckpts['bn0.bias'])
                    self.scalar[ich].running_mean.copy_(htsat_ckpts['bn0.running_mean'])
                    self.scalar[ich].running_var.copy_(htsat_ckpts['bn0.running_var'])
                    self.scalar[ich].num_batches_tracked.copy_(htsat_ckpts['bn0.num_batches_tracked'])
                except:
                    print(f'scalar[{ich}] 加载失败，跳过...')
        else:
            print('正在加载 SELD 预训练模型...')
            ckpt = torch.load(pretrained_path, map_location='cpu')['state_dict']
            ckpt = {k.replace('net.', ''): v for k, v in ckpt.items()}
            ckpt = {k.replace('_orig_mod.', ''): v for k, v in ckpt.items()}
            
            for idx, (key, value) in enumerate(self.state_dict().items()):
                if key.startswith(('classifier.', 'fc.', 'head.', 'tscam_conv.')) or 'lora' in key or 'adapter' in key:
                    print(f'{idx+1}/{len(self.state_dict())}: 跳过 {key}...')
                else:
                    try:
                        if key in ckpt:
                            value.data.copy_(ckpt[key])
                        elif key.replace('encoder.', '') in ckpt:
                            # 尝试去掉 encoder. 前缀匹配
                            value.data.copy_(ckpt[key.replace('encoder.', '')])
                        else:
                            # 尝试在 encoder. 前缀下匹配
                            encoder_key = 'encoder.' + key.replace('encoder.', '')
                            if encoder_key in ckpt:
                                value.data.copy_(ckpt[encoder_key])
                            else:
                                print(f'{idx+1}: {key} 未找到对应权重，跳过...')
                    except Exception as e:
                        print(f'{idx+1}: {key} 加载失败: {e}')
    
    def forward(self, x):
        """
        Args:
            x: 输入特征 [B, C, T, F] (batch, channels, time, freq/mel_bins)
        
        Returns:
            dict: {'classification': logits} where logits shape is [B, num_classes]
        """
        B, C, T, F = x.shape
        
        # 标量归一化
        x = x.transpose(1, 3)  # [B, F, T, C]
        for nch in range(x.shape[-1]):
            x[..., [nch]] = self.scalar[nch](x[..., [nch]])
        x = x.transpose(1, 3)  # [B, C, T, F]
        
        # 编码器提取特征 [B, C_feat, T', F']
        x = self.encoder(x)
        
        # 分类头
        logits = self.classifier(x)  # [B, num_classes]
        
        return {
            'classification': logits,
        }
