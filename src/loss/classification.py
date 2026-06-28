"""
分类任务的损失函数模块

支持硬标签（整数）和软标签（Mixup 概率分布）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Losses(object):
    """分类任务损失函数
    
    当标签为整数时，直接使用标准 CrossEntropyLoss；
    当标签为 one-hot 软标签（Mixup 产生）时，使用 KL 散度等价公式。
    """
    def __init__(self, loss_fn='ce', loss_type='loss_all', num_classes=2):
        super().__init__()
        
        self.loss_type = loss_type
        self.loss_fn = loss_fn
        self.num_classes = num_classes
        
        if loss_fn == 'ce':
            self.name = 'loss_CE'
        elif loss_fn == 'bce':
            self.losses = nn.BCEWithLogitsLoss()
            self.name = 'loss_BCE'
        else:
            raise ValueError(f'不支持的损失函数: {loss_fn}')
        
        self.names = [self.name]
        self.loss_dict_keys = ['loss_all', 'loss_cls']
    
    def soft_cross_entropy(self, logits, soft_targets):
        """对软标签计算交叉熵（等价于 KL 散度 + 常数）
        
        Args:
            logits: [B, C] 未经 softmax 的预测
            soft_targets: [B, C] 概率分布（每行求和为1）
        Returns:
            标量 loss
        """
        log_probs = F.log_softmax(logits, dim=-1)
        loss = -(soft_targets * log_probs).sum(dim=-1).mean()
        return loss
    
    def __call__(self, pred, target):
        """
        Args:
            pred: dict，包含 'classification' 键，值为 logits [B, num_classes]
            target: dict，包含 'class_label' 键:
                    - 硬标签: [B] 整数类别索引
                    - 软标签: [B, num_classes] one-hot 概率分布 (Mixup 产生)
        """
        logits = pred['classification']    # [B, num_classes]
        labels = target['class_label']     # [B] 或 [B, num_classes]
        
        if self.loss_fn == 'ce':
            if labels.dim() == 1:
                # 硬标签（整数），使用标准 CE
                loss = F.cross_entropy(logits, labels.long())
            else:
                # 软标签（Mixup 产生的概率分布）
                loss = self.soft_cross_entropy(logits, labels)
        elif self.loss_fn == 'bce':
            loss = self.losses(logits, labels.float())
        
        losses_dict = {
            'loss_all': loss,
            'loss_cls': loss,
        }
        return losses_dict
