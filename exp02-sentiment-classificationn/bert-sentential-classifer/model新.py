import torch
import torch.nn as nn
from transformers import AutoModel


class SentimentClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()
        # 加载预训练 BERT (bert-base-uncased)
        self.bert = AutoModel.from_pretrained(config.model_name)
        self.dropout = nn.Dropout(0.1)
        # 分类层：从 hidden_size 映射到 num_classes (2)
        self.classifier = nn.Linear(self.bert.config.hidden_size, config.num_classes)

    def forward(self, input_ids, attention_mask):
        # BERT 前向传播
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)

        # 使用 pooler_output (CLS token 经过全连接层后的向量)，适合做整句分类
        # [batch_size, hidden_size]
        pooled_output = outputs.pooler_output

        x = self.dropout(pooled_output)
        logits = self.classifier(x)

        return logits

    def save_model(self, path):
        torch.save(self.state_dict(), path)

    def load_model(self, path):
        self.load_state_dict(torch.load(path))