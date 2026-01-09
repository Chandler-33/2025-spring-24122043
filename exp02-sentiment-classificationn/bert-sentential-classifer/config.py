import os
import torch


class Config:
    """
    模型配置类，包含所有可配置参数
    """
    # 模型参数
    model_name ="bert-base-uncased"
    max_seq_length = 128
    num_classes = 2  # 分类类别数量，二分类为2
    
    # 训练参数
    batch_size = 16
    learning_rate = 1e-5
    num_epochs = 10
    
    # 路径配置
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "..", "dataset")
    train_path = os.path.join(data_dir, "train.csv")
    dev_path = os.path.join(data_dir, "dev.csv")
    test_path = os.path.join(data_dir, "test.csv")
    model_save_path = os.path.join(base_dir, "saved_models", "sentiment_model.pth")
    max_train_samples = 1024
    max_val_samples = 256
    max_test_samples = 256
    use_weighted_sampler = True
    min_train_size_for_direct_use = 0
    always_rebuild_splits = False
