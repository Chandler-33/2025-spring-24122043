import os
import torch


class Config:
    """
    BERT 模型实验配置
    """
    # ================= 实验开关 =================
    # 是否开启交叉验证 (PPT要求的鲁棒性测试)
    # 如果设为 True，将运行 5折交叉验证；设为 False，运行单次训练
    do_cross_validation = False
    k_folds = 5
    # ==========================================

    # 模型参数 (Amazon Reviews 是英文数据，必须用 uncased)
    model_name = "bert-base-uncased"
    num_classes = 2
    max_seq_length = 128

    # 训练参数
    batch_size = 16
    learning_rate = 2e-5  # BERT 微调推荐 2e-5 到 5e-5
    num_epochs = 4  # 3-4 个 epoch 通常足够

    # 路径配置
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # 假设数据在 dataset 文件夹
    data_dir = os.path.join(base_dir, "..", "dataset")
    train_path = os.path.join(data_dir, "train.csv")
    dev_path = os.path.join(data_dir, "dev.csv")
    test_path = os.path.join(data_dir, "test.csv")

    # 模型保存路径
    model_save_path = os.path.join(base_dir, "saved_models", "bert_sentiment.pth")

    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 数据加载参数
    max_train_samples = None  # 设为 None 使用全量数据，设为 100 可快速测试
    max_val_samples = None
    max_test_samples = None
    use_weighted_sampler = True  # 开启以解决样本不平衡问题