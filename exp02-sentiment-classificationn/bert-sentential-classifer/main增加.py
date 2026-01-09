import warnings

warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
# 【关键修改1】给 PyTorch 的 DataLoader 起个别名，防止冲突
from torch.utils.data import DataLoader as TorchDataLoader, WeightedRandomSampler
from torch.optim import AdamW
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
import numpy as np
import os

# 导入你的配置和模型（根据你之前的重命名）
from config新 import Config
from model新 import SentimentClassifier
# 【关键修改2】保留你自己的 DataLoader 名字
from load_data import DataLoader

# 设置 HF 镜像 (可选)
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'


def evaluate(model, eval_loader, device, criterion):
    """
    全面评估：Loss, Acc, F1, AUC, Confusion Matrix
    """
    model.eval()
    total_loss = 0

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in eval_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy()[:, 1])

    avg_loss = total_loss / len(eval_loader)

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='binary')
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.5
    cm = confusion_matrix(all_labels, all_preds)

    return avg_loss, acc, f1, auc, cm


def train_epoch(model, train_loader, optimizer, scheduler, device, criterion):
    model.train()
    total_loss = 0

    for batch in train_loader:
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids, attention_mask)
        loss = criterion(outputs, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


def run_training_session(config, train_texts, train_labels, val_texts, val_labels, fold_index=None):
    # 1. 初始化 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    # 2. 构建 Dataset (这里需要引用 dataset.py 里的 SentimentDataset)
    # 确保你导入了 SentimentDataset，如果报错把这行加到顶部：from dataset import SentimentDataset
    from dataset import SentimentDataset
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer, config.max_seq_length)
    val_dataset = SentimentDataset(val_texts, val_labels, tokenizer, config.max_seq_length)

    # 3. 构建 DataLoader
    targets = torch.tensor(train_labels)
    class_count = torch.bincount(targets)
    class_weights = 1.0 / (class_count.float() + 1e-6)
    sample_weights = class_weights[targets]

    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    # 【关键修改3】这里使用 TorchDataLoader (即 PyTorch 的加载器)
    train_loader = TorchDataLoader(train_dataset, batch_size=config.batch_size, sampler=sampler)
    val_loader = TorchDataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    # 4. 初始化模型
    model = SentimentClassifier(config)
    model.to(config.device)

    # 5. 优化器
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(config.device))
    optimizer = AdamW(model.parameters(), lr=config.learning_rate)
    total_steps = len(train_loader) * config.num_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    print(f"开始训练 {'(Fold ' + str(fold_index + 1) + ')' if fold_index is not None else ''}...")

    best_val_f1 = 0
    best_metrics = {}

    for epoch in range(config.num_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, config.device, criterion)
        val_loss, val_acc, val_f1, val_auc, val_cm = evaluate(model, val_loader, config.device, criterion)

        print(
            f"Epoch {epoch + 1}/{config.num_epochs} | Loss: {train_loss:.4f} | Val F1: {val_f1:.4f} | Val Acc: {val_acc:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_metrics = {'acc': val_acc, 'f1': val_f1, 'auc': val_auc, 'cm': val_cm}

            if fold_index is None:
                os.makedirs(os.path.dirname(config.model_save_path), exist_ok=True)
                model.save_model(config.model_save_path)
                print(f"  --> 保存最佳模型 (F1: {val_f1:.4f})")
                print(f"  --> 混淆矩阵:\n{val_cm}")

    return best_metrics


def run_cross_validation(config, texts, labels):
    skf = StratifiedKFold(n_splits=config.k_folds, shuffle=True, random_state=42)
    texts = np.array(texts)
    labels = np.array(labels)

    metrics_history = {'acc': [], 'f1': [], 'auc': []}

    print(f"\n====== 启动 {config.k_folds} 折交叉验证 ======")

    for fold, (train_idx, val_idx) in enumerate(skf.split(texts, labels)):
        train_fold_texts = texts[train_idx].tolist()
        train_fold_labels = labels[train_idx].tolist()
        val_fold_texts = texts[val_idx].tolist()
        val_fold_labels = labels[val_idx].tolist()

        metrics = run_training_session(config, train_fold_texts, train_fold_labels, val_fold_texts, val_fold_labels,
                                       fold_index=fold)

        metrics_history['acc'].append(metrics['acc'])
        metrics_history['f1'].append(metrics['f1'])
        metrics_history['auc'].append(metrics['auc'])

    print("\n====== 交叉验证最终结果 ======")
    print(f"平均 Accuracy: {np.mean(metrics_history['acc']):.4f}")
    print(f"平均 F1-score: {np.mean(metrics_history['f1']):.4f}")
    print(f"平均 AUC-ROC:  {np.mean(metrics_history['auc']):.4f}")


if __name__ == "__main__":
    config = Config()

    # 【关键修改4】这里使用你自己的 DataLoader 来读取 CSV
    loader = DataLoader(config)

    # 自动处理数据路径
    if os.path.exists(config.train_path):
        train_texts, train_labels = loader.load_csv(config.train_path)
        val_texts, val_labels = loader.load_csv(config.dev_path) if os.path.exists(config.dev_path) else ([], [])
        test_texts, test_labels = loader.load_csv(config.test_path) if os.path.exists(config.test_path) else ([], [])
    else:
        print("未找到预处理数据，正在尝试从原始数据切分...")
        try:
            # 假设你的原始大文件路径在 dataset/test.csv (请确认 config.test_path 指向正确的大文件)                       abels, test_labels = loader.load_and_split_data(
                split_source, file_type='csv')
        except Exception as e:
            print(f"数据加载错误: {e}")
            print("请检查 my_config.py 中的路径配置")
            exit(1)

    if config.max_train_samples:
        train_texts = train_texts[:config.max_train_samples]
        train_labels = train_labels[:config.max_train_samples]

    if config.do_cross_validation:
        all_texts = train_texts + val_texts
        all_labels = train_labels + val_labels
        run_cross_validation(config, all_texts, all_labels)
    else:
        print("====== 开始标准训练 ======")
        run_training_session(config, train_texts, train_labels, val_texts, val_labels)

        if test_texts:
            print("\n====== 在测试集上评估 ======")
            model = SentimentClassifier(config)
            model.load_model(config.model_save_path)
            model.to(config.device)

            tokenizer = AutoTokenizer.from_pretrained(config.model_name)
            if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
            # 这里也需要 import SentimentDataset
            from dataset import SentimentDataset

            test_dataset = SentimentDataset(test_texts, test_labels, tokenizer, config.max_seq_length)

            # 【关键修改5】这里也必须用 TorchDataLoader
            test_loader = TorchDataLoader(test_dataset, batch_size=config.batch_size)

            criterion = nn.CrossEntropyLoss()
            loss, acc, f1, auc, cm = evaluate(model, test_loader, config.device, criterion)
            print(f"Test F1: {f1:.4f}")
            print(f"Test AUC: {auc:.4f}")
            print(f"Confusion Matrix:\n{cm}")