import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim import AdamW
# 修改：导入 get_linear_schedule_with_warmup
from transformers import BertTokenizer, get_linear_schedule_with_warmup
from config import Config
from dataset import SentimentDataset
from load_data import DataLoader as DataLoaderClass
from model import SentimentClassifier
import torch.nn as nn
import os
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'


def set_hf_mirrors():
    """
    设置Hugging Face镜像，加速模型下载
    """
    # 设置环境变量
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    # 可选的其他镜像
    # os.environ['HF_ENDPOINT'] = 'https://huggingface.tuna.tsinghua.edu.cn'
    # os.environ['HF_ENDPOINT'] = 'https://mirror.sjtu.edu.cn/hugging-face'

    # 设置模型缓存目录（可选）
    os.environ['HF_HOME'] = './hf_cache'


# 设置镜像
set_hf_mirrors()


def evaluate(model, eval_loader, device, criterion):
    """
    评估模型性能

    参数:
        model: 模型对象
        eval_loader: 评估数据加载器
        device: 计算设备（CPU/GPU）

    返回:
        Tuple[float, float]: 平均损失和准确率
    """
    model.eval()
    total_loss = 0
    correct_predictions = 0
    total_predictions = 0

    with torch.no_grad():
        for batch in eval_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)

            _, predictions = torch.max(outputs, dim=1)
            unique, counts = torch.unique(predictions, return_counts=True)
            # print(f"当前 Batch 预测分布: {dict(zip((unique+1).tolist(), counts.tolist()))}")
            correct_predictions += torch.sum(predictions == labels)
            total_predictions += len(labels)
            total_loss += loss.item()

    all_preds = []
    with torch.no_grad():
        for batch in eval_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            outputs = model(input_ids, attention_mask)
            _, predictions = torch.max(outputs, dim=1)
            all_preds.append(predictions.cpu())
    if len(all_preds) > 0:
        pred_vec = torch.cat(all_preds)
        unique, counts = torch.unique(pred_vec, return_counts=True)
        print(f'Pred dist: {dict(zip((unique + 1).tolist(), counts.tolist()))}')
    return total_loss / len(eval_loader), correct_predictions.double() / total_predictions


def train(train_texts, train_labels, val_texts=None, val_labels=None):
    """
    训练模型

    参数:
        train_texts (List[str]): 训练文本列表
        train_labels (List[int]): 训练标签列表
        val_texts (List[str], optional): 验证文本列表
        val_labels (List[int], optional): 验证标签列表

    返回:
        model: 训练好的模型
    """
    # 清理 GPU 缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 加载配置
    config = Config()

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 初始化tokenizer和模型
    tokenizer = BertTokenizer.from_pretrained(config.model_name)
    model = SentimentClassifier(config.model_name, config.num_classes)
    model.to(device)

    # 准备训练数据
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer, config.max_seq_length)
    if config.use_weighted_sampler:
        labels_tensor = torch.tensor(train_labels)
        class_counts = torch.bincount(labels_tensor)
        class_weights = (1.0 / (class_counts.float() + 1e-8))
        sample_weights = class_weights[labels_tensor]
        sampler = WeightedRandomSampler(sample_weights.double(), num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(train_dataset, batch_size=config.batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)

    # 准备验证数据
    if val_texts is not None and val_labels is not None:
        val_dataset = SentimentDataset(val_texts, val_labels, tokenizer, config.max_seq_length)
        val_loader = DataLoader(val_dataset, batch_size=config.batch_size)

    # 优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=config.learning_rate)

    # --- 新增逻辑：设置 Learning Rate Scheduler (Warmup) ---
    # 计算总步数
    total_steps = len(train_loader) * config.num_epochs
    # 预热步数为总步数的 10%
    warmup_steps = int(0.1 * total_steps)
    print(f"Total steps: {total_steps}, Warmup steps: {warmup_steps}")

    # 初始化调度器
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    # -----------------------------------------------------

    # 训练循环
    best_accuracy = 0
    history = {
        'train_acc': [],
        'val_acc': [],
        'train_loss': [],
        'val_loss': []
    }
    for epoch in range(config.num_epochs):
        model.train()
        total_loss = 0
        train_correct = 0
        train_total = 0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            # --- 新增：更新学习率 ---
            scheduler.step()
            # ---------------------

            total_loss += loss.item()
            _, predictions = torch.max(outputs, dim=1)
            train_correct += (predictions == labels).sum().item()
            train_total += labels.size(0)

        avg_train_loss = total_loss / len(train_loader)
        epoch_train_acc = train_correct / train_total

        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(epoch_train_acc)

        print(f'Epoch {epoch + 1}/{config.num_epochs}')
        print(f'Train Loss: {avg_train_loss:.4f} | Train Acc: {epoch_train_acc:.4f}')

        if val_texts is not None and val_labels is not None:
            val_loss, val_accuracy = evaluate(model, val_loader, device, criterion)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_accuracy)

            print(f'Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.4f}')
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                os.makedirs(os.path.dirname(config.model_save_path), exist_ok=True)
                model.save_model(config.model_save_path)

    plot_history(history, config.base_dir)
    return model


def plot_history(history, save_dir):
    """
    绘制训练曲线并保存
    """
    epochs = range(1, len(history['train_acc']) + 1)

    # 创建画布
    plt.figure(figsize=(12, 5))

    # 子图1：准确率 (Accuracy)
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_acc'], 'b-o', label='Training Acc')
    if history['val_acc']:
        plt.plot(epochs, history['val_acc'], 'r-s', label='Validation Acc')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    # 子图2：损失 (Loss)
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_loss'], 'b-o', label='Training Loss')
    if history['val_loss']:
        plt.plot(epochs, history['val_loss'], 'r-s', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # 保存图片
    save_path = os.path.join(save_dir, 'training_curves.png')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"\n训练曲线图已保存至: {save_path}")
    plt.close()  # 关闭画布释放内存


if __name__ == "__main__":
    # 设置Hugging Face镜像
    set_hf_mirrors()

    # 加载配置
    config = Config()

    data_loader = DataLoaderClass(config)
    base_dir = os.path.dirname(os.path.abspath(__file__))


    def resolve(p):
        return os.path.join(base_dir, '..', p)


    train_path = resolve(config.train_path)
    dev_path = resolve(config.dev_path)
    test_path = resolve(config.test_path)
    if not os.path.exists(train_path):
        split_source = dev_path if os.path.exists(dev_path) else test_path
        t_texts, v_texts, te_texts, t_labels, v_labels, te_labels = data_loader.load_and_split_data(split_source,
                                                                                                    file_type='csv',
                                                                                                    test_size=0.2,
                                                                                                    val_size=0.2,
                                                                                                    random_state=42)
        train_texts, train_labels = t_texts, t_labels
        val_texts, val_labels = v_texts, v_labels
    else:
        train_texts, train_labels = data_loader.load_csv(train_path)
        val_texts, val_labels = data_loader.load_csv(dev_path) if os.path.exists(dev_path) else (None, None)
    if os.path.exists(test_path):
        test_texts, test_labels = data_loader.load_csv(test_path)
    else:
        test_texts, test_labels = [], []
    min_required = getattr(config, 'min_train_size_for_direct_use', 100)
    did_rebuild = False
    if getattr(config, 'always_rebuild_splits', False) or (train_texts is not None and len(train_texts) < min_required):
        pool_texts, pool_labels = [], []
        if os.path.exists(dev_path):
            d_texts, d_labels = data_loader.load_csv(dev_path)
            pool_texts += d_texts;
            pool_labels += d_labels
        if os.path.exists(test_path):
            tt_texts, tt_labels = data_loader.load_csv(test_path)
            pool_texts += tt_texts;
            pool_labels += tt_labels
        if len(pool_texts) >= min_required:
            tr_texts, rem_texts, tr_labels, rem_labels = train_test_split(pool_texts, pool_labels, test_size=0.2,
                                                                          random_state=42, stratify=pool_labels)
            va_texts, te_texts, va_labels, te_labels = train_test_split(rem_texts, rem_labels, test_size=0.5,
                                                                        random_state=42, stratify=rem_labels)
            train_texts, train_labels = tr_texts, tr_labels
            val_texts, val_labels = va_texts, va_labels
            test_texts, test_labels = te_texts, te_labels
            did_rebuild = True
    print(f"训练集: {len(train_texts)} 样本")
    print(f"验证集: {len(val_texts) if val_texts is not None else 0} 样本")
    print(f"测试集: {len(test_texts)} 样本")
    if did_rebuild:
        print("已自动合并 dev+test 并进行分层切分以扩大训练集")


    def sample_subset(texts, labels, max_samples):
        if texts is None or labels is None:
            return texts, labels
        if max_samples and len(texts) > max_samples:
            idx = torch.randperm(len(texts))[:max_samples].tolist()
            texts = [texts[i] for i in idx]
            labels = [labels[i] for i in idx]
        return texts, labels


    train_texts, train_labels = sample_subset(train_texts, train_labels, getattr(config, 'max_train_samples', None))
    val_texts, val_labels = sample_subset(val_texts, val_labels, getattr(config, 'max_val_samples', None))
    test_texts, test_labels = sample_subset(test_texts, test_labels, getattr(config, 'max_test_samples', None))
    train(train_texts, train_labels, val_texts, val_labels)