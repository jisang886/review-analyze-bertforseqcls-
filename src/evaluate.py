import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification

from src import config
from dataset import get_dataloader
from predict import predict_batch


def evaluate(model, test_dataloader, device):
    total_count = 0
    correct_count = 0

    for inputs in tqdm(test_dataloader,desc="评估"):
        labels = inputs.pop('labels').tolist()
        inputs = {k:v.to(device) for k, v in inputs.items()}

        batch_result = predict_batch(model, inputs)

        for result, target in zip(batch_result, labels):
            if result == target:
                correct_count += 1
            total_count += 1

    return correct_count / total_count


def run_evaluate():
    # 1.确定设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    # 2.模型
    model = AutoModelForSequenceClassification.from_pretrained(config.MODELS_DIR).to(device)
    print("模型加载成功")

    # 3.评估数据集
    test_dataloader = get_dataloader()

    # 4.评估逻辑
    acc = evaluate(model, test_dataloader, device)
    print("评估结果")
    print(f"acc: {acc}")


if __name__ == '__main__':
    run_evaluate()