import torch
from torch.utils.tensorboard import SummaryWriter
import time

from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification

import config
from dataset import get_dataloader


def train_one_epoch(model, dataloader, optimizer, device):
    total_loss = 0
    model.train()
    for batch in tqdm(dataloader,desc='训练'):
        
        inputs = {k:v.to(device) for k,v in batch.items()}
        outputs = model(**inputs)

        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        total_loss += loss.item()
    return total_loss / len(dataloader)





def train():
    # 1.设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2.数据
    dataloader = get_dataloader()


    # 3.模型
    model = AutoModelForSequenceClassification.from_pretrained(config.PRE_TRAINED_DIR/'bert-base-chinese').to(device)


    # 4.优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    #5.TensorBoard Writer
    writer = SummaryWriter(log_dir=config.LOGS_DIR / time.strftime("%Y-%m-%d-%H-%M-%S"))


    best_loss = float("inf")
    for epoch in range(1,config.EPOCHS + 1):
        print(f'========== Epoch {epoch} ==========')
        loss = train_one_epoch(model, dataloader,  optimizer, device)
        print(f'Loss: {loss:.4f}')

        # 记录到TensorBoard
        writer.add_scalar('Loss/train', loss, epoch)

        if loss < best_loss:
            best_loss = loss
            model.save_pretrained(config.MODELS_DIR)
            print("保存模型")

    writer.close()




if __name__ == '__main__':
    train()