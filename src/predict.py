import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

import config

def predict_batch(model,inputs):
    model.eval()
    with torch.no_grad():
        output = model(**inputs)
        logits = output.logits
    result = torch.argmax(logits, dim=1)

    return result.tolist()


def predict(text,model,tokenizer,device):

    # 1.处理输入
    inputs = tokenizer(text,padding='max_length',truncation = True,max_length =  config.SEQ_LEN,return_tensors="pt")


    # 2.预测逻辑

    inputs = {k:v.to(device) for k, v in inputs.items()}

    batch_result = predict_batch(model,inputs)

    return batch_result[0]


def run_predict():
    # 1.确定设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    # 3.分词器
    tokenizer = AutoTokenizer.from_pretrained(config.PRE_TRAINED_DIR / 'bert-base-chinese')

    # 4.模型
    model = AutoModelForSequenceClassification.from_pretrained(config.MODELS_DIR).to(device)
    print("模型加载成功")





    print("欢迎情感分析模型（输入q或者quit退出)")
    while True:
        user_input = input(">")
        if user_input in ['q','quit']:
            break
        if user_input == '':
            print("请输入具体内容")
            continue
        result = predict(user_input,model,tokenizer,device)
        if result == 1:
            print("正向")
        else:
            print("负向")



if __name__ == '__main__':
    run_predict()