import argparse
import sys
from pathlib import Path


def _setup_path():
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "src"))


def main():
    _setup_path()

    import process
    import train
    import evaluate
    import predict

    parser = argparse.ArgumentParser(description="Project entry point")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("process", help="Preprocess dataset")
    subparsers.add_parser("train", help="Train model")
    subparsers.add_parser("evaluate", help="Evaluate model")

    predict_parser = subparsers.add_parser("predict", help="Run prediction")
    predict_parser.add_argument("--text", default=None, help="Single text to predict")

    args = parser.parse_args()

    if args.command == "process":
        process.process()
        return
    if args.command == "train":
        train.train()
        return
    if args.command == "evaluate":
        evaluate.run_evaluate()
        return
    if args.command == "predict":
        if args.text:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            import config
            import torch

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            tokenizer = AutoTokenizer.from_pretrained("bert-base-chinese")
            model = AutoModelForSequenceClassification.from_pretrained(
                config.MODELS_DIR
            ).to(device)
            result = predict.predict(args.text, model, tokenizer, device)
            print(result)
        else:
            predict.run_predict()


if __name__ == "__main__":
    main()
