import os
import json
import glob
import argparse
import sentencepiece as spm
from tqdm import tqdm
from transformers import T5Tokenizer


def main():
    parser = argparse.ArgumentParser(description='轨迹分词器训练脚本')
    parser.add_argument('--config', default="config.json", type=str, help="配置文件路径")
    parser.add_argument('--dataset', default=None, type=str, help="数据集名称，多个用逗号分隔或使用'all'")
    parser.add_argument('--model', default="bpe", type=str, help="分词器模型类型 ('char', 'word', 'unigram', 'bpe')")
    parser.add_argument('--metric', default=None, type=str, help="坐标系统类型 ('pixel', 'meter')")
    parser.add_argument('--obs_len', default=8, type=int, help="观测长度")
    parser.add_argument('--pred_len', default=12, type=int, help="预测长度")
    args = parser.parse_args()

    # 加载配置文件
    with open(args.config, "r") as f:
        config = json.load(f)

    # 处理数据集参数
    datasets = []
    if args.dataset:
        if args.dataset.lower() == "all":
            datasets = ["eth", "hotel", "univ", "zara1", "zara2"]
        else:
            datasets = [ds.strip() for ds in args.dataset.split(",")]
    else:
        if isinstance(config["dataset"]["name"], list):
            datasets = config["dataset"]["name"]
        else:
            datasets = [config["dataset"]["name"]]

    # 处理坐标系统参数
    metric = args.metric if args.metric else config["dataset"]["metric"]

    # 处理观测和预测长度
    obs_len = args.obs_len if args.obs_len else config["dataset"]["obs_len"]
    pred_len = args.pred_len if args.pred_len else config["dataset"]["pred_len"]

    # 创建分词器输出目录
    tokenizer_basedir = "./checkpoint/tokenizer/"
    os.makedirs(tokenizer_basedir, exist_ok=True)

    # 处理每个数据集
    for dataset in datasets:
        print(f"\n处理数据集: {dataset}, 坐标系统: {metric}")

        # 构造输出文件名
        filename = f"trajectoryspiece-{dataset}-{metric}-{args.model}"

        # 查找预处理文件
        pattern = f"./datasets/preprocessed/{dataset}-train-{obs_len}-{pred_len}-{metric}-*.json"
        preprocessed_files = glob.glob(pattern)

        if not preprocessed_files:
            print(f"警告: 未找到匹配的预处理文件: {pattern}")
            continue

        print(f"找到预处理文件: {len(preprocessed_files)} 个")

        # 创建输出文件路径
        output_file = os.path.join(tokenizer_basedir, f"{dataset}-data-{obs_len}-{pred_len}-{metric}.txt")

        # 从所有预处理文件中提取轨迹数据
        if not os.path.exists(output_file):
            with open(output_file, 'w', encoding='utf-8') as f_out:
                for file_path in tqdm(preprocessed_files, desc=f"处理 {dataset} 数据"):
                    with open(file_path) as f_in:
                        for line in tqdm(f_in, desc=f"读取 {os.path.basename(file_path)}", leave=False):
                            json_data = json.loads(line)

                            # 处理观测轨迹
                            obs_traj = json_data.get("obs_traj")
                            if obs_traj:
                                # 根据坐标精度格式化
                                if metric == "pixel":
                                    obs_str = " ".join([f"{x:.1f},{y:.1f}" for x, y in obs_traj])
                                else:
                                    obs_str = " ".join([f"{x:.2f},{y:.2f}" for x, y in obs_traj])
                                f_out.write(obs_str + '\n')

                            # 处理预测轨迹
                            pred_traj = json_data.get("pred_traj")
                            if pred_traj:
                                if metric == "pixel":
                                    pred_str = " ".join([f"{x:.1f},{y:.1f}" for x, y in pred_traj])
                                else:
                                    pred_str = " ".join([f"{x:.2f},{y:.2f}" for x, y in pred_traj])
                                f_out.write(pred_str + '\n')

        # 训练分词器
        print(f"训练 {args.model} 分词器...")
        spm.SentencePieceTrainer.train(
            input=output_file,
            model_prefix=os.path.join(tokenizer_basedir, filename),
            vocab_size=config.get("vocab_size", 1224),
            unk_id=3,
            bos_id=1,
            eos_id=2,
            pad_id=0,
            control_symbols="[PAD],[UNK],[CLS],[SEP],[MASK]",
            model_type=args.model,
            train_extremely_large_corpus=True,
            character_coverage=1.0,
        )

        # 加载并验证分词器
        vocab_file = os.path.join(tokenizer_basedir, filename + ".model")
        sp_model = spm.SentencePieceProcessor()
        sp_model.Load(vocab_file)
        print(f"词汇表大小: {sp_model.vocab_size()}")

        # 创建分词器信息文件
        from sentencepiece import sentencepiece_model_pb2
        m = sentencepiece_model_pb2.ModelProto()
        with open(vocab_file, 'rb') as f:
            m.ParseFromString(f.read())

        with open(vocab_file.replace(".model", ".info"), 'w', encoding='utf-8') as f:
            f.write("# trainer_spec\n")
            f.write(m.trainer_spec.__repr__())
            f.write("# normalizer_spec\n")
            f.write(m.normalizer_spec.__repr__())
            f.write("# pieces\n")
            for piece in m.pieces:
                f.write(piece.piece + '\n')

        # 创建Hugging Face分词器
        tokenizer = T5Tokenizer(vocab_file=vocab_file)
        tokenizer.save_pretrained(os.path.join(tokenizer_basedir, filename))

        print(f"分词器已保存到: {os.path.join(tokenizer_basedir, filename)}")

    print("分词器训练完成!")


if __name__ == "__main__":
    main()