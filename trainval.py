import argparse
from utils.config import get_exp_config, print_arguments
import os
import json

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='LMTrajectory Training and Evaluation')

    # 基本参数
    parser.add_argument('--cfg', default="./config/config.json", type=str, help="Config file path.")
    parser.add_argument('--dataset', default="eth", type=str,
                        help="Dataset name.", choices=["eth", "hotel", "univ", "zara1", "zara2"])
    parser.add_argument('--tag', default="LMTraj", type=str, help="Personal tag for the model.")
    parser.add_argument('--test', default=False, action='store_true', help="Evaluation mode.")

    parser.add_argument('--training_mode', default="ego", type=str,
                        choices=["neighbor", "ego"],  # 移除joint选项
                        help="Training mode: neighbor or ego")

    parser.add_argument('--neighbor_model_path', default="", type=str,
                        help="Path to pre-trained neighbor model")

    parser.add_argument('--set', nargs='*', default=[],
                        help="Set additional configuration values as key=value pairs")

    args = parser.parse_args()

    print("===== Command Line Arguments =====")
    print_arguments(vars(args))

    print("===== Configurations =====")
    cfg = get_exp_config(args.cfg)

    # 应用命令行参数设置
    for setting in args.set:
        key, value = setting.split('=', 1)
        # 尝试转换为适当的数据类型
        if value.lower() == 'true':
            value = True
        elif value.lower() == 'false':
            value = False
        elif value.isdigit():
            value = int(value)
        else:
            try:
                value = float(value)
            except ValueError:
                pass  # 保留为字符串

        # 特殊处理路径参数
        if key in ["neighbor_model_path"] and value:
            # 确保路径存在
            if not os.path.exists(value):
                print(f"Warning: Path '{value}' does not exist for key '{key}'")

        setattr(cfg, key, value)

    # 应用主要参数
    cfg.dataset_name = args.dataset
    cfg.checkpoint_name = args.tag
    cfg.training_mode = args.training_mode

    # 应用邻居模型路径
    if args.neighbor_model_path:
        cfg.neighbor_model_path = args.neighbor_model_path
    elif not hasattr(cfg, 'neighbor_model_path'):
        cfg.neighbor_model_path = ""  # 确保属性存在

    print_arguments(cfg.__dict__)

    # 创建检查点目录
    os.makedirs(os.path.join(cfg.checkpoint_path, cfg.checkpoint_name), exist_ok=True)


    if not args.test:
    # 保存完整配置
        config_save_path = os.path.join(cfg.checkpoint_path, cfg.checkpoint_name, "config.json")
        with open(config_save_path, 'w') as f:
            json.dump(cfg.__dict__, f, indent=2)
        print(f"Full configuration saved to {config_save_path}")

    if not args.test:
        # 训练阶段
        print(f"\n===== Starting Training ({cfg.training_mode} mode) =====")
        from model.trainval_accelerator import trainval

        trainval(cfg)
    else:
        # 评估阶段
        print("\n===== Starting Evaluation =====")
        from model.eval_accelerator import test

        test(cfg)