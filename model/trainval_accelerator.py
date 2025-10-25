import os
import sys
import json
import gc
# 获取当前脚本的绝对路径
current_script_path = os.path.abspath(__file__)
# 获取项目根目录
project_root = os.path.dirname(os.path.dirname(current_script_path))
# 添加到 Python 搜索路径
sys.path.insert(0, project_root)

from utils.converter import traj2text

from torch.utils.tensorboard import SummaryWriter
import datasets

from accelerate.logging import get_logger
from accelerate.utils import set_seed

from tqdm.auto import tqdm
import transformers
from transformers import (
    CONFIG_MAPPING,

)
from model.nltoolkit import init_nltk


logger = get_logger(__name__)


def trainval(cfg):
    # 初始化NLTK和accelerator
    init_nltk()
    accelerator_log_kwargs = {}
    if cfg.use_logger:
        accelerator_log_kwargs["log_with"] = cfg.logger_type
        accelerator_log_kwargs["project_dir"] = os.path.join(
            cfg.checkpoint_path, cfg.checkpoint_name
        )

    # 启用混合精度训练
    accelerator = Accelerator(
        mixed_precision="fp16",  # 添加混合精度支持
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        **accelerator_log_kwargs
    )

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    # Set seed
    if cfg.seed is not None:
        set_seed(cfg.seed)

    # Prepare checkpoint directory
    checkpoint_path = os.path.join(cfg.checkpoint_path, cfg.checkpoint_name)
    if accelerator.is_main_process:
        os.makedirs(checkpoint_path, exist_ok=True)
    accelerator.wait_for_everyone()

    # 添加默认值确保所有必要参数存在
    cfg.setdefault('logging_steps', 100)  # 默认每100步记录一次日志
    cfg.setdefault('save_steps', 5000)  # 默认每5000步保存一次检查点

    # 根据训练模式选择不同的训练函数
    if cfg.training_mode == "neighbor":
        train_neighbor_model(cfg, accelerator, checkpoint_path)
    elif cfg.training_mode == "ego":
        train_ego_model(cfg, accelerator, checkpoint_path)


def train_neighbor_model(cfg, accelerator, checkpoint_path):
    """训练邻居轨迹预测模型"""
    print("===== Training Neighbor Prediction Model =====")

    # 1. 加载分词器和模型
    tokenizer = None
    model = None

    # 加载分词器
    if cfg.tokenizer_name:
        tokenizer = AutoTokenizer.from_pretrained(
            cfg.tokenizer_name,
            trust_remote_code=False,
            cache_dir=cfg.cache_dir,
            use_fast=False,
        )
    elif cfg.model_name_or_path:
        tokenizer = AutoTokenizer.from_pretrained(
            cfg.model_name_or_path,
            trust_remote_code=False,
            cache_dir=cfg.cache_dir,
            use_fast=False,
        )
    else:
        raise ValueError("Tokenizer must be specified in config")

    # 加载模型配置
    config = None
    if cfg.model_config_name:
        config = AutoConfig.from_pretrained(
            cfg.model_config_name,
            trust_remote_code=False,
            cache_dir=cfg.cache_dir,
        )
    elif cfg.model_name_or_path:
        config = AutoConfig.from_pretrained(
            cfg.model_name_or_path,
            trust_remote_code=False,
            cache_dir=cfg.cache_dir,
        )
    else:
        config = CONFIG_MAPPING[cfg.model_type]()
        logger.warning("Training new model from scratch")

    # 检查模型路径是否存在
    if cfg.model_name_or_path and not os.path.exists(cfg.model_name_or_path):
        logger.error(f"Model path not found: {cfg.model_name_or_path}")
        raise FileNotFoundError(f"Model directory {cfg.model_name_or_path} does not exist")

    # 加载模型
    if cfg.model_name_or_path:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            cfg.model_name_or_path,
            config=config,
            trust_remote_code=False,
            cache_dir=cfg.cache_dir,
        )
    else:
        model = AutoModelForSeq2SeqLM.from_config(config, trust_remote_code=False)

    # 调整词表大小
    embedding_size = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > embedding_size:
        model.resize_token_embeddings(len(tokenizer))
        logger.info(f"Resized model embeddings to {len(tokenizer)}")

    # 2. 加载数据集 - 只加载邻居预测任务
    preprocessed_train_dataset_name = f"{cfg.dataset_name}-train-{cfg.obs_len}-{cfg.pred_len}-{cfg.metric}-multimodal.json"
    preprocessed_val_dataset_name = f"{cfg.dataset_name}-val-{cfg.obs_len}-{cfg.pred_len}-{cfg.metric}-multimodal.json"
    preprocessed_dataset_path = os.path.join(cfg.dataset_path, "preprocessed")

    data_files = {
        "train": os.path.join(preprocessed_dataset_path, preprocessed_train_dataset_name),
        "validation": os.path.join(preprocessed_dataset_path, preprocessed_val_dataset_name),
    }

    if not all(os.path.exists(f) for f in data_files.values()):
        raise ValueError(
            f"Preprocessed dataset files not found. Please run preprocessor first."
        )

    # 加载数据集
    extension = data_files["train"].split(".")[-1]
    raw_datasets = load_dataset(extension, data_files=data_files, cache_dir=cfg.cache_dir)

    # 过滤数据，只保留邻居预测任务
    def filter_neighbor_data(examples):
        return [task_type == "neighbor_forecast" for task_type in examples["task_type"]]

    train_dataset = raw_datasets["train"].filter(filter_neighbor_data)
    val_dataset = raw_datasets["validation"].filter(filter_neighbor_data)

    # 数据预处理函数 - 邻居预测任务
    padding = "max_length" if cfg.pad_to_max_length else False

    def preprocess_function(examples):
        # 邻居预测任务的输入格式: "Pedestrian [ID] history: [轨迹]"
        inputs = []
        for pid, obs in zip(examples["ped_id"], examples["obs_traj"]):
            # 确保obs是NumPy数组，如果不是则转换
            if not isinstance(obs, np.ndarray):
                obs = np.array(obs)
            # 使用numpy数组调用batch_traj2txt
            input_text = f"Pedestrian {pid} history: {batch_traj2txt([obs])[0]}"
            inputs.append(input_text)

        # 邻居预测任务的输出格式: "Pedestrian [ID] prediction: [轨迹]"
        targets = []
        for pid, pred in zip(examples["ped_id"], examples["pred_traj"]):
            # 确保pred是NumPy数组，如果不是则转换
            if not isinstance(pred, np.ndarray):
                pred = np.array(pred)
            # 使用numpy数组调用batch_traj2txt
            target_text = f"Pedestrian {pid} prediction: {batch_traj2txt([pred])[0]}"
            targets.append(target_text)

        # 分词处理
        model_inputs = tokenizer(
            inputs,
            max_length=cfg.max_source_length,
            padding=padding,
            truncation=True,
        )
        labels = tokenizer(
            text_target=targets,
            max_length=cfg.max_target_length,
            padding=padding,
            truncation=True,
        )

        if padding == "max_length":
            labels["input_ids"] = [
                [(l if l != tokenizer.pad_token_id else -100) for l in label]
                for label in labels["input_ids"]
            ]

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    # 应用预处理
    with accelerator.main_process_first():
        train_dataset = train_dataset.map(
            preprocess_function,
            batched=True,
            num_proc=cfg.preprocessing_num_workers,
            remove_columns=train_dataset.column_names,
            load_from_cache_file=not cfg.overwrite_cache,
            desc="Running tokenizer on train dataset",
        )

        val_dataset = val_dataset.map(
            preprocess_function,
            batched=True,
            num_proc=cfg.preprocessing_num_workers,
            remove_columns=val_dataset.column_names,
            load_from_cache_file=not cfg.overwrite_cache,
            desc="Running tokenizer on val dataset",
        )

    # 数据收集器
    label_pad_token_id = -100
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=label_pad_token_id,
        pad_to_multiple_of=8 if accelerator.mixed_precision == "fp16" else None,
    )

    # 数据加载器
    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=data_collator,
        batch_size=cfg.per_device_train_batch_size,
        num_workers=min(8, os.cpu_count() // 2),  # 优化数据加载
        pin_memory=True,
    )
    eval_dataloader = DataLoader(
        val_dataset,
        collate_fn=data_collator,
        batch_size=cfg.per_device_eval_batch_size,
        num_workers=min(8, os.cpu_count() // 2),  # 优化数据加载
        pin_memory=True,
    )

    # 优化器
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": cfg.weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(
        optimizer_grouped_parameters,
        lr=cfg.learning_rate
    )

    # 准备训练组件
    model, optimizer, train_dataloader, eval_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader
    )

    # 学习率调度器
    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / cfg.gradient_accumulation_steps
    )
    if cfg.max_train_steps is None:
        cfg.max_train_steps = cfg.num_train_epochs * num_update_steps_per_epoch

    lr_scheduler = get_scheduler(
        name=cfg.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=cfg.num_warmup_steps * cfg.gradient_accumulation_steps,
        num_training_steps=cfg.max_train_steps * cfg.gradient_accumulation_steps,
    )

    # 训练
    total_batch_size = (
            cfg.per_device_train_batch_size
            * accelerator.num_processes
            * cfg.gradient_accumulation_steps
    )

    logger.info("***** Running Neighbor Model Training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {cfg.num_train_epochs}")
    logger.info(f"  Batch size per device = {cfg.per_device_train_batch_size}")
    logger.info(f"  Total train batch size = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {cfg.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {cfg.max_train_steps}")
    logger.info(f"  Logging steps = {cfg.logging_steps}")
    logger.info(f"  Save steps = {cfg.save_steps}")

    progress_bar = tqdm(
        range(cfg.max_train_steps),
        disable=not accelerator.is_local_main_process
    )
    completed_steps = 0
    starting_epoch = 0

    # 训练循环
    for epoch in range(starting_epoch, cfg.num_train_epochs):
        model.train()
        total_loss = 0

        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(model):
                # 使用混合精度上下文
                with accelerator.autocast():
                    outputs = model(**batch)
                    loss = outputs.loss

                # 反向传播
                accelerator.backward(loss)

                # 参数更新
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

                # 记录损失
                total_loss += loss.detach().float()

            # 更新进度
            if accelerator.sync_gradients:
                progress_bar.update(1)
                completed_steps += 1

            # 日志记录
            if cfg.logging_steps > 0 and completed_steps % cfg.logging_steps == 0:
                avg_loss = total_loss.item() / cfg.logging_steps
                total_loss = 0

                accelerator.log(
                    {
                        "loss": avg_loss,
                        "epoch": epoch,
                        "step": completed_steps,
                        "lr": lr_scheduler.get_last_lr()[0],
                    },
                    step=completed_steps,
                )

            # 检查点保存
            if cfg.save_steps > 0 and completed_steps % cfg.save_steps == 0:
                output_dir = f"step_{completed_steps}"
                if cfg.output_dir is not None:
                    output_dir = os.path.join(cfg.output_dir, output_dir)
                accelerator.save_state(output_dir)

            # 完成训练
            if completed_steps >= cfg.max_train_steps:
                break

        # 评估
        model.eval()
        eval_losses = []
        for step, batch in enumerate(eval_dataloader):
            with torch.no_grad():
                # 使用混合精度上下文
                with accelerator.autocast():
                    outputs = model(**batch)
            loss = outputs.loss
            eval_losses.append(accelerator.gather_for_metrics(loss.repeat(cfg.per_device_eval_batch_size)))

        # 计算评估指标
        eval_loss = torch.mean(torch.cat(eval_losses))
        perplexity = math.exp(eval_loss.item())

        logger.info(f"Epoch {epoch}: Perplexity: {perplexity:.4f}, Eval Loss: {eval_loss.item():.4f}")

        # 保存检查点
        if epoch % 2 == 0:  # 每2个epoch保存一次
            accelerator.wait_for_everyone()
            unwrapped_model = accelerator.unwrap_model(model)
            unwrapped_model.save_pretrained(
                checkpoint_path,
                is_main_process=accelerator.is_main_process,
                save_function=accelerator.save,
            )
            if accelerator.is_main_process:
                tokenizer.save_pretrained(checkpoint_path)

    # 最终保存
    accelerator.wait_for_everyone()
    unwrapped_model = accelerator.unwrap_model(model)
    unwrapped_model.save_pretrained(
        checkpoint_path,
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save,
    )
    if accelerator.is_main_process:
        tokenizer.save_pretrained(checkpoint_path)
        if cfg.push_to_hub:
            tokenizer.push_to_hub(checkpoint_path)



from accelerate.logging import get_logger

logger = get_logger(__name__)

import os

import time
import math
import logging
import numpy as np
import torch

from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    get_scheduler
)
from datasets import load_dataset
from torch.utils.data import DataLoader
from accelerate import Accelerator
from accelerate.logging import get_logger
from multiprocessing import get_context  # 添加导入语句

logger = get_logger(__name__)

from utils.converter import batch_traj2txt  # 从文档1导入


def train_ego_model(cfg, accelerator, checkpoint_path):
    def safe_evaluate(model, dataloader, max_attempts=3):
        """带防护机制的评估函数，防止OOM导致系统崩溃"""
        attempts = 0
        eval_losses = []

        while attempts < max_attempts:
            try:
                # 评估前清理显存
                torch.cuda.empty_cache()
                gc.collect()

                model.eval()
                eval_losses = []

                with torch.no_grad():
                    for batch_idx, batch in enumerate(dataloader):
                        try:
                            # 混合精度评估
                            with accelerator.autocast():
                                outputs = model(**batch)

                            loss = outputs.loss

                            # 确保loss是正确形状的张量
                            if loss.dim() == 0:  # 如果是标量
                                loss = loss.unsqueeze(0)  # 转换为[1]形状

                            # 安全收集损失值
                            gathered_loss = accelerator.gather(loss)
                            eval_losses.append(gathered_loss)

                            # 每5个批次清理一次缓存
                            if (batch_idx + 1) % 5 == 0:
                                torch.cuda.empty_cache()
                                gc.collect()

                        except RuntimeError as e:
                            if 'CUDA out of memory' in str(e):
                                accelerator.print(f"评估批次{batch_idx} OOM，跳过该批次")
                                continue
                            else:
                                raise e

                # 成功完成评估
                return eval_losses

            except RuntimeError as e:
                if 'CUDA out of memory' in str(e):
                    attempts += 1
                    accelerator.print(f"评估OOM，尝试#{attempts}，降低批次大小")

                    # 动态降低批次大小
                    current_batch_size = cfg.per_device_eval_batch_size
                    new_batch_size = max(1, current_batch_size // 2)

                    if new_batch_size < current_batch_size:
                        cfg.per_device_eval_batch_size = new_batch_size
                        accelerator.print(f"新评估批次大小: {new_batch_size}")

                        # 重新创建数据加载器
                        eval_dataloader = DataLoader(
                            val_dataset,
                            collate_fn=data_collator,
                            batch_size=new_batch_size,
                            num_workers=0,
                            pin_memory=False,
                            shuffle=False
                        )
                        # 重新准备数据加载器
                        model, _, _, eval_dataloader = accelerator.prepare(
                            model, optimizer, train_dataloader, eval_dataloader
                        )
                    else:
                        accelerator.print("无法进一步降低批次大小，跳过评估")
                        return None

                    # 清理显存
                    torch.cuda.empty_cache()
                    gc.collect()
                else:
                    raise e
        return None
    """Train ego trajectory prediction model (OOM optimized version)"""
    start_time = time.time()
    print("===== Training Ego Prediction Model =====")
    device = accelerator.device

    # Fix tokenizers multithreading issue
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # Optimize CUDA memory allocation
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    torch.backends.cudnn.benchmark = True

    # Initialize accelerator
    accelerator_log_kwargs = {}
    if cfg.use_logger:
        accelerator_log_kwargs["log_with"] = cfg.logger_type
        accelerator_log_kwargs["project_dir"] = os.path.join(
            cfg.checkpoint_path, cfg.checkpoint_name
        )

    # Enable mixed precision training
    accelerator = Accelerator(
        mixed_precision="fp16",
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        **accelerator_log_kwargs
    )

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    # Set seed
    if cfg.seed is not None:
        set_seed(cfg.seed)

    # Prepare checkpoint directory
    checkpoint_path = os.path.join(cfg.checkpoint_path, cfg.checkpoint_name)
    if accelerator.is_main_process:
        os.makedirs(checkpoint_path, exist_ok=True)
    accelerator.wait_for_everyone()

    # Set default values for necessary parameters
    cfg.setdefault('logging_steps', 100)
    cfg.setdefault('save_steps', 10000)
    cfg.setdefault('gradient_clipping', 1.0)
    cfg.setdefault('checkpoint_interval', 2)
    cfg.setdefault('use_amp', True)

    # 1. Load neighbor model
    neighbor_model = None
    neighbor_tokenizer = None
    if cfg.neighbor_model_path:
        print(f"Loading neighbor model from {cfg.neighbor_model_path}")
        if not os.path.exists(cfg.neighbor_model_path):
            print(f"Error: Neighbor model path not found: {cfg.neighbor_model_path}")
            neighbor_model = None
        else:
            try:
                # Load neighbor model
                neighbor_model = AutoModelForSeq2SeqLM.from_pretrained(
                    cfg.neighbor_model_path,
                    trust_remote_code=False,
                    cache_dir=cfg.cache_dir,
                    local_files_only=True
                )

                # Load neighbor tokenizer
                neighbor_tokenizer = AutoTokenizer.from_pretrained(
                    cfg.neighbor_model_path,
                    trust_remote_code=False,
                    cache_dir=cfg.cache_dir,
                    local_files_only=True
                )

                neighbor_model.to(device)
                neighbor_model.eval()
                print("Neighbor model loaded successfully")
            except Exception as e:
                print(f"Error loading neighbor model: {e}")
                print("Will use ground truth neighbors instead")
                neighbor_model = None
                neighbor_tokenizer = None
    else:
        print("Warning: No neighbor model specified. Using ground truth neighbors.")

    # 2. Load tokenizer and model
    tokenizer = None
    model = None

    # Load tokenizer
    if cfg.tokenizer_name:
        tokenizer_path = cfg.tokenizer_name
        print(f"Loading tokenizer from {tokenizer_path}")

        if not os.path.exists(tokenizer_path):
            print(f"Error: Tokenizer path not found: {tokenizer_path}")
            raise FileNotFoundError(f"Tokenizer directory {tokenizer_path} does not exist")

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_path,
                trust_remote_code=False,
                cache_dir=cfg.cache_dir,
                use_fast=False,
                local_files_only=True
            )
            print("Tokenizer loaded successfully")
        except Exception as e:
            print(f"Error loading tokenizer: {e}")
            raise
    elif cfg.model_name_or_path:
        print(f"Loading tokenizer from model path: {cfg.model_name_or_path}")

        if not os.path.exists(cfg.model_name_or_path):
            print(f"Error: Model path not found: {cfg.model_name_or_path}")
            raise FileNotFoundError(f"Model directory {cfg.model_name_or_path} does not exist")

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                cfg.model_name_or_path,
                trust_remote_code=False,
                cache_dir=cfg.cache_dir,
                use_fast=False,
                local_files_only=True
            )
            print("Tokenizer loaded successfully")
        except Exception as e:
            print(f"Error loading tokenizer: {e}")
            raise

    # Load model configuration
    config = None
    if cfg.model_config_name:
        config_path = cfg.model_config_name
        print(f"Loading config from {config_path}")

        if not os.path.exists(config_path):
            print(f"Error: Config path not found: {config_path}")
            config = None
        else:
            try:
                config = AutoConfig.from_pretrained(
                    config_path,
                    trust_remote_code=False,
                    cache_dir=cfg.cache_dir,
                    local_files_only=True
                )
            except Exception as e:
                print(f"Error loading config: {e}")
                config = None
    elif cfg.model_name_or_path:
        print(f"Loading config from model path: {cfg.model_name_or_path}")

        if not os.path.exists(cfg.model_name_or_path):
            print(f"Error: Model path not found: {cfg.model_name_or_path}")
            config = None
        else:
            try:
                config = AutoConfig.from_pretrained(
                    cfg.model_name_or_path,
                    trust_remote_code=False,
                    cache_dir=cfg.cache_dir,
                    local_files_only=True
                )
            except Exception as e:
                print(f"Error loading config: {e}")
                config = None
    else:
        from transformers import CONFIG_MAPPING
        config = CONFIG_MAPPING.get(cfg.model_type, None)()
        if config:
            logger.warning("Training new model from scratch")
        else:
            raise ValueError(f"Invalid model type: {cfg.model_type}")

    # Verify model path exists
    model_path = cfg.model_name_or_path
    if not model_path or not os.path.exists(model_path):
        logger.error(f"Model path not found: {model_path}")
        raise FileNotFoundError(f"Model directory {model_path} does not exist")

    # Load model
    print(f"Loading ego model from {model_path}")
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_path,
            config=config,
            trust_remote_code=False,
            cache_dir=cfg.cache_dir,
            local_files_only=True
        )

        # Optimize model configuration
        model.config.use_cache = False
        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable()
            print("Enabled gradient checkpointing")

        print("Ego model loaded successfully")
    except Exception as e:
        print(f"Error loading ego model: {e}")
        raise

    # Resize token embeddings
    embedding_size = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > embedding_size:
        model.resize_token_embeddings(len(tokenizer))
        logger.info(f"Resized model embeddings to {len(tokenizer)}")

    # 3. Load dataset - only ego forecast tasks
    preprocessed_train_dataset_name = f"{cfg.dataset_name}-train-{cfg.obs_len}-{cfg.pred_len}-{cfg.metric}-multimodal.json"
    preprocessed_val_dataset_name = f"{cfg.dataset_name}-val-{cfg.obs_len}-{cfg.pred_len}-{cfg.metric}-multimodal.json"
    preprocessed_dataset_path = os.path.join(cfg.dataset_path, "preprocessed")

    data_files = {
        "train": os.path.join(preprocessed_dataset_path, preprocessed_train_dataset_name),
        "validation": os.path.join(preprocessed_dataset_path, preprocessed_val_dataset_name),
    }

    # Verify dataset files exist
    missing_files = [f for f in data_files.values() if not os.path.exists(f)]
    if missing_files:
        error_msg = f"Preprocessed dataset files not found: {', '.join(missing_files)}"
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)

    # Load dataset
    extension = data_files["train"].split(".")[-1]
    raw_datasets = load_dataset(extension, data_files=data_files, cache_dir=cfg.cache_dir)

    # Filter data for ego forecast tasks only
    def filter_ego_data(examples):
        return [task_type == "ego_forecast" for task_type in examples["task_type"]]

    with accelerator.main_process_first():
        print("Filtering training data for ego tasks...")
        train_dataset = raw_datasets["train"].filter(filter_ego_data, num_proc=cfg.preprocessing_num_workers)
        print(f"  Training dataset filtered: {len(train_dataset)} samples")

        print("Filtering validation data for ego tasks...")
        val_dataset = raw_datasets["validation"].filter(filter_ego_data, num_proc=cfg.preprocessing_num_workers)
        print(f"  Validation dataset filtered: {len(val_dataset)} samples")

    # Neighbor prediction precomputation
    neighbor_pred_cache = {}
    if neighbor_model and neighbor_tokenizer:
        print("\nStarting neighbor prediction precomputation...")
        start_time_pred = time.time()

        # Optimization: load entire dataset into memory
        print("  Loading dataset into memory...")
        train_dataset.set_format(type='python')
        cached_data = list(train_dataset)
        total_samples = len(cached_data)
        print(f"  Loaded {total_samples:,} samples into memory")

        # Prepare progress bar
        progress_bar = tqdm(
            total=total_samples,
            desc="Generating neighbor predictions",
            unit="sample",
            disable=not accelerator.is_local_main_process,
            dynamic_ncols=True,
            bar_format="{desc}: {percentage:.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]"
        )

        # Optimize batch size based on GPU configuration
        if torch.cuda.is_available():
            available_mem = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()
            pred_batch_size = min(1024, max(128, int(available_mem / 8_000_000)))
            print(f"  Using prediction batch size: {pred_batch_size}")
            print(f"  GPU memory available: {available_mem / 1024 ** 3:.2f} GB")
        else:
            pred_batch_size = 128
            print(f"  CPU-only mode, using batch size: {pred_batch_size}")

        # Process all samples in batches
        for i in tqdm(range(0, total_samples, pred_batch_size), desc="Processing batches"):
            batch_end = min(i + pred_batch_size, total_samples)
            batch = cached_data[i:batch_end]

            # Extract data
            batch_trajs = [item['obs_traj'] for item in batch]
            batch_ped_ids = [item['ped_id'] for item in batch]

            # Trajectory data processing
            def convert_traj(traj):
                """Convert trajectory to text representation"""
                if isinstance(traj, np.ndarray):
                    return traj
                elif isinstance(traj, list):
                    return np.array(traj, dtype=np.float32)
                else:
                    raise ValueError(f"Unknown trajectory type: {type(traj)}")

            # Build input texts
            input_texts = []
            for ped_id, traj in zip(batch_ped_ids, batch_trajs):
                # Ensure trajectory is numpy array
                traj_np = convert_traj(traj)
                # Create trajectory text representation
                traj_text = batch_traj2txt([traj_np])[0]
                input_texts.append(f"Pedestrian {ped_id} history: {traj_text}")

            # Tokenization
            try:
                inputs = neighbor_tokenizer(
                    input_texts,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                    max_length=cfg.max_source_length
                ).to(device)
            except Exception as e:
                print(f"Error in tokenization: {e}")
                inputs = neighbor_tokenizer(
                    input_texts,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                    max_length=cfg.max_source_length
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}

            # Generate predictions on GPU
            with torch.no_grad():
                outputs = neighbor_model.generate(
                    **inputs,
                    max_length=cfg.max_target_length,
                    num_beams=cfg.num_beams,
                    early_stopping=True
                )

            # Decode prediction texts
            pred_texts = neighbor_tokenizer.batch_decode(
                outputs, skip_special_tokens=True
            )

            # Cache results
            for j, ped_id in enumerate(batch_ped_ids):
                neighbor_pred_cache[ped_id] = pred_texts[j]

            # Update progress bar
            processed_count = len(batch_ped_ids)
            progress_bar.update(processed_count)

            # Clean memory
            del inputs, outputs, pred_texts
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Complete progress bar
        progress_bar.close()
        gen_time = time.time() - start_time_pred
        gen_rate = total_samples / gen_time
        print(f"\nGenerated neighbor predictions for {len(neighbor_pred_cache):,} samples")
        print(f"  Total time: {gen_time:.2f} seconds")
        print(f"  Processing rate: {gen_rate:.1f} samples/sec")

        # Release memory
        del cached_data
        print("  Released cached dataset memory")

        # Critical fix: remove neighbor model to free resources
        del neighbor_model
        del neighbor_tokenizer
        torch.cuda.empty_cache()
        neighbor_model = None
        neighbor_tokenizer = None

    # === Data integrity checks ===
    # Optimized trajectory conversion function
    def traj_to_text(traj):
        """Convert trajectory to text representation"""
        # Ensure trajectory is numpy array
        if isinstance(traj, np.ndarray):
            traj_np = traj
        elif isinstance(traj, list):
            traj_np = np.array(traj, dtype=np.float32)
        else:
            raise ValueError(f"Unknown trajectory type: {type(traj)}")

        # Use batch_traj2txt function
        return batch_traj2txt([traj_np])[0]

    # High-performance preprocessing function with data integrity checks
    padding = "max_length" if cfg.pad_to_max_length else False

    def preprocess_function(examples):
        if neighbor_pred_cache:
            neighbor_pred_texts = [neighbor_pred_cache.get(ped_id, "") for ped_id in examples["ped_id"]]
        else:
            neighbor_pred_texts = [""] * len(examples["obs_traj"])

        inputs = []
        for i in range(len(examples["obs_traj"])):
            # Check trajectory data validity
            obs_traj = examples["obs_traj"][i]
            if any(math.isnan(x) or math.isinf(x) for coord in obs_traj for x in coord):
                return None

            pred_traj = examples["pred_traj"][i]
            if any(math.isnan(x) or math.isinf(x) for coord in pred_traj for x in coord):
                return None

            input_text = f"My history: {traj_to_text(obs_traj)}\n"
            neighbors = examples["neighbors"][i] or []
            for neighbor in neighbors:
                # Check neighbor trajectory validity
                if any(math.isnan(x) or math.isinf(x) for coord in neighbor['obs_traj'] for x in coord):
                    return None
                input_text += f"Neighbor {neighbor['ped_id']} history: {traj_to_text(neighbor['obs_traj'])}\n"
            input_text += neighbor_pred_texts[i] + "\n"
            # Fixed string formatting error here:
            input_text += f"Predict my next {cfg.pred_len} steps trajectory:"
            inputs.append(input_text)

        targets = []
        for pred in examples["pred_traj"]:
            targets.append(f"My predicted trajectory: {traj_to_text(pred)}")

        model_inputs = tokenizer(
            inputs,
            max_length=cfg.max_source_length,
            padding=padding,
            truncation=True,
        )
        labels= tokenizer(
            text_target=targets,
            max_length=cfg.max_target_length,
            padding=padding,
            truncation=True,
        )

        # Check tokenization results validity
        for key in model_inputs:
            if any(math.isnan(x) or math.isinf(x) for seq in model_inputs[key] for x in seq):
                return None

        if any(math.isnan(x) or math.isinf(x) for seq in labels["input_ids"] for x in seq):
            return None

        # Filter out all-pad labels (causes loss=nan)
        valid_labels = []
        for label in labels["input_ids"]:
            if any(tok != tokenizer.pad_token_id for tok in label):
                valid_labels.append(label)
        if len(valid_labels) < 1:
            return None

        if padding == "max_length":
            labels["input_ids"] = [
                [(l if l != tokenizer.pad_token_id else -100) for l in label]
                for label in labels["input_ids"]
            ]

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    # Apply preprocessing
    with accelerator.main_process_first():
        # Use caching to avoid reprocessing
        cache_file_train = os.path.join(cfg.cache_dir, f"{cfg.dataset_name}_train_preprocessed")
        cache_file_val = os.path.join(cfg.cache_dir, f"{cfg.dataset_name}_val_preprocessed")

        # Preprocess training data (with progress bar)
        print("\nPreprocessing training data...")
        train_progress = tqdm(total=len(train_dataset), desc="Processing train data", unit="sample")

        train_dataset = train_dataset.map(
            preprocess_function,
            batched=True,
            batch_size=10000,
            num_proc=cfg.preprocessing_num_workers,
            remove_columns=train_dataset.column_names,
            load_from_cache_file=os.path.exists(cache_file_train) and not cfg.overwrite_cache,
            cache_file_name=cache_file_train,
            desc="Tokenizing train dataset",
            writer_batch_size=10000
        )

        # Filter out invalid data
        train_dataset = train_dataset.filter(lambda x: x is not None)

        # Update progress bar
        train_progress.update(len(train_dataset))
        train_progress.close()
        print(f"Valid training samples after preprocessing: {len(train_dataset)}")

        # Preprocess validation data (with progress bar)
        print("\nPreprocessing validation data...")
        val_progress = tqdm(total=len(val_dataset), desc="Processing val data", unit="sample")

        val_dataset = val_dataset.map(
            preprocess_function,
            batched=True,
            batch_size=10000,
            num_proc=cfg.preprocessing_num_workers,
            remove_columns=val_dataset.column_names,
            load_from_cache_file=os.path.exists(cache_file_val) and not cfg.overwrite_cache,
            cache_file_name=cache_file_val,
            desc="Tokenizing val dataset",
            writer_batch_size=10000
        )

        # Filter out invalid data
        val_dataset = val_dataset.filter(lambda x: x is not None)

        # Update progress bar
        val_progress.update(len(val_dataset))
        val_progress.close()
        print(f"Valid validation samples after preprocessing: {len(val_dataset)}")

    # Data collator
    label_pad_token_id = -100
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=label_pad_token_id,
        pad_to_multiple_of=8 if accelerator.mixed_precision == "fp16" else None,
    )

    # High-performance data loader
    # Create spawn context
    ctx = get_context("spawn")

    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=data_collator,
        batch_size=cfg.per_device_train_batch_size,
        num_workers=min(8, os.cpu_count() // 2),
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        multiprocessing_context=ctx
    )

    # Eval dataloader (safe single-process loading)
    eval_dataloader = DataLoader(
        val_dataset,
        collate_fn=data_collator,
        batch_size=cfg.per_device_eval_batch_size if hasattr(cfg, 'per_device_eval_batch_size') else 1,
        num_workers=0,
        pin_memory=False,
        shuffle=False
    )

    # Optimizer (more stable configuration)
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay) and p.requires_grad
            ],
            "weight_decay": cfg.weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay) and p.requires_grad
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(
        optimizer_grouped_parameters,
        lr=cfg.learning_rate,
        betas=(0.9, 0.98),
        eps=1e-6
    )

    # Prepare training components
    model, optimizer, train_dataloader, eval_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader
    )

    # Learning rate scheduler
    # Fixed variable name here:
    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / cfg.gradient_accumulation_steps
    )
    if cfg.max_train_steps is None:
        cfg.max_train_steps = cfg.num_train_epochs * num_update_steps_per_epoch

    lr_scheduler = get_scheduler(
        name=cfg.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=cfg.num_warmup_steps,
        num_training_steps=cfg.max_train_steps,
    )

    # Training
    total_batch_size = (
            cfg.per_device_train_batch_size
            * accelerator.num_processes
            * cfg.gradient_accumulation_steps
    )

    logger.info("***** Running Ego Model Training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {cfg.num_train_epochs}")
    logger.info(f"  Batch size per device = {cfg.per_device_train_batch_size}")
    logger.info(f"  Total train batch size = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {cfg.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {cfg.max_train_steps}")
    logger.info(f"  Logging steps = {cfg.logging_steps}")
    logger.info(f"  Save steps = {cfg.save_steps}")
    logger.info(f"  Gradient clipping = {cfg.gradient_clipping}")

    # Progress bar - main training progress
    main_progress_bar = tqdm(
        total=cfg.max_train_steps,
        desc="Overall Training Progress",
        position=0,
        disable=not accelerator.is_local_main_process,
        dynamic_ncols=True
    )

    # Progress bar - current epoch progress
    epoch_progress_bar = tqdm(
        total=len(train_dataloader),
        desc="Current Epoch Progress",
        position=1,
        leave=False,
        disable=not accelerator.is_local_main_process,
        dynamic_ncols=True
    )

    # === Training loop variables ===
    # Initialize all training variables
    completed_steps = 0
    starting_epoch = 0
    total_loss = 0
    epoch_loss = 0
    step_count = 0
    skipped_batches = 0
    valid_batches = 0

    # Memory monitor class
    class MemoryMonitor:
        def __init__(self, accelerator):
            self.accelerator = accelerator
            self.device = accelerator.device
            self.history = []
            self.last_clean_step = 0

        def log_status(self):
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated(self.device) / 1024 ** 3
                reserved = torch.cuda.memory_reserved(self.device) / 1024 ** 3
                max_allocated = torch.cuda.max_memory_allocated(self.device) / 1024 ** 3
                self.history.append((allocated, reserved, max_allocated))
                self.accelerator.print(
                    f"Memory Status: Allocated={allocated:.2f}GB, Reserved={reserved:.2f}GB, "
                    f"Peak={max_allocated:.2f}GB"
                )

        def is_near_limit(self, threshold=0.85):
            if not torch.cuda.is_available():
                return False

            total_memory = torch.cuda.get_device_properties(self.device).total_memory / 1024 ** 3
            allocated = torch.cuda.memory_allocated(self.device) / 1024 ** 3
            return allocated > total_memory * threshold

        def safe_clear(self):
            self.accelerator.print("Performing proactive memory cleanup")
            torch.cuda.empty_cache()
            gc.collect()
            self.last_clean_step = completed_steps

        def deep_clean(self):
            self.accelerator.print("Performing deep memory cleanup...")

            # Clear PyTorch cache
            torch.cuda.empty_cache()

            # Clean Python garbage
            gc.collect()

            # Release unused tensors
            for obj in gc.get_objects():
                try:
                    if torch.is_tensor(obj) or (hasattr(obj, 'data') and torch.is_tensor(obj.data)):
                        if obj.is_cuda:
                            del obj
                except:
                    pass

            # Clear CUDA cache
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

            # Reset peak memory stats
            torch.cuda.reset_peak_memory_stats(self.device)

            self.accelerator.print("Deep cleanup completed")
            self.last_clean_step = completed_steps

    # Initialize memory monitor
    mem_monitor = MemoryMonitor(accelerator)
    mem_monitor.log_status()  # Log initial memory status

    # Initialize training variables
    completed_steps = 0
    starting_epoch = 0
    total_loss = 0
    epoch_loss = 0
    step_count = 0
    epoch_skipped = 0

    # Training loop
    for epoch in range(starting_epoch, cfg.num_train_epochs):
        model.train()
        epoch_progress_bar.reset()
        epoch_progress_bar.set_description(f"Epoch {epoch + 1}/{cfg.num_train_epochs}")

        # Reset epoch variables
        step_count = 0
        epoch_loss = 0
        epoch_skipped = 0

        for step, batch in enumerate(train_dataloader):
            # Check memory status every 100 steps
            if step % 100 == 0:
                mem_monitor.log_status()

            # Proactive memory management - clean when near limit
            if mem_monitor.is_near_limit(0.8):
                mem_monitor.safe_clear()

            try:
                with accelerator.accumulate(model):
                    # Mixed precision context
                    with accelerator.autocast():
                        outputs = model(**batch)
                        loss = outputs.loss

                    # Check if loss is valid
                    if torch.isnan(loss) or torch.isinf(loss):
                        accelerator.print(f"Step {step}: Invalid loss, skipping batch")
                        optimizer.zero_grad()
                        epoch_skipped += 1
                        continue

                    # Backward pass with accelerator
                    accelerator.backward(loss)

                    # Gradient clipping
                    if cfg.gradient_clipping > 0:
                        accelerator.clip_grad_norm_(
                            model.parameters(),
                            cfg.gradient_clipping
                        )

                    # Update parameters
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

                    # Record loss
                    loss_value = loss.detach().float()
                    total_loss += loss_value
                    epoch_loss += loss_value
                    step_count += 1

                    # Clear cache every 50 steps
                    if step_count % 50 == 0:
                        torch.cuda.empty_cache()

                # Update global step only when gradients are synchronized
                if accelerator.sync_gradients:
                    completed_steps += 1
                    main_progress_bar.update(1)
                    epoch_progress_bar.update(1)

                # Logging (every cfg.logging_steps steps)
                if (accelerator.sync_gradients and
                        cfg.logging_steps > 0 and
                        completed_steps % cfg.logging_steps == 0 and
                        step_count > 0):  # Ensure valid batches

                    # Calculate average loss
                    avg_loss = total_loss / step_count
                    total_loss = 0
                    step_count = 0

                    # Log to accelerator and logger
                    accelerator.log(
                        {
                            "train_loss": avg_loss,
                            "epoch": epoch,
                            "step": completed_steps,
                            "learning_rate": lr_scheduler.get_last_lr()[0],
                            "skipped_batches": epoch_skipped
                        },
                        step=completed_steps
                    )

                    logger.info(
                        f"Step {completed_steps}: "
                        f"Avg Loss = {avg_loss:.4f}, "
                        f"LR = {lr_scheduler.get_last_lr()[0]:.7f}, "
                        f"Skipped batches = {epoch_skipped}"
                    )

                    epoch_skipped = 0  # Reset skipped batches count

                # Save checkpoint (every cfg.save_steps steps)
                if (accelerator.sync_gradients and
                        cfg.save_steps > 0 and
                        completed_steps % cfg.save_steps == 0):
                    output_dir = os.path.join(checkpoint_path, f"step_{completed_steps}")
                    accelerator.save_state(output_dir)
                    logger.info(f"Checkpoint saved at step {completed_steps}")

                # Early termination
                if completed_steps >= cfg.max_train_steps:
                    break

            except RuntimeError as e:
                if 'CUDA out of memory' in str(e):
                    # Perform deep memory cleanup
                    mem_monitor.deep_clean()

                    # Retry current batch
                    accelerator.print(f"Retrying step {step} (completed steps: {completed_steps})")
                    continue
                else:
                    accelerator.print(f"Training error: {e}")
                    raise e

        # === Evaluation at end of each epoch ===
        import signal
        mem_monitor.deep_clean()
        def check_gpu_health(accelerator):
            try:
                if torch.cuda.is_available():
                    # 创建随机张量并执行矩阵乘法
                    test_tensor = torch.randn(1024, 1024, device=accelerator.device)
                    result = test_tensor @ test_tensor.t()
                    # 检查结果是否有效
                    if torch.isnan(result).any() or torch.isinf(result).any():
                        return False
                return True
            except Exception as e:
                logger.error(f"GPU health check failed: {str(e)}")
                return False
            return True
        def timeout_handler(signum, frame):
            raise TimeoutError("Evaluation timed out")
        # ===== 新增：检查GPU健康状态 =====
        if not check_gpu_health(accelerator):
            logger.error("GPU is in unhealthy state, skipping evaluation")
            accelerator.print("GPU is in unhealthy state, skipping evaluation")
            eval_loss = torch.tensor(float('nan'))
            perplexity = float('nan')
        else:
            model.eval()
            eval_losses = []
            accelerator.print(f"\nEvaluating after epoch {epoch + 1}...")

            # 创建评估进度条
            eval_progress = tqdm(
                total=len(eval_dataloader),
                desc=f"Evaluation",
                position=1,
                leave=False,
                disable=not accelerator.is_local_main_process
            )

            # 评估超时保护（防止评估过程卡死）
            try:
                # 设置评估超时（5分钟）
                signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(300)  # 5分钟后发送SIGALRM信号

                with torch.no_grad():
                    for batch_idx, batch in enumerate(eval_dataloader):
                        try:
                            # 每5个批次检查一次内存
                            if batch_idx % 5 == 0:
                                if mem_monitor.is_near_limit(0.75):
                                    accelerator.print("Evaluation near memory limit, performing cleanup")
                                    mem_monitor.deep_clean()

                                # 每10个批次主动清理一次缓存
                                if batch_idx % 10 == 0:
                                    torch.cuda.empty_cache()
                                    gc.collect()

                            # 使用混合精度计算
                            with accelerator.autocast():
                                outputs = model(**batch)

                            # 获取损失值并立即转移到CPU
                            loss = outputs.loss

                            # 确保损失值有效
                            if torch.isnan(loss) or torch.isinf(loss):
                                accelerator.print(f"Eval: Invalid loss, skipping batch")
                                continue

                            # 将损失值转移到CPU并存储标量值
                            cpu_loss = loss.detach().cpu().item()
                            eval_losses.append(cpu_loss)

                            # 释放临时变量
                            del outputs, loss

                        except RuntimeError as e:
                            if 'CUDA out of memory' in str(e):
                                accelerator.print(f"Eval OOM at batch {batch_idx}, performing cleanup")
                                mem_monitor.deep_clean()
                                continue
                            else:
                                raise e

                        eval_progress.update(1)

                # 计算评估指标
                if len(eval_losses) > 0:
                    eval_loss_value = sum(eval_losses) / len(eval_losses)
                    eval_loss = torch.tensor(eval_loss_value)
                    try:
                        perplexity = math.exp(eval_loss_value)
                    except OverflowError:
                        perplexity = float('inf')

                    accelerator.log(
                        {"eval_loss": eval_loss_value, "perplexity": perplexity, "epoch": epoch},
                        step=completed_steps
                    )
                    logger.info(f"Epoch {epoch + 1} Evaluation: Perplexity = {perplexity:.4f}, Loss = {eval_loss_value:.4f}")
                else:
                    logger.warning(f"Epoch {epoch + 1} Evaluation: No valid evaluation results")
                    eval_loss = torch.tensor(float('nan'))
                    perplexity = float('nan')

            except TimeoutError:
                logger.error("Evaluation timed out after 5 minutes")
                accelerator.print("Evaluation timed out after 5 minutes")
                eval_loss = torch.tensor(float('nan'))
                perplexity = float('nan')

            finally:
                # 确保关闭进度条
                eval_progress.close()

                # 取消超时信号
                signal.alarm(0)

                # 评估后深度清理内存
                mem_monitor.deep_clean()
                torch.cuda.empty_cache()
                gc.collect()

        # Save model every 2 epochs
        if epoch % 2 == 0 or epoch == cfg.num_train_epochs - 1:
            accelerator.wait_for_everyone()
            unwrapped_model = accelerator.unwrap_model(model)
            epoch_dir = os.path.join(checkpoint_path, f"epoch_{epoch + 1}")
            os.makedirs(epoch_dir, exist_ok=True)
            unwrapped_model.save_pretrained(
                epoch_dir,
                is_main_process=accelerator.is_main_process,
                save_function=accelerator.save
            )
            if accelerator.is_main_process:
                tokenizer.save_pretrained(epoch_dir)
                logger.info(f"Model saved at epoch {epoch + 1}")

    # ===== Final save after training completes =====
    accelerator.wait_for_everyone()
    unwrapped_model = accelerator.unwrap_model(model)

    final_model_path = os.path.join(checkpoint_path, "final_model")
    os.makedirs(final_model_path, exist_ok=True)

    # Final model save progress bar
    final_save_progress = tqdm(total=1, desc="Saving final model", position=0, leave=True)
    unwrapped_model.save_pretrained(
        final_model_path,
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save,
    )
    final_save_progress.update(1)
    final_save_progress.close()

    if accelerator.is_main_process:
        # Save tokenizer
        tokenizer.save_pretrained(final_model_path)
        logger.info(f"Final model saved to {final_model_path}")

        # Save full training state
        accelerator.save_state(os.path.join(checkpoint_path, "final_checkpoint"))
        logger.info("Full training state saved")

        # Save configuration file
        with open(os.path.join(final_model_path, "training_args.json"), "w") as f:
            json.dump(cfg.__dict__, f, indent=2)

        # Save evaluation metrics
        metrics = {
            "final_eval_loss": eval_loss.item() if 'eval_loss' in locals() else None,
            "final_perplexity": perplexity if 'perplexity' in locals() else None,
            "total_steps": completed_steps,
            "total_epochs": cfg.num_train_epochs,
            "training_time": time.time() - start_time
        }
        with open(os.path.join(final_model_path, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)

        if cfg.push_to_hub:
            try:
                push_progress = tqdm(total=1, desc="Pushing to Hugging Face Hub", position=0, leave=True)
                tokenizer.push_to_hub(checkpoint_path)
                push_progress.update(1)
                push_progress.close()
                logger.info("Model pushed to Hugging Face Hub")
            except Exception as e:
                logger.error(f"Error pushing to Hub: {e}")

    # Clean resources
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Training time statistics
    training_time = time.time() - start_time
    logger.info(f"Training completed in {training_time / 3600:.2f} hours")

    # Print final training summary
    print("\n" + "=" * 50)
    print(f"Training completed successfully!")
    print(f"Total steps: {completed_steps}")
    print(f"Total epochs: {cfg.num_train_epochs}")
    if 'eval_loss' in locals():
        print(f"Final evaluation loss: {eval_loss.item():.4f}")
        print(f"Final perplexity: {perplexity:.4f}")
    print(f"Total training time: {training_time / 3600:.2f} hours")
    print("=" * 50)

    return unwrapped_model