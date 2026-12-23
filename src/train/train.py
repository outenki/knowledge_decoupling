import random
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
from transformers import AutoTokenizer
from transformers import set_seed
import numpy as np

from src.lib.dataset import load_dataset_for_training
from src.lib.trainer import train_model_with_data, init_wandb_run
from src.lib.model import (
    enable_llama_upcycling,
    freeze_parameters,
    load_model_from_config_random,
    load_model_from_pretrained,
)
from src.lib.utils import add_tokens


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)

DECAY_RATE = 0.9
# random.seed(42)


@hydra.main(
    version_base=None,
    config_path="../../config/train",
    config_name="_"
)
def main(cfg: DictConfig):
    upcycling = cfg.model.get("upcycling", False)
    if upcycling and (not cfg.model.init_model or cfg.model.freeze_layers != 0):
        raise ValueError("Upcycling requires model.init_model and model.freeze_layers=0.")

    # === Save a copy of the config for later reference
    Path(cfg.output.path).mkdir(parents=True, exist_ok=True)

    print(OmegaConf.to_yaml(cfg))
    with open(Path(cfg.output.path) / "config.yaml", "w") as f:
        f.write(OmegaConf.to_yaml(cfg))

    print(">>> CUDA available:", torch.cuda.is_available())
    print(">>> GPU count:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        print(f">>> GPU {i}: {torch.cuda.get_device_name(i)}")

    if cfg.training.attn_implementation == "flash_attention_3":
        # Hack to make flash attention 3 work
        import transformers.modeling_utils as mu
        mu.FLASH_ATTENTION_COMPATIBILITY_MATRIX[3]["pkg_availability_check"] = lambda: True

    # === Load model
    model = None
    if cfg.model.init_model:
        print(">>> Loading init model from pretrained model:", cfg.model.init_model)
        model = load_model_from_pretrained(cfg.model.init_model, cfg.training.attn_implementation)
        print(">>> Init model loaded. Config:", model.config)
        tokenizer = AutoTokenizer.from_pretrained(cfg.model.init_model)
    else:
        assert cfg.model.config is not None, "model.config is required"
        seed = cfg.seed
        set_all_seeds(seed)
        model = load_model_from_config_random(
            cfg.model.config,
            cfg.training.attn_implementation,
            architecture_config=cfg.model.architecture
        )
        print(">>> Randomly initialized model. Config:", model.config)
        print(f"Loading tokenizer from: {cfg.model.tokenizer}")
        tokenizer = AutoTokenizer.from_pretrained(cfg.model.tokenizer)

    
    if tokenizer.vocab_size is None or tokenizer.vocab_size == 0:
        print(">>> Tokenizer vocab size is 0 or None")
        print(f"Loading tokenizer from: {cfg.model.config}")
        tokenizer = AutoTokenizer.from_pretrained(cfg.model.config)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    assert model is not None

    if upcycling:
        if len(tokenizer) > model.get_input_embeddings().num_embeddings:
            raise ValueError("The base tokenizer exceeds the frozen embedding vocabulary.")
        enable_llama_upcycling(model)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f">>> Upcycling: {trainable_params:,} trainable parameters in the added layer.")

    model.save_pretrained(Path(cfg.output.path) / "init_model")
    tokenizer.save_pretrained(Path(cfg.output.path) / "init_model")

    if not upcycling:
        tokenizer = add_tokens(tokenizer)
        if cfg.model.freeze_layers != 0:
            freeze_parameters(model, cfg.model.freeze_layers)
            print(f">>> Frozen the bottom {cfg.model.freeze_layers} layers.")

        if len(tokenizer) != model.get_input_embeddings().num_embeddings:
            print(f">>> Resizing model embeddings from {model.get_input_embeddings().num_embeddings} to {len(tokenizer)}")
            model.resize_token_embeddings(len(tokenizer))
    print(f"Tokenizer vocab size: {tokenizer.vocab_size}, pad token id: {tokenizer.pad_token_id}")
    

    # === train model
    if "skip" in cfg.training and cfg.training.skip:
        print(">>> Skipping training as per config.")
        return
    train_dataset, eval_dataset = load_dataset_for_training(cfg.data.paths, cfg.data.limits, cfg.data.shuffle)
    wandb_run = init_wandb_run(cfg.output.path, cfg.wandb.group, cfg.wandb.tags)
    model = train_model_with_data(
        model, train_dataset, eval_dataset, wandb_run,
        output_path=cfg.output.path,
        batch_size=cfg.training.batch_size,
        epochs=cfg.training.epochs,
        checkpoints_per_epoch=cfg.training.checkpoints_per_epoch,
        eval_strategy=cfg.training.eval_strategy,
        save_checkpoints_num=cfg.training.save_checkpoints_num,
        learning_rate=cfg.training.learning_rate,
        lr_scheduler=cfg.training.get("lr_scheduler", "wsd"),
        attn_implementation=cfg.training.attn_implementation,
        seed=cfg.seed,
        checkpoint=cfg.model.checkpoint,
        upcycling=upcycling,
    ) 
    wandb_run.finish()
    print(f">>> Save model to: {cfg.output.path}")
    model.save_pretrained(Path(cfg.output.path))
    tokenizer.save_pretrained(Path(cfg.output.path))


if __name__ == "__main__":
    main()
