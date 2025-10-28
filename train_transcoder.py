import os
from dotenv import load_dotenv


load_dotenv()

os.environ['CLEARML_CHECK_VERSION'] = '0'

import torch
from clearml import Task

from sae_training.config import LanguageModelSAERunnerConfig
from sae_training.utils import LMSparseAutoencoderSessionloader
from sae_training.train_sae_on_language_model import train_sae_on_language_model

def get_project_name(model_name: str, hook_point: str) -> str:
    return f"Qwen_sae_training_{model_name.split('/')[-1]}_{hook_point.split('.')[-1]}-SAE"

cfg = LanguageModelSAERunnerConfig(
    
    hook_point_layer = 15,
    hook_point = "blocks.15.hook_resid_pre",
    d_in = 4096,
    dataset_path = "Skylion007/openwebtext",
    is_dataset_tokenized=False,
    model_name='Qwen/Qwen3-8B',

    # SAE Parameters
    expansion_factor = 32,
    b_dec_init_method = "mean",
    
    # Training Parameters
    l1_coefficient = 5e-6,
    lr_scheduler_name="constantwithwarmup",
    train_batch_size = 2048,  
    context_size = 128,
    lr_warm_up_steps=500, 
    lr = 4e-4,
    
    # Activation Store Parameters
    n_batches_in_buffer = 32,  
    total_training_tokens = 40_000_000,
    store_batch_size = 16,  

    # Dead Neurons and Sparsity
    use_ghost_grads=False,
    resample_batches=1028,
    dead_feature_window=20000, # раз в этот шаг смотрим мертвые нейроны.
    dead_feature_threshold = 1e-8,
    feature_sampling_window = 1000, # раз в этот шаг зануляем счетчики.

    # Logging
    log_to_clearml = True,  
    clearml_log_frequency = 50, 
    clearml_project = "SAE with resampling",
    clearml_task_name = "Test",
    
    # Misc
    use_tqdm = True,
    device = "cuda",
    seed = 42,
    checkpoint_path = "Qwen_SAE",
    dtype = torch.float32, 

)

print(f"Checkpoint path: {cfg.checkpoint_path}")
print(cfg)


if torch.cuda.is_available():
    torch.cuda.empty_cache()
    print(f"GPU memory before loading: {torch.cuda.memory_allocated()/1024**3:.2f} GB")

loader = LMSparseAutoencoderSessionloader(cfg)
model, sparse_autoencoder, activations_loader = loader.load_session()

if torch.cuda.is_available():
    print(f"GPU memory after loading: {torch.cuda.memory_allocated()/1024**3:.2f} GB")


if cfg.log_to_clearml:
    clearml_task = Task.init(
        project_name=get_project_name(cfg.model_name, cfg.hook_point),
        task_name="sae-training-with-resample",
        output_uri=None,
        auto_connect_frameworks={'matplotlib': False, 'pytorch': False}
    )


# train SAE
sparse_autoencoder = train_sae_on_language_model(
    model=model,
    sparse_autoencoder=sparse_autoencoder,
    activation_store=activations_loader,
    batch_size=cfg.train_batch_size,
    use_clearml=cfg.log_to_clearml,  
    clearml_log_frequency=cfg.clearml_log_frequency
)

# save sae to checkpoints folder 
path = f"{cfg.checkpoint_path}/final_16x_3000_1e4_{sparse_autoencoder.get_name()}.pt"
sparse_autoencoder.save_model(path)