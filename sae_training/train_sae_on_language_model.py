from functools import partial
from typing import Any, NamedTuple, cast
import numpy as np
import torch
from torch.optim import Adam
from tqdm import tqdm
from transformer_lens import HookedTransformer
from transformer_lens.utils import get_act_name
import matplotlib.pyplot as plt
import os
import json

from huggingface_hub import create_repo, upload_file

from clearml import Logger as ClearMLLogger
from sae_training.activations_store import ActivationsStore
from sae_training.optim import get_scheduler
from sae_training.sparse_autoencoder import SparseAutoencoder


def _log_dict_to_clearml(log_dict: dict[str, Any], step: int, log_file: str = "training_metrics.jsonl") -> None:
    """Report a dict of scalars to ClearML and save to file"""
    # Log to file
    log_entry = {"step": step, **{k: float(v) if isinstance(v, (int, float)) else v for k, v in log_dict.items()}}
    with open(log_file, "a") as f:
        f.write(json.dumps(log_entry) + "\n")
    
    # Log to ClearML
    for key, value in log_dict.items():
        if isinstance(value, (int, float)):
            if "/" in key:
                title, series = key.split("/", 1)
            else:
                title, series = "metrics", key
            ClearMLLogger.current_logger().report_scalar(
                title=title,
                series=series,
                value=float(value),
                iteration=step,
            )


def plot_feature_sparsity_histogram(
    feature_acts: torch.Tensor,
    log_feature_sparsity: torch.Tensor,
    n_training_steps: int,
    d_sae: int,
    save_dir: str = 'feature_sparsity_x16_20000_dead_1e-4'
) -> None:
    """
    Create a histogram of feature sparsity distribution.
    
    Args:
        log_feature_sparsity: Tensor of log10(sparsity) values for each feature
        n_training_steps: Current training step number
        d_sae: Number of SAE features
        save_dir: Directory to save the plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(log_feature_sparsity.cpu().numpy(), bins=50, edgecolor='black', alpha=0.7)
    ax.set_xlabel('log10(feature sparsity)', fontsize=12)
    ax.set_ylabel('Number of features', fontsize=12)
    ax.set_title(f'Feature Sparsity Distribution (step {n_training_steps})', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # Добавляем вертикальные линии для важных порогов
    ax.axvline(-6, color='red', linestyle='--', alpha=0.5, label='1e-6 (dead threshold)')
    ax.axvline(-5, color='orange', linestyle='--', alpha=0.5, label='1e-5')
    
    # Линия для равномерного распределения при L0=50
    l0 = (feature_acts > 0).float().sum(-1).mean().item()
    uniform_sparsity = l0 / d_sae
    ax.axvline(np.log10(uniform_sparsity), color='blue', linestyle=':', alpha=0.7, 
               label=f'uniform ({uniform_sparsity:.2e})')
    
    ax.legend()
    
    # Сохраняем в локальную директорию
    os.makedirs(save_dir, exist_ok=True)
    save_path = f'{save_dir}/sparsity_step_{n_training_steps:06d}.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    


def log_training_metrics(
    sparse_autoencoder: SparseAutoencoder,
    optimizer,
    feature_acts: torch.Tensor,
    mse_loss: torch.Tensor,
    l1_loss: torch.Tensor,
    ghost_grad_loss: torch.Tensor,
    feature_sparsity,
    n_forward_passes_since_fired: torch.Tensor,
    ghost_grad_neuron_mask: torch.Tensor,
    n_training_steps: int,
    n_training_tokens: int
):
    """Log training metrics to ClearML"""
    
    # metrics for currents acts
    l0 = (feature_acts > 0).float().sum(-1).mean()
    current_learning_rate = optimizer.param_groups[0]["lr"]

    _log_dict_to_clearml(
        {
            # losses
            "losses/ration_train_loss": mse_loss.item(),
            #"losses/l1_loss": l1_loss.item() / sparse_autoencoder.l1_coefficient,
            #"losses/ghost_grad_loss": ghost_grad_loss.item(),
            # metrics
            "metrics/l0": l0.item(),
            # sparsity
            "sparsity/mean_steps_since_fired": n_forward_passes_since_fired.mean().item(),
            #"sparsity/n_passes_since_fired_over_threshold": ghost_grad_neuron_mask.sum().item(),
            #"sparsity/below_1e-5": (feature_sparsity < 1e-5).float().mean().item(),  # Доля фич активирующихся реже 10 раз на млн токенов
            #"sparsity/below_1e-6": (feature_sparsity < 1e-6).float().mean().item(),  # Доля фич активирующихся реже 1 раза на млн токенов
            "sparsity/dead_features": (feature_sparsity < sparse_autoencoder.cfg.dead_feature_threshold).float().mean().item(),
            "details/n_training_tokens": n_training_tokens,
            #"details/current_learning_rate": current_learning_rate,
        },
        step=n_training_steps,
    )


def check_and_resample_dead_features(
    sparse_autoencoder: SparseAutoencoder,
    model: HookedTransformer,
    optimizer,
    activation_store: ActivationsStore,
    scheduler,
    n_activations_on_N_tokens: torch.Tensor,
    N_tokens_from_last_reset: int,
    n_training_steps: int,
    use_clearml: bool = True,
):
    """
    Check for dead features, log sparsity metrics, and resample if needed.
    
    """
    feature_sparsity = n_activations_on_N_tokens / N_tokens_from_last_reset
    
    # Identify dead neurons
    if sparse_autoencoder.cfg.dead_feature_estimation_method == "no_fire":
        dead_neuron_indices = (n_activations_on_N_tokens == 0).nonzero(as_tuple=False)[:, 0]
    elif sparse_autoencoder.cfg.dead_feature_estimation_method == "frequency":
        dead_neuron_indices = (feature_sparsity < sparse_autoencoder.cfg.dead_feature_threshold).nonzero(as_tuple=False)[:, 0]
    
    steps_before_reset = 0
    increment = 0.0
    current_lr = 0.0
    
    # Resample if needed
    if len(dead_neuron_indices) > 0:
        
        if len(dead_neuron_indices) > sparse_autoencoder.cfg.resample_batches * sparse_autoencoder.cfg.store_batch_size:
            print("Warning: more dead neurons than number of tokens. Consider sampling more tokens when resampling.")
        
        sparse_autoencoder.resample_neurons_anthropic(
            dead_neuron_indices, 
            model,
            optimizer, 
            activation_store
        )

        if use_clearml:
            n_resampled_neurons = min(len(dead_neuron_indices), sparse_autoencoder.cfg.store_batch_size * sparse_autoencoder.cfg.resample_batches)
            
            _log_dict_to_clearml(
                {
                    "metrics/n_resampled_neurons": n_resampled_neurons,
                },
                step=n_training_steps,
            )
            
        # Temporarily reduce learning rate after resampling
        current_lr = scheduler.get_last_lr()[0]
        reduced_lr = current_lr / 10_000
        increment = (current_lr - reduced_lr) / 10_000
        optimizer.param_groups[0]['lr'] = reduced_lr
        steps_before_reset = 10_000
    else:
        print("No dead neurons, skipping resampling")
    
    return steps_before_reset, increment, current_lr


def train_sae_on_language_model(
    model: HookedTransformer,
    sparse_autoencoder: SparseAutoencoder,
    activation_store: ActivationsStore,
    batch_size: int = 1024,
    use_clearml: bool = True,
    clearml_log_frequency: int = 50,
):

    total_training_tokens = sparse_autoencoder.cfg.total_training_tokens
    total_training_steps = total_training_tokens // batch_size
    n_training_steps = 0
    n_training_tokens = 0
    steps_before_reset = 0
    
    # track active features
    n_activations_on_N_tokens = torch.zeros(sparse_autoencoder.cfg.d_sae, device=sparse_autoencoder.cfg.device)
    n_forward_passes_since_fired = torch.zeros(sparse_autoencoder.cfg.d_sae, device=sparse_autoencoder.cfg.device)
    N_tokens_from_last_reset = 0
    
    optimizer = Adam(sparse_autoencoder.parameters(),
                     lr = sparse_autoencoder.cfg.lr)
    scheduler = get_scheduler(
        sparse_autoencoder.cfg.lr_scheduler_name,
        optimizer = optimizer,
        warm_up_steps = sparse_autoencoder.cfg.lr_warm_up_steps, 
        training_steps = total_training_steps,
        lr_end = sparse_autoencoder.cfg.lr / 10, # heuristic for now. 
    )
    sparse_autoencoder.initialize_b_dec(activation_store)
    

    if sparse_autoencoder.cfg.use_tqdm:
        pbar = tqdm(total=total_training_tokens, desc="Training SAE")

    # training    
    while n_training_tokens < total_training_tokens:
        
        sparse_autoencoder.train()
        # Make sure the W_dec is still zero-norm
        sparse_autoencoder.set_decoder_norm_to_unit_norm()


        # Check for dead features and resample
        if ((n_training_steps + 1) % sparse_autoencoder.cfg.dead_feature_window == 0) and N_tokens_from_last_reset > 0:
            steps_before_reset, increment, current_lr = check_and_resample_dead_features(
                sparse_autoencoder=sparse_autoencoder,
                model=model,
                optimizer=optimizer,
                activation_store=activation_store,
                scheduler=scheduler,
                n_activations_on_N_tokens=n_activations_on_N_tokens,
                N_tokens_from_last_reset=N_tokens_from_last_reset,
                n_training_steps=n_training_steps,
                use_clearml=use_clearml,
            )
           
        # если у нас стал позитивным счетчик, то ждем некоторое время плавно изменяя параметры. 
        if (steps_before_reset > 0) and n_training_steps > 0:
            steps_before_reset -= 1
            optimizer.param_groups[0]['lr'] += increment
            if steps_before_reset == 0:
                optimizer.param_groups[0]['lr'] = current_lr
        # иначе изменяем по классике
        else:
            scheduler.step()

        optimizer.zero_grad()
        
        ghost_grad_neuron_mask = (n_forward_passes_since_fired > sparse_autoencoder.cfg.dead_feature_window).bool()
        next_batch = activation_store.next_batch()

        
        sae_in = next_batch
        # Forward and Backward Passes
        _, feature_acts, loss, mse_loss, l1_loss, ghost_grad_loss = sparse_autoencoder(
            sae_in,
            ghost_grad_neuron_mask,
            mse_target=sae_in
        )
       
        loss.backward()
        sparse_autoencoder.remove_gradient_parallel_to_decoder_directions()
        optimizer.step()

        # reset counters, log statistics. Find dead features not in any such iteration.
        if ((n_training_steps + 1) % sparse_autoencoder.cfg.feature_sampling_window == 0) and (N_tokens_from_last_reset > 0):
            
            feature_sparsity = n_activations_on_N_tokens / N_tokens_from_last_reset
            log_feature_sparsity = torch.log10(feature_sparsity + 1e-10)
            
            # Создаем и сохраняем гистограмму
            plot_feature_sparsity_histogram(feature_acts, log_feature_sparsity, n_training_steps, sparse_autoencoder.cfg.d_sae)

            n_activations_on_N_tokens = torch.zeros(sparse_autoencoder.cfg.d_sae, device=sparse_autoencoder.cfg.device)
            N_tokens_from_last_reset = 0
      
        did_fire = ((feature_acts > 0).float().sum(-2) > 0)
        n_forward_passes_since_fired += 1
        n_forward_passes_since_fired[did_fire] = 0
        
        n_training_tokens += batch_size
        
        if (n_training_steps % 100 == 0) and torch.cuda.is_available():
            torch.cuda.empty_cache()

        with torch.no_grad():
            # Calculate the sparsities
            n_activations_on_N_tokens += (feature_acts.abs() > 0).float().sum(0)
            N_tokens_from_last_reset += batch_size

            if ((n_training_steps + 1) % clearml_log_frequency == 0) and (N_tokens_from_last_reset > 0):

                log_training_metrics(
                    sparse_autoencoder=sparse_autoencoder,
                    optimizer=optimizer,
                    feature_acts=feature_acts,
                    mse_loss=mse_loss,
                    l1_loss=l1_loss,
                    ghost_grad_loss=ghost_grad_loss,        
                    feature_sparsity = n_activations_on_N_tokens / N_tokens_from_last_reset,
                    n_forward_passes_since_fired=n_forward_passes_since_fired,
                    ghost_grad_neuron_mask=ghost_grad_neuron_mask,
                    n_training_steps=n_training_steps,
                    n_training_tokens=n_training_tokens
                )
                
            # eval
            if ((n_training_steps + 1) % (clearml_log_frequency * 10) == 0):
                sparse_autoencoder.eval()
                run_evals(sparse_autoencoder, activation_store, model, n_training_steps)
                sparse_autoencoder.train()
            
            # progress
            if sparse_autoencoder.cfg.use_tqdm and pbar is not None:
                pbar.update(batch_size)

        n_training_steps += 1

   
    return sparse_autoencoder


@torch.no_grad()
def run_evals(sparse_autoencoder: SparseAutoencoder, activation_store: ActivationsStore, model: HookedTransformer, n_training_steps: int):
    
    hook_point = sparse_autoencoder.cfg.hook_point
    
    #
    eval_tokens = activation_store.get_batch_tokens()
    
    # Get Reconstruction Score
    recons_score, ntp_loss, recons_loss = get_recons_loss(sparse_autoencoder, model, eval_tokens)
    
    _, cache = model.run_with_cache(eval_tokens, prepend_bos=False, names_filter=[hook_point])
    original_act = cache[sparse_autoencoder.cfg.hook_point]
        
    sae_out, feature_acts, _, _, _, _ = sparse_autoencoder(original_act)
    
    del cache
    
    if "cuda" in str(model.cfg.device):
        torch.cuda.empty_cache()
    
    l2_norm_in = torch.norm(original_act, dim=-1)
    l2_ratio = torch.norm(sae_out - original_act, dim=-1) / l2_norm_in
    
    _log_dict_to_clearml(
        {
            # l2 norms
            "metrics/eval_l2_norm": l2_norm_in.mean().item(),
            "metrics/eval_l2_ratio": l2_ratio.mean().item(),
            
            # CE Loss
            "metrics/eval_CE_loss_score": recons_score.item(),
            "metrics/eval_CE_loss_without_sae": ntp_loss.item(),
            "metrics/eval_CE_loss_with_sae": recons_loss.item(),
        },
        step=n_training_steps
    )
    
    
    

@torch.no_grad()
def get_recons_loss(sparse_autoencoder, model, batch_tokens):
    hook_point = sparse_autoencoder.cfg.hook_point
    loss = model(batch_tokens, return_type="loss")


    def replacement_hook(activations, hook):
        """Replace activations with SAE reconstruction"""
        return sparse_autoencoder.forward(activations)[0].to(activations.dtype)

    recons_loss = model.run_with_hooks(
        batch_tokens,
        return_type="loss",
        fwd_hooks=[(hook_point, replacement_hook)],
    )

    score = (recons_loss) / (loss)

    return score, loss, recons_loss




