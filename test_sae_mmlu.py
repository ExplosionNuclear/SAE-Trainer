import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM

from sae_training.sparse_autoencoder import SparseAutoencoder

DEVICE = "cuda"
DTYPE = torch.bfloat16

model_name = "Qwen/Qwen3-8B"
tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
hf_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=DTYPE,
    trust_remote_code=True,
    device_map="auto",
)
hf_model.eval()


sae = SparseAutoencoder.load_from_pretrained(
    "Qwen_SAE/final_32x_sparse_autoencoder_Qwen/Qwen3-8B_blocks.15.hook_resid_pre_131072.pt"
)
sae = sae.to(DEVICE).eval()

ALPHA = 1.0

@torch.no_grad()
def sae_inplace(h):
    original_dtype = h.dtype
    h_float32 = h.float()
    sae_output = sae(h_float32)
    out = sae_output[0] if isinstance(sae_output, (tuple, list)) else sae_output
    return ((1-ALPHA)*h + ALPHA*out.to(original_dtype))

target_layer_id = 15

def pre_hook(module, inputs):
    hidden_states = inputs[0]
    hidden_states = hidden_states.to(next(module.parameters()).dtype)
    return (sae_inplace(hidden_states),) + inputs[1:]

layer = hf_model.model.layers[target_layer_id]
handle = layer.register_forward_pre_hook(pre_hook, with_kwargs=False)

lm = HFLM(pretrained=hf_model, tokenizer=tok) 

results = simple_evaluate(
    model=lm,
    tasks=["mmlu"],
    batch_size=32,
)
print(results["results"]["mmlu"])
