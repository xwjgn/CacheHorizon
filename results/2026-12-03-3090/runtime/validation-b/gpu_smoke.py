import json
import platform

import torch
import transformers
from transformers import LlamaConfig, LlamaForCausalLM

torch.manual_seed(314159)
assert torch.cuda.is_available()
assert torch.cuda.get_device_capability(0) == (8, 6)
device = torch.device("cuda:0")
values = torch.arange(4, device=device, dtype=torch.float32)
assert torch.equal(values @ values, torch.tensor(14.0, device=device))
config = LlamaConfig(
    vocab_size=97, hidden_size=32, intermediate_size=64,
    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=None,
)
config._attn_implementation = "eager"
model = LlamaForCausalLM(config).to(device=device, dtype=torch.float32).eval()
inputs = torch.tensor([[1, 5, 8, 13]], dtype=torch.long, device=device)
with torch.inference_mode():
    result = model.generate(
        input_ids=inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=2,
        do_sample=False, use_cache=True, pad_token_id=0, disable_compile=True,
        return_dict_in_generate=True, output_scores=True,
    )
torch.cuda.synchronize()
assert next(model.parameters()).is_cuda and result.sequences.is_cuda
assert result.sequences.shape == (1, 6)
assert len(result.scores) == 2 and all(s.is_cuda and torch.isfinite(s).all().item() for s in result.scores)
print(json.dumps(dict(
    passed=True, python=platform.python_version(), torch=torch.__version__,
    transformers=transformers.__version__, cuda_runtime=torch.version.cuda,
    device=torch.cuda.get_device_name(device), capability=torch.cuda.get_device_capability(device),
    compiled_archs=torch.cuda.get_arch_list(), dot_product=values.dot(values).item(),
    input_ids=inputs.tolist(), output_ids=result.sequences.tolist(), generated_tokens=2,
    model="random tiny Llama", attention=model.config._attn_implementation,
    dtype=str(next(model.parameters()).dtype), peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
), indent=2))
