"""Offline vLLM CUDA smoke test with random, two-layer Llama weights."""
import json
from pathlib import Path

def main():
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from vllm import LLM, SamplingParams
    out = Path(__file__).resolve().parent
    model_dir = out / "tiny-llama"
    torch.manual_seed(42)
    vocabulary = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    vocabulary.update({f"token{i}": i for i in range(4, 64)})
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", pad_token="<pad>", bos_token="<s>", eos_token="</s>")
    fast.save_pretrained(model_dir)
    config = LlamaConfig(vocab_size=64, hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    LlamaForCausalLM(config).half().save_pretrained(model_dir)
    llm = LLM(model=str(model_dir), dtype="float16", enforce_eager=True, max_model_len=64, max_num_seqs=1, gpu_memory_utilization=0.15, seed=42)
    outputs = llm.generate([{"prompt_token_ids": [1, 4, 7]}], SamplingParams(max_tokens=2, temperature=0, ignore_eos=True), use_tqdm=False)
    ids = list(outputs[0].outputs[0].token_ids)
    assert len(ids) == 2, ids
    result = {"engine":"vLLM", "weights":"random local two-layer Llama", "gpu":torch.cuda.get_device_name(), "prompt_ids":[1,4,7], "generated_ids":ids, "enforce_eager":True}
    (out / "engine.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)

if __name__ == "__main__":
    main()
