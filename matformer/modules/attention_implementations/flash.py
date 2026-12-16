from matformer.matformer_registry import registry
# attention/flash.py
import torch
import torch.nn as nn
from typing import Optional
from matformer.dataclasses.tensors_dataclasses import TensorDC, NormalTensor, PaddedTensor, UnpaddedTensor,UnpaddedTensor,PaddedTensor
try:
    from flash_attn import flash_attn_func,flash_attn_qkvpacked_func,flash_attn_varlen_func,flash_attn_varlen_qkvpacked_func
except:
    pass

@registry.register(
    'attention', 'normal', 'flash',
    requires=['flash_attn'],
    priority=10,
    constraints={'softcap': False}, # tanh softcapping is not implemented
    metadata={
        'tensor_order_input': 'BSHD',
        'tensor_order_qkv_packed_input': 'BS3HD',
        'tensor_order_qkv_packed_output': 'BS3HD',
        'tensor_order_output': 'BSHD',
        'supports_unpadding': True,
        'supports_packed_qkv': True,
        'supports_sliding_window': True,
        'supports_alibi': True,
        'supports_gqa': True
    }
)
class FlashAttentionKernel(nn.Module):
    @staticmethod
    def _test():
        """flash-attn can be installed and still be useless here: no GPU at all, or a wheel built
        for another torch/CUDA version, which blows up only when a kernel is really launched.
        The registry runs this once per process, at instantiation time."""
        from flash_attn import flash_attn_func
        if not torch.cuda.is_available():
            raise RuntimeError("flash-attn requires a CUDA device, none is available")
        q, k, v = (torch.zeros(1, 2, 1, 16, dtype=torch.float16, device='cuda') for _ in range(3))
        flash_attn_func(q, k, v, causal=True)
        return True

    @staticmethod
    def _test_config(device=None, **_):
        if device is not None and torch.device(device).type != "cuda":
            return False
        if not registry.default_constraints.get("is_training") and torch.get_default_dtype() not in (torch.float16, torch.bfloat16):
            return False
        return True
    
    def __init__(self, nheads, head_dim, is_causal, sliding_window, positional_encoding, cache, device, attn_logit_softcap=None, **kwargs):
        super().__init__()
        self.nheads = nheads
        self.head_dim = head_dim
        self.is_causal = is_causal
        self.sliding_window = sliding_window
        self.cache = cache
        
        # Alibi initialization
        if 'alibi' in positional_encoding:
            #alibi_slopes = torch.tensor(cache.get_alibi_slopes(nheads, device=torch.device(device), dtype=torch.float32),dtype=torch.float32)
            self.register_buffer('alibi_slopes', cache.get_alibi_slopes(nheads, device=torch.device(device), dtype=torch.float32))
        else:
            self.register_buffer('alibi_slopes', None)
    
    def forward(self, qkv=None, q=None, k=None, v=None, query_input=None, key_input=None, **kwargs):   
        """
        By default, PaddedTensor are automatically Unpadded because flash attention doesn't support padding mask
        """
        if self.sliding_window is not None:
            # Matformer / HF semantics: exclusive |q - k| < sliding_window; flash-attn window_size is inclusive.
            w = self.sliding_window - 1
            sliding_window = (w, 0 if self.is_causal else w)
        else:
            sliding_window = (-1, -1)

        if key_input is None:
            key_input = query_input
            
        #if qkv is not None:
        #    qkv = qkv.unflatten(-1, [3, self.nheads, self.head_dim])  # (B, S, 3, H, Hd)
            
        if isinstance(query_input, UnpaddedTensor):
            # Version with Unpadding
            device = (qkv if qkv is not None else q).device
            cu_q = query_input.cu_seqlens_device(device, torch.int32)
            cu_k = key_input.cu_seqlens_device(device, torch.int32)
            
            alibi_slopes = self.alibi_slopes
            
            if qkv is not None:
                return flash_attn_varlen_qkvpacked_func(
                    qkv,
                    cu_seqlens=cu_q,
                    max_seqlen=query_input.max_seq_len,
                    alibi_slopes=alibi_slopes,
                    causal=self.is_causal,
                    window_size=sliding_window
                )
            else:
                return flash_attn_varlen_func(
                    q, k, v,
                    cu_seqlens_q=cu_q,
                    cu_seqlens_k=cu_k,
                    max_seqlen_q=query_input.max_seq_len,
                    max_seqlen_k=key_input.max_seq_len,
                    alibi_slopes=alibi_slopes,
                    causal=self.is_causal,
                    window_size=sliding_window
                )
        
        # Version with Padding
        alibi_slopes = self.alibi_slopes
        
        if qkv is not None:
            return flash_attn_qkvpacked_func(
                qkv,
                alibi_slopes=alibi_slopes,
                causal=self.is_causal,
                window_size=sliding_window
            )
        else:
            return flash_attn_func(
                q, k, v,
                alibi_slopes=alibi_slopes,
                causal=self.is_causal,
                window_size=sliding_window
            )

