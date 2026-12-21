"""Verify the actual attention forward/backward path before a server batch."""
import argparse
import json
import importlib.metadata


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--require-gpu',action='store_true')
    p.add_argument('--config',help='Also check the configured attention head size/dtype/sequence length')
    args=p.parse_args(argv)
    import jax
    import jax.numpy as jnp
    from modules.MultiHeadAttention import attention_fn
    if args.require_gpu and jax.default_backend()!='gpu':
        raise RuntimeError('GPU required, but JAX is not using GPU; install pinned CUDA-enabled JAX')
    packages={name:importlib.metadata.version(name) for name in ('jax','jaxlib','flax','optax','scipy')}
    if jax.default_backend()=='gpu':
        import torch
        import triton
        packages.update(torch=torch.__version__,triton=triton.__version__)
    qkv=jax.random.normal(jax.random.key(42),(1,8,3,4,16))
    bias=jnp.zeros((1,8,8),jnp.float32)
    loss,grad=jax.value_and_grad(lambda q: jnp.square(attention_fn(qkv=q,bias=bias)).mean())(qkv)
    jax.block_until_ready((loss,grad))
    if not bool(jnp.isfinite(loss)) or not bool(jnp.isfinite(grad).all()):
        raise RuntimeError('Attention produced nonfinite forward/backward values')
    configured_check=None
    if args.config:
        from benchmarks.common import read_json
        cfg=read_json(args.config)
        mc=cfg['model']
        dims=mc.get('embed_dim',128)
        heads=mc.get('num_heads',4)
        dims=[dims,dims] if isinstance(dims,int) else dims
        heads=[heads,heads] if isinstance(heads,int) else heads
        sequence=cfg['source_size']
        for dim,head in zip(dims,heads):
            q=jax.random.normal(jax.random.key(43),(1,sequence,3,head,dim//head),dtype=jnp.dtype(mc.get('dtype','bfloat16')))
            b=jnp.zeros((1,sequence,sequence),dtype=q.dtype)
            value,gradient=jax.value_and_grad(lambda x:jnp.square(attention_fn(qkv=x,bias=b,softcap=mc.get('softcap',30.))).astype(jnp.float32).mean())(q)
            jax.block_until_ready((value,gradient))
            if not bool(jnp.isfinite(value)) or not bool(jnp.isfinite(gradient).all()):
                raise RuntimeError('Configured attention forward/backward failed')
        configured_check=dict(sequence_length=sequence,embed_dim=dims,num_heads=heads,dtype=mc.get('dtype','bfloat16'),status='passed')
    print(json.dumps(dict(packages=packages,devices=[str(d) for d in jax.devices()],
                          attention_forward_backward='passed',configured_attention=configured_check),indent=2))


if __name__=='__main__':
    main()
