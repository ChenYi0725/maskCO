"""Verify the actual attention forward/backward path before a server batch."""
import argparse
import json
import importlib.metadata


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--require-gpu',action='store_true')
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
    print(json.dumps(dict(packages=packages,devices=[str(d) for d in jax.devices()],
                          attention_forward_backward='passed'),indent=2))


if __name__=='__main__':
    main()
