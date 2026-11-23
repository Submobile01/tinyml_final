"""Shared FLM/FMLM inference and explicit simulated low-bit formats."""
import torch
from run import load_model, qdq, fp8_qdq
from schedule import alpha_to_gamma, gamma_to_alpha


def target_layers(model):
    layers={n:m for n,m in model.named_modules() if n.startswith('blocks.')
            and isinstance(m,torch.nn.Linear) and 'adaLN' not in n}
    assert len(layers)==48
    return layers


def fp4_round(x):
    """E2M1, nearest-even, saturating finite values. No rotation or stochastic rounding."""
    values=x.new_tensor([0.,.5,1.,1.5,2.,3.,4.,6.])
    mids=x.new_tensor([.25,.75,1.25,1.75,2.5,3.5,5.])
    ax=x.abs().contiguous()
    index=torch.bucketize(ax,mids)
    tie=(index<7)&(ax==mids[index.clamp(max=6)])&((index%2)==1)
    index=index+tie.long()
    return values[index]*x.sign()


def scales_for(weight,fmt):
    group=128 if fmt=='int4' else 16
    if weight.shape[-1]%group:
        raise ValueError('Input dimension must be divisible by group size')
    blocks=weight.float().reshape(*weight.shape[:-1],-1,group)
    maxima=blocks.abs().amax(-1)
    if fmt=='int4':
        scales=maxima.clamp_min(1e-12)/7
    elif fmt=='nvfp4':
        # NVFP4 two-level scaling: FP32 per tensor; E4M3 per 16 elements.
        global_scale=weight.float().abs().amax().clamp_min(1e-30)/(448*6)
        block_scales=(maxima/(6*global_scale)).clamp(0,448).to(torch.float8_e4m3fn).float()
        scales=block_scales*global_scale
    else:
        raise ValueError(fmt)
    return scales,group


def round_scaled(x,scale,fmt):
    normalized=x.float()/scale.clamp_min(1e-30)
    rounded=normalized.round().clamp(-7,7) if fmt=='int4' else fp4_round(normalized)
    return rounded*scale


def block_qdq(x,fmt):
    scales,group=scales_for(x,fmt)
    result=round_scaled(x.float().reshape(*x.shape[:-1],-1,group),scales.unsqueeze(-1),fmt)
    return result.reshape_as(x).to(x.dtype)


def model_probs(model,z,tau,target=None):
    logits=model(z,tau,target,use_jvp_attn=True)
    return (30*torch.tanh(logits/30)).log_softmax(-1).exp()


def initial_noise(model,seed,first,batch,length=1024):
    device=next(model.parameters()).device
    return torch.cat([torch.randn((1,length,model.vocab_size),device=device,
                      generator=torch.Generator(device=device).manual_seed(seed+first+i))
                      for i in range(batch)])


@torch.inference_mode()
def walk(model,kind,steps,z,luts,observer=None):
    tau=torch.linspace(0,1,steps+1,device=z.device)
    times=alpha_to_gamma(tau,luts[0])
    batch=z.shape[0]
    for i in range(steps):
        current=tau[i].expand(batch)
        target=None
        if kind=='fmlm':
            # Keep the upstream gamma=0 round trip, including float32 rounding.
            sigma_target=1-times[i+1].expand(batch)
            sigma_tilde=sigma_target*torch.sqrt(torch.tensor(1.0))
            t_tilde=1-sigma_tilde
            target=gamma_to_alpha(t_tilde,luts[1])
        if observer: observer('before',i,z,None,current,target)
        probs=model_probs(model,z,current,target)
        if observer: observer('after',i,z,probs,current,target)
        if i==steps-1:
            return probs.argmax(-1).cpu()
        if kind=='flm':
            velocity=(probs-z)/(1-times[i]+1e-5)
            z=z+(times[i+1]-times[i])*velocity
        elif kind=='fmlm':
            t_curr=times[i].expand(batch).view(-1,1,1)
            next_t=t_tilde.view(-1,1,1)
            z=(1-next_t)/(1-t_curr)*z+(next_t-t_curr)/(1-t_curr)*probs
        else:
            raise ValueError(kind)


def apply_recipe(model,recipe,calibration=None):
    layers=target_layers(model)
    keep=set()
    if recipe=='nvfp4_gptq_mp16':
        keep=set(calibration['ranking'][:16])
    records=[]
    for name,layer in layers.items():
        mode='fp8' if name in keep else recipe
        with torch.no_grad():
            if mode=='none':
                pass
            elif mode=='w8a8':
                layer.weight.copy_(qdq(layer.weight,8))
            elif mode=='fp8':
                layer.weight.copy_(fp8_qdq(layer.weight))
            elif 'gptq' in mode:
                fmt='int4' if mode.startswith('int4') else 'nvfp4'
                layer.weight.copy_(calibration[fmt][name].to(layer.weight.device))
            else:
                layer.weight.copy_(block_qdq(layer.weight,'int4' if mode.startswith('int4') else 'nvfp4'))
        activation='bf16'
        if mode=='w8a8':
            layer.register_forward_pre_hook(lambda m,a:(qdq(a[0],8),))
            activation='int8_per_token'
        elif mode=='fp8':
            layer.register_forward_pre_hook(lambda m,a:(fp8_qdq(a[0]),))
            activation='fp8_per_tensor'
        elif mode.endswith('w4a4') or mode=='nvfp4_gptq_mp16':
            layer.register_forward_pre_hook(lambda m,a:(block_qdq(a[0],'nvfp4'),))
            activation='nvfp4_16'
        records.append(dict(name=name,recipe=mode,activation=activation))
    return records
