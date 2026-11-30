"""Audited inference-only bounds extension and reference-video memoization."""
import inspect,textwrap,types,contextlib

def enable_fifth_loop(mot):
    cls=type(mot)
    for name in ('set_inference_loops','forward_joint_core'):
        old=getattr(cls,name)
        source=textwrap.dedent(inspect.getsource(old))
        needle='(1, 2, 3, 4)'
        assert source.count(needle)==1,(name,source)
        patched=source.replace(needle,'(1, 2, 3, 4, 5)')
        scope=dict(old.__globals__);exec(compile(patched,'<audited-loop5-bounds>','exec'),scope)
        setattr(mot,name,types.MethodType(scope[name],mot))
    assert mot.injections and cls.__module__=='looped_wam.backends.libero_plus.loopwam.model'

@contextlib.contextmanager
def reference_video_reuse(model):
    """Keep the original joint attention; reuse only action-independent video work.

    A new cache is created for each action denoising call. Video actions are masked
    out. Ordinal keys distinguish repeated visits to the same shared Core block.
    """
    mot=model.mot
    original_build=mot._build_expert_attention_io
    original_post=mot._apply_expert_post_block_tensor
    original_core=model._joint_denoise_core
    video=mot.mixtures['video'];video_blocks={id(b) for b in video.blocks}
    cache={};cursor={'build':0,'post':0}
    def core(*args,**kwargs):
        mask=kwargs.get('attention_mask',args[6] if len(args)>6 else None)
        va=kwargs.get('latents_video',args[0] if args else None)
        ac=kwargs.get('latents_action',args[1] if len(args)>1 else None)
        nv=mask.shape[0]-ac.shape[1]
        assert not mask[:nv,nv:].any(),'Video depends on action; reference reuse invalid'
        assert (kwargs.get('timestep_video',args[2] if len(args)>2 else None)==0).all()
        cursor['build']=cursor['post']=0
        return original_core(*args,**kwargs)
    def build(*args,**kwargs):
        if kwargs.get('expert') is not video:return original_build(*args,**kwargs)
        i=cursor['build'];cursor['build']+=1;key=('build',i)
        if key not in cache:cache[key]=original_build(*args,**kwargs)
        return cache[key]
    def post(*args,**kwargs):
        if id(kwargs.get('block')) not in video_blocks:return original_post(*args,**kwargs)
        i=cursor['post'];cursor['post']+=1;key=('post',i)
        if key not in cache:cache[key]=original_post(*args,**kwargs)
        return cache[key]
    mot._build_expert_attention_io=build;mot._apply_expert_post_block_tensor=post;model._joint_denoise_core=core
    try:yield
    finally:
        mot._build_expert_attention_io=original_build;mot._apply_expert_post_block_tensor=original_post;model._joint_denoise_core=original_core
        cache.clear()

def install_reference_video_reuse(inference):
    old=inference.infer_action_latents
    def run(model,*args,**kwargs):
        assert kwargs.get('backend','reference')=='reference'
        with reference_video_reuse(model):return old(model,*args,**kwargs)
    inference.infer_action_latents=run
    return old
