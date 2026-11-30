"""Use precomputed LIBERO latents with the policy objective."""
import types

import torch


def install_cached_inputs(model):
    """Feed encoded video and text directly to the policy."""
    original=model.build_inputs

    def build_inputs(self,sample,tiled=False):
        if 'encoded_latents' not in sample:
            return original(sample,tiled=tiled)
        latent=sample['encoded_latents'].to(device=self.device,dtype=self.torch_dtype,non_blocking=True)
        action=sample['action'].to(device=self.device,dtype=self.torch_dtype,non_blocking=True)
        context=sample['context'].to(device=self.device,dtype=self.torch_dtype,non_blocking=True)
        context_mask=sample['context_mask'].to(device=self.device,dtype=torch.bool,non_blocking=True)
        if latent.ndim!=5 or tuple(latent.shape[1:])!=(48,3,14,28):
            raise ValueError(f'Wrong cached latent shape: {tuple(latent.shape)}')
        if action.ndim!=3 or tuple(action.shape[1:])!=(32,10):
            raise ValueError(f'Wrong cached action shape: {tuple(action.shape)}')
        if self.proprio_encoder is not None:
            proprio=sample['proprio']
            if self.proprio_dim!=10 or proprio.ndim!=3 or tuple(proprio.shape[1:])!=(1,10):
                raise ValueError('This cache preserves the supplied dataset 10-D state; set model.proprio_dim=10')
            context,context_mask=self._append_proprio_to_context(
                context=context,context_mask=context_mask,
                proprio=proprio[:,0,:].to(device=self.device,dtype=self.torch_dtype))
        action_mask=sample['action_is_pad'].to(device=self.device,dtype=torch.bool,non_blocking=True)
        image_mask=sample['image_is_pad'].to(device=self.device,dtype=torch.bool,non_blocking=True)
        if tuple(action_mask.shape)!=(latent.shape[0],32) or tuple(image_mask.shape)!=(latent.shape[0],9):
            raise ValueError('Cached masks must retain raw action/RGB time positions')
        fuse=bool(self.video_expert.fuse_vae_embedding_in_latents)
        return dict(context=context,context_mask=context_mask,input_latents=latent,
                    first_frame_latents=latent[:,:,:1] if fuse else None,
                    fuse_vae_embedding_in_latents=fuse,action=action,
                    action_is_pad=action_mask,image_is_pad=image_mask)

    model.build_inputs=types.MethodType(build_inputs,model)
    return model
