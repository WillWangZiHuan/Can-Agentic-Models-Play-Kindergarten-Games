"""Bind one explicitly visible CUDA device to the same Vulkan renderer."""
import os
import re
import subprocess


def allocated_renderer():
    import torch
    allocated=os.environ.get('SLURM_STEP_GPUS')
    if 'SLURM_JOB_ID' in os.environ and (allocated is None or not re.fullmatch(r'\d+',allocated)):
        raise RuntimeError('Run inside a Slurm step with exactly one allocated GPU')
    if torch.cuda.device_count()!=1:
        raise RuntimeError('Expose exactly one GPU; use your allocated Slurm device or CUDA_VISIBLE_DEVICES on a workstation')
    identity=str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-').replace('-','').lower()
    if not re.fullmatch('[0-9a-f]{32}',identity):
        raise RuntimeError('Cannot read allocated CUDA UUID')
    vulkan=subprocess.run(['vulkaninfo','--summary'],text=True,stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,check=True,timeout=45).stdout
    matches=[]
    for block in re.split(r'(?m)^\s*GPU(?=\d+:)',vulkan)[1:]:
        ordinal=re.match(r'(\d+):',block)
        uuid=re.search(r'deviceUUID\s*=\s*([0-9a-fA-F-]+)',block)
        if ordinal and uuid and uuid[1].replace('-','').lower()==identity:
            matches.append(int(ordinal[1]))
    if len(matches)!=1:raise RuntimeError('Allocated CUDA UUID has no unique Vulkan match')
    return {'slurm_physical_gpu':int(allocated) if allocated is not None else None,'cuda_device':'cuda:0',
            'gpu_uuid':identity,'vulkan_renderer_ordinal':matches[0],
            'cuda_visibility_preserved':True,'render_max_gpu_count':1}
