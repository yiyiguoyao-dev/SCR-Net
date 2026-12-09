#!/usr/bin/env python3
"""Construct the SCR-Net generator and check output shape using random tensors.

No trained weights and no restoration-quality claims. Requires PyTorch installed.
"""
import sys
from pathlib import Path
from types import SimpleNamespace
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
import torch
from model.aotgan import InpaintGenerator
args=SimpleNamespace(block_num=8,rates=[1,2,4,8])
model=InpaintGenerator(args).eval()
x=torch.zeros(1,3,256,256); mask=torch.zeros(1,1,256,256)
with torch.no_grad():out=model(x,mask)
assert out.shape==x.shape,(out.shape,x.shape)
print('PASS: Generator forward shape',tuple(out.shape),'(random weights only)')
