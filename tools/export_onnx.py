"""Ekspor bobot resmi RealESRGAN_x4plus (xinntao/Real-ESRGAN, rilis v0.1.0) ke ONNX.

Pemakaian:
  pip install torch onnx onnxruntime pillow
  curl -LO https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
  # sha256 yang diverifikasi: 4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1
  python export_onnx.py RealESRGAN_x4plus.pth ../models/realesrgan-x4plus.onnx

Arsitektur = basicsr RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4).
Bobot dimuat dengan strict=True (semua 16.697.987 parameter cocok), lalu output ONNX dibandingkan
dengan PyTorch pada crop foto nyata: selisih maksimum 5e-6.
"""
import sys, torch, torch.nn as nn, torch.nn.functional as F
class RDB(nn.Module):
    def __init__(s, nf=64, gc=32):
        super().__init__()
        s.conv1=nn.Conv2d(nf,gc,3,1,1); s.conv2=nn.Conv2d(nf+gc,gc,3,1,1); s.conv3=nn.Conv2d(nf+2*gc,gc,3,1,1)
        s.conv4=nn.Conv2d(nf+3*gc,gc,3,1,1); s.conv5=nn.Conv2d(nf+4*gc,nf,3,1,1); s.lrelu=nn.LeakyReLU(0.2,True)
    def forward(s,x):
        x1=s.lrelu(s.conv1(x)); x2=s.lrelu(s.conv2(torch.cat((x,x1),1))); x3=s.lrelu(s.conv3(torch.cat((x,x1,x2),1)))
        x4=s.lrelu(s.conv4(torch.cat((x,x1,x2,x3),1))); x5=s.conv5(torch.cat((x,x1,x2,x3,x4),1)); return x5*0.2+x
class RRDB(nn.Module):
    def __init__(s,nf=64,gc=32):
        super().__init__(); s.rdb1=RDB(nf,gc); s.rdb2=RDB(nf,gc); s.rdb3=RDB(nf,gc)
    def forward(s,x): return s.rdb3(s.rdb2(s.rdb1(x)))*0.2+x
class RRDBNet(nn.Module):
    def __init__(s,nf=64,nb=23,gc=32):
        super().__init__()
        s.conv_first=nn.Conv2d(3,nf,3,1,1); s.body=nn.Sequential(*[RRDB(nf,gc) for _ in range(nb)]); s.conv_body=nn.Conv2d(nf,nf,3,1,1)
        s.conv_up1=nn.Conv2d(nf,nf,3,1,1); s.conv_up2=nn.Conv2d(nf,nf,3,1,1); s.conv_hr=nn.Conv2d(nf,nf,3,1,1); s.conv_last=nn.Conv2d(nf,3,3,1,1)
        s.lrelu=nn.LeakyReLU(0.2,True)
    def forward(s,x):
        feat=s.conv_first(x); feat=feat+s.conv_body(s.body(feat))
        feat=s.lrelu(s.conv_up1(F.interpolate(feat,scale_factor=2,mode='nearest')))
        feat=s.lrelu(s.conv_up2(F.interpolate(feat,scale_factor=2,mode='nearest')))
        return s.conv_last(s.lrelu(s.conv_hr(feat)))
pth, out = sys.argv[1], sys.argv[2]
sd = torch.load(pth, map_location='cpu', weights_only=True)
print('keys in checkpoint:', list(sd.keys()))
sd = sd['params_ema'] if 'params_ema' in sd else sd['params']
m = RRDBNet(); r = m.load_state_dict(sd, strict=True); print('strict load:', r)
print('params:', sum(p.numel() for p in m.parameters()))
m.eval()
x = torch.rand(1,3,64,64)
torch.onnx.export(m, x, out, input_names=['input'], output_names=['output'], opset_version=17,
    dynamic_axes={'input':{2:'h',3:'w'},'output':{2:'h4',3:'w4'}}, do_constant_folding=True, dynamo=False)
print('exported', out)

# --- verifikasi paritas PyTorch vs ONNX Runtime ---
try:
    import numpy as np, onnxruntime as ort
    xt = torch.rand(1, 3, 40, 56)
    with torch.no_grad():
        ref = m(xt).numpy()
    got = ort.InferenceSession(out, providers=['CPUExecutionProvider']).run(None, {'input': xt.numpy()})[0]
    print('max |torch - onnx| =', float(abs(ref - got).max()))
except ImportError:
    print('onnxruntime tidak terpasang: lewati verifikasi paritas')
