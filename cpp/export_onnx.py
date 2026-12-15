#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 CuDi 的学生网络（MulAddModel, scale_factor=4）导出成 ONNX。

本仓库已自带导出的 `student.onnx`，**一般不需要运行本脚本**；
只有在你想重新导出（例如换了权重）时才用得上。

依赖：PyTorch ≥ 1.13（只在本脚本里用，推理程序本身不需要 torch）

用法:
    python cpp/export_onnx.py --weights /path/to/student.pth          # 导出到 cpp/student.onnx
    python cpp/export_onnx.py --weights /path/to/student.pth --verify  # 顺便跟 torch 逐像素对比

`--weights` 指向上游 CuDi 仓库的 `weights/student.pth`（state_dict，键名带 `module.` 前缀）。
导出后的模型:
    输入  x : (1, 3, H, W) float32  RGB 图像, [0,1]
          e : (1, 1, H, W) float32  曝光条件图 E
    输出 out : (1, 3, H, W) float32  增强图
    H/W 动态（推理时会按图片裁剪到 16 的倍数），batch 固定为 1。
"""
import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------
# 学生网络结构（与上游 CuDi 的 testing_code/model.py 一致，抄在这里以便自包含）
# --------------------------------------------------------------------------
class CSDN_Tem(nn.Module):
    """深度可分离卷积：depthwise 3x3 + pointwise 1x1。"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.depth_conv = nn.Conv2d(in_ch, in_ch, 3, 1, 1, groups=in_ch)
        self.point_conv = nn.Conv2d(in_ch, out_ch, 1, 1, 0, groups=1)

    def forward(self, x):
        return self.point_conv(self.depth_conv(x))


class MulAddModel(nn.Module):
    """估计切线（slope map / intercept map），输出 = x * r_mul + r_add。"""

    def __init__(self, scale_factor=12):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.scale_factor = scale_factor
        self.upsample = nn.UpsamplingBilinear2d(scale_factor=scale_factor)
        number_f = 16
        self.e_conv1 = CSDN_Tem(4, number_f)
        self.e_conv2 = CSDN_Tem(number_f, number_f)
        self.e_conv3 = CSDN_Tem(number_f, number_f)
        self.e_conv4 = CSDN_Tem(number_f, number_f)
        self.e_conv5 = CSDN_Tem(number_f * 2, number_f)
        self.e_conv6 = CSDN_Tem(number_f * 2, number_f)
        self.e_conv7 = CSDN_Tem(number_f * 2, 6)

    def forward(self, x, e):
        E_x = e.repeat(x.shape[0], 1, 1, 1)
        if self.scale_factor == 1:
            x_down, E_x_down = x, E_x
        else:
            x_down = F.interpolate(x, scale_factor=1 / self.scale_factor, mode='bilinear')
            E_x_down = F.interpolate(E_x, scale_factor=1 / self.scale_factor, mode='bilinear')
        x1 = self.relu(self.e_conv1(torch.cat([x_down, E_x_down], 1)))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        x_r = self.e_conv7(torch.cat([x1, x6], 1))
        if self.scale_factor != 1:
            x_r = self.upsample(x_r)
        r_mul, r_add = torch.split(x_r, 3, dim=1)
        return x * r_mul + r_add


class _Wrapper(nn.Module):
    """只导出增强结果（丢掉 r_mul / r_add）。"""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, e):
        return self.m(x, e)


def main():
    ap = argparse.ArgumentParser(description='导出 CuDi 学生网络为 ONNX')
    ap.add_argument('--weights', default=os.path.join(BASE, 'student.pth'),
                    help='上游 CuDi 的 weights/student.pth')
    ap.add_argument('--out', default=os.path.join(BASE, 'student.onnx'))
    ap.add_argument('--opset', type=int, default=17)
    ap.add_argument('--verify', action='store_true', help='导出后与 torch 输出逐像素对比')
    args = ap.parse_args()

    net = MulAddModel(4).eval()
    sd = torch.load(args.weights, map_location='cpu')
    net.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}, strict=True)
    print('权重:', args.weights, '| 参数', sum(p.numel() for p in net.parameters()))
    wrap = _Wrapper(net).eval()

    x = torch.rand(1, 3, 720, 1072)
    e = torch.full((1, 1, 720, 1072), 0.65)
    torch.onnx.export(
        wrap, (x, e), args.out,
        input_names=['x', 'e'], output_names=['out'],
        dynamic_axes={'x': {2: 'H', 3: 'W'}, 'e': {2: 'H', 3: 'W'}, 'out': {2: 'H', 3: 'W'}},
        opset_version=args.opset, do_constant_folding=True, dynamo=False,
    )
    print('已导出:', args.out, '%.1f KB' % (os.path.getsize(args.out) / 1024))

    if args.verify:
        import numpy as np
        import onnxruntime as ort
        sess = ort.InferenceSession(args.out, providers=['CPUExecutionProvider'])
        with torch.no_grad():
            ref = wrap(x, e).numpy()
        got = sess.run(['out'], {'x': x.numpy(), 'e': e.numpy()})[0]
        print('torch vs onnxruntime: 最大差 %.3e' % np.abs(ref - got).max())


if __name__ == '__main__':
    main()
