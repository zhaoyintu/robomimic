#!/usr/bin/env python
"""
运行已训练好的Diffusion Policy模型，但使用DDIM进行快速推理
"""
import argparse
import json
import numpy as np
import torch

import robomimic
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils
from robomimic.scripts.run_trained_agent import run_trained_agent

def main(args):
    # 加载checkpoint
    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    ckpt_dict = torch.load(args.agent, map_location=device, weights_only=False)
    
    # 获取配置并修改为DDIM
    if isinstance(ckpt_dict['config'], str):
        config_dict = json.loads(ckpt_dict['config'])
    else:
        config_dict = ckpt_dict['config']
    
    # 直接修改字典中的DDIM设置
    if 'algo' in config_dict:
        # 关闭DDPM
        if 'ddpm' in config_dict['algo']:
            config_dict['algo']['ddpm']['enabled'] = False
        
        # 启用并配置DDIM
        if 'ddim' not in config_dict['algo']:
            config_dict['algo']['ddim'] = {}
        
        config_dict['algo']['ddim']['enabled'] = True
        config_dict['algo']['ddim']['num_inference_timesteps'] = args.ddim_steps
        config_dict['algo']['ddim']['num_train_timesteps'] = 100
        config_dict['algo']['ddim']['beta_schedule'] = "squaredcos_cap_v2"
        config_dict['algo']['ddim']['clip_sample'] = True
        config_dict['algo']['ddim']['set_alpha_to_one'] = True
        config_dict['algo']['ddim']['steps_offset'] = 0
        config_dict['algo']['ddim']['prediction_type'] = "epsilon"
    
    print(f"\n========== DDIM配置 ==========")
    print(f"DDIM推理步数: {args.ddim_steps}")
    print(f"预期加速: {100/args.ddim_steps:.1f}x")
    print("=" * 30 + "\n")
    
    # 更新checkpoint中的配置（转换为JSON字符串）
    ckpt_dict['config'] = json.dumps(config_dict)
    
    # 保存临时的修改后的checkpoint
    temp_ckpt_path = args.agent.replace('.pth', f'_ddim{args.ddim_steps}.pth')
    torch.save(ckpt_dict, temp_ckpt_path, _use_new_zipfile_serialization=False)
    print(f"临时checkpoint保存到: {temp_ckpt_path}")
    
    # 使用修改后的checkpoint运行
    class Args:
        def __init__(self):
            self.agent = temp_ckpt_path
            self.n_rollouts = args.n_rollouts
            self.horizon = args.horizon
            self.seed = args.seed
            self.render = args.render
            self.video_path = args.video_path
            self.video_skip = 5
            self.camera_names = args.camera_names
            self.dataset_path = None
            self.dataset_obs = False
            self.env = None
    
    modified_args = Args()
    run_trained_agent(modified_args)
    
    # 可选：删除临时文件
    import os
    if args.cleanup:
        os.remove(temp_ckpt_path)
        print(f"已删除临时文件: {temp_ckpt_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--agent",
        type=str,
        required=True,
        help="训练好的模型checkpoint路径",
    )
    parser.add_argument(
        "--ddim_steps",
        type=int,
        default=10,
        help="DDIM推理步数（默认10，原始DDPM是100）",
    )
    parser.add_argument(
        "--n_rollouts",
        type=int,
        default=10,
        help="rollout次数",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=600,
        help="最大horizon",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="随机种子",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="是否渲染",
    )
    parser.add_argument(
        "--video_path",
        type=str,
        default=None,
        help="视频保存路径",
    )
    parser.add_argument(
        "--camera_names",
        type=str,
        nargs='+',
        default=["agentview"],
        help="相机名称",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="是否删除临时checkpoint文件",
    )
    
    args = parser.parse_args()
    main(args)