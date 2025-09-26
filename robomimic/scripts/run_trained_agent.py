"""
The main script for evaluating a policy in an environment.

Args:
    agent (str): path to saved checkpoint pth file

    horizon (int): if provided, override maximum horizon of rollout from the one 
        in the checkpoint

    env (str): if provided, override name of env from the one in the checkpoint,
        and use it for rollouts

    render (bool): if flag is provided, use on-screen rendering during rollouts

    video_path (str): if provided, render trajectories to this video file path

    video_skip (int): render frames to a video every @video_skip steps

    camera_names (str or [str]): camera name(s) to use for rendering on-screen or to video

    dataset_path (str): if provided, an hdf5 file will be written at this path with the
        rollout data

    dataset_obs (bool): if flag is provided, and @dataset_path is provided, include 
        possible high-dimensional observations in output dataset hdf5 file (by default,
        observations are excluded and only simulator states are saved).

    seed (int): if provided, set seed for rollouts

Example usage:

    # Evaluate a policy with 50 rollouts of maximum horizon 400 and save the rollouts to a video.
    # Visualize the agentview and wrist cameras during the rollout.
    
    python run_trained_agent.py --agent /path/to/model.pth \
        --n_rollouts 50 --horizon 400 --seed 0 \
        --video_path /path/to/output.mp4 \
        --camera_names agentview robot0_eye_in_hand 

    # Write the 50 agent rollouts to a new dataset hdf5.

    python run_trained_agent.py --agent /path/to/model.pth \
        --n_rollouts 50 --horizon 400 --seed 0 \
        --dataset_path /path/to/output.hdf5 --dataset_obs 

    # Write the 50 agent rollouts to a new dataset hdf5, but exclude the dataset observations
    # since they might be high-dimensional (they can be extracted again using the
    # dataset_states_to_obs.py script).

    python run_trained_agent.py --agent /path/to/model.pth \
        --n_rollouts 50 --horizon 400 --seed 0 \
        --dataset_path /path/to/output.hdf5
"""
import argparse
import json
import h5py
import imageio
import numpy as np
from copy import deepcopy
import time  # 添加时间测量

import torch

import robomimic
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils
import robomimic.utils.tensor_utils as TensorUtils
import robomimic.utils.obs_utils as ObsUtils
from robomimic.envs.env_base import EnvBase
from robomimic.envs.wrappers import EnvWrapper
from robomimic.algo import RolloutPolicy


def rollout(policy, env, horizon, render=False, video_writer=None, video_skip=5, return_obs=False, camera_names=None):
    """
    Helper function to carry out rollouts. Supports on-screen rendering, off-screen rendering to a video, 
    and returns the rollout trajectory.

    Args:
        policy (instance of RolloutPolicy): policy loaded from a checkpoint
        env (instance of EnvBase): env loaded from a checkpoint or demonstration metadata
        horizon (int): maximum horizon for the rollout
        render (bool): whether to render rollout on-screen
        video_writer (imageio writer): if provided, use to write rollout to video
        video_skip (int): how often to write video frames
        return_obs (bool): if True, return possibly high-dimensional observations along the trajectoryu. 
            They are excluded by default because the low-dimensional simulation states should be a minimal 
            representation of the environment. 
        camera_names (list): determines which camera(s) are used for rendering. Pass more than
            one to output a video with multiple camera views concatenated horizontally.

    Returns:
        stats (dict): some statistics for the rollout - such as return, horizon, and task success
        traj (dict): dictionary that corresponds to the rollout trajectory
    """
    assert isinstance(env, EnvBase) or isinstance(env, EnvWrapper)
    assert isinstance(policy, RolloutPolicy)
    assert not (render and (video_writer is not None))

    policy.start_episode()
    
    # Handle reset differently based on wrapper type
    if type(env).__name__ == 'FrameStackWrapper':
        print("🎯 Handling FrameStackWrapper reset for randomization")
        obs = env.reset()  # This will call the underlying env's reset through wrapper chain
    else:
        obs = env.reset()
    
    # Apply manual pose correction if available - check all wrapper layers
    correction_applied = False
    env_layers = [env]
    current_env = env
    while hasattr(current_env, 'env'):
        current_env = current_env.env
        env_layers.append(current_env)
    
    for layer_env in env_layers:
        if hasattr(layer_env, '_correct_pose_fn'):
            correct_fn = layer_env._correct_pose_fn
            if correct_fn:
                correct_fn(env)
                print("✅ Applied pose correction after reset")
                correction_applied = True
                break
    
    state_dict = env.get_state()

    # IMPORTANT: The reset_to() call was causing identical initial states!
    # 
    # Original behavior (deterministic):
    # obs = env.reset_to(state_dict)
    #
    # New behavior (allows seed-based randomization):
    # We skip reset_to() to let env.reset() use the current seed
    
    print(f"🔄 Environment reset without reset_to() - allowing natural randomization")

    results = {}
    video_count = 0  # video frame counter
    total_reward = 0.
    traj = dict(actions=[], rewards=[], dones=[], states=[], initial_state_dict=state_dict)
    if return_obs:
        # store observations too
        traj.update(dict(obs=[], next_obs=[]))
    
    # 用于存储推理时间
    inference_times = []
    
    try:
        for step_i in range(horizon):

            # get action from policy
            inference_start = time.perf_counter()
            act = policy(ob=obs)
            
            # 如果使用CUDA，确保同步以获得准确的时间
            if hasattr(policy.policy, 'device') and policy.policy.device.type == 'cuda':
                torch.cuda.synchronize()
            
            inference_time = (time.perf_counter() - inference_start) * 1000  # 转换为毫秒
            inference_times.append(inference_time)
            
            # 每10步打印一次推理时间和动作信息
            # if step_i % 10 == 0:
            #     avg_time = np.mean(inference_times[-10:]) if len(inference_times) >= 10 else np.mean(inference_times)
            #     print(f"Step {step_i}: 推理时间 {inference_time:.2f} ms, 近期平均 {avg_time:.2f} ms")
            #     # 打印动作详情（14维：2个机器人各7维）
            #     print(f"  动作: Robot0[pos:{act[0:3].round(3)}, rot:{act[3:6].round(3)}, grip:{act[6].round(3)}]")
            #     print(f"        Robot1[pos:{act[7:10].round(3)}, rot:{act[10:13].round(3)}, grip:{act[13].round(3)}]")

            # play action
            next_obs, r, done, _ = env.step(act)
            # sleep for 0.1s
            # time.sleep(0.1)  # 可以调整为0.1秒以减慢渲染速度，便于观察
            
            # print("r: ", r, "done: ", done)  # 打印奖励和done信息

            # compute reward
            total_reward += r
            success = env.is_success()["task"]

            # visualization
            if render:
                env.render(mode="human", camera_name=camera_names[0])
            if video_writer is not None:
                if video_count % video_skip == 0:
                    video_img = []
                    for cam_name in camera_names:
                        video_img.append(env.render(mode="rgb_array", height=480, width=640, camera_name=cam_name))
                    video_img = np.concatenate(video_img, axis=1) # concatenate horizontally
                    video_writer.append_data(video_img)
                video_count += 1

            # collect transition
            traj["actions"].append(act)
            traj["rewards"].append(r)
            traj["dones"].append(done)
            traj["states"].append(state_dict["states"])
            if return_obs:
                traj["obs"].append(obs)
                traj["next_obs"].append(next_obs)

            # break if done or if success
            if done or success:
                break

            # update for next iter
            obs = deepcopy(next_obs)
            state_dict = env.get_state()

    except env.rollout_exceptions as e:
        print("WARNING: got rollout exception {}".format(e))

    stats = dict(Return=total_reward, Horizon=(step_i + 1), Success_Rate=float(success))
    
    # 打印推理时间统计
    if inference_times:
        print(f"\n========== 推理时间统计（{len(inference_times)}步） ==========")
        print(f"平均推理时间: {np.mean(inference_times):.2f} ms")
        print(f"最小推理时间: {np.min(inference_times):.2f} ms")
        print(f"最大推理时间: {np.max(inference_times):.2f} ms")
        print(f"标准差: {np.std(inference_times):.2f} ms")
        print(f"推理速度: {1000/np.mean(inference_times):.1f} FPS")
        print("=" * 50 + "\n")

    if return_obs:
        # convert list of dict to dict of list for obs dictionaries (for convenient writes to hdf5 dataset)
        traj["obs"] = TensorUtils.list_of_flat_dict_to_dict_of_list(traj["obs"])
        traj["next_obs"] = TensorUtils.list_of_flat_dict_to_dict_of_list(traj["next_obs"])

    # list to numpy array
    for k in traj:
        if k == "initial_state_dict":
            continue
        if isinstance(traj[k], dict):
            for kp in traj[k]:
                traj[k][kp] = np.array(traj[k][kp])
        else:
            traj[k] = np.array(traj[k])

    return stats, traj


def run_trained_agent(args):
    # some arg checking
    write_video = (args.video_path is not None)
    assert not (args.render and write_video) # either on-screen or video but not both
    if args.render:
        # on-screen rendering can only support one camera
        assert len(args.camera_names) == 1

    # relative path to agent
    ckpt_path = args.agent

    # device
    device = TorchUtils.get_torch_device(try_to_use_cuda=True)

    # restore policy
    policy, ckpt_dict = FileUtils.policy_from_checkpoint(ckpt_path=ckpt_path, device=device, verbose=True)

    # read rollout settings
    rollout_num_episodes = args.n_rollouts
    rollout_horizon = args.horizon
    if rollout_horizon is None:
        # read horizon from config
        config, _ = FileUtils.config_from_checkpoint(ckpt_dict=ckpt_dict)
        rollout_horizon = config.experiment.rollout.horizon
        
    # maybe set seed
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    
    # create environment from saved checkpoint
    # MODIFICATION: Enable random object placement when seed is provided
    if args.seed is not None:
        print("🎲 Modifying environment to use random object placement...")
        
        # Get env metadata and modify it to use random placement
        env_meta = ckpt_dict["env_metadata"].copy()
        env_kwargs = env_meta["env_kwargs"].copy()
        
        # TwoArmTransport doesn't accept placement_initializer parameter
        # We'll modify it after environment creation instead
        # env_kwargs["placement_initializer"] = "UniformRandomSampler"  # This doesn't work!
        
        # Update the metadata
        env_meta["env_kwargs"] = env_kwargs
        ckpt_dict_modified = ckpt_dict.copy() 
        ckpt_dict_modified["env_metadata"] = env_meta
        
        # Create environment with original parameters first
        env, _ = FileUtils.env_from_checkpoint(
            ckpt_dict=ckpt_dict, 
            env_name=args.env, 
            render=args.render, 
            render_offscreen=(args.video_path is not None), 
            verbose=True,
        )
        
        # Now try to modify the placement_initializer after creation
        try:
            print("🔧 Attempting to modify placement_initializer after creation...")
            
            # Get the base robosuite environment and detect wrapper chain
            base_env = env
            env_chain = []
            framestack_wrapper = None
            
            # Check if this is a FrameStackWrapper
            if type(env).__name__ == 'FrameStackWrapper':
                framestack_wrapper = env
                print("🎯 Detected FrameStackWrapper - will handle reset carefully")
            
            # Traverse wrapper chain
            while hasattr(base_env, 'env'):
                env_chain.append(type(base_env).__name__)
                base_env = base_env.env
            env_chain.append(type(base_env).__name__)
            print(f"🔍 Environment wrapper chain: {' -> '.join(env_chain)}")
                
            if hasattr(base_env, 'placement_initializer'):
                print(f"📍 Current placement_initializer: {type(base_env.placement_initializer)}")
                
                # Try to replace with UniformRandomSampler
                from robosuite.utils.placement_samplers import UniformRandomSampler
                
                # Create new random sampler with corrected object initial pose
                print("🔧 Attempting to fix object initial pose...")
                try:
                    # Try setting base_rotation to ensure correct initial pose
                    new_sampler = UniformRandomSampler(
                        name="RandomObjectSampler",
                        mujoco_objects=base_env.model.mujoco_objects,
                        x_range=[-0.15, 0.15],
                        y_range=[-0.15, 0.15],
                        rotation=(0, 2 * 3.14159),
                        rotation_axis='z',  # Rotate around Z-axis
                        ensure_object_boundary_in_range=True,
                        ensure_valid_placement=True,
                        reference_pos=[0, 0, 0.85],
                        z_offset=0.03,
                        base_rotation=np.array([0.707, 0.707, 0.0, 0.0]),  # Correct lying pose
                    )
                    print("✅ Success: Set base_rotation parameter")
                except Exception as e1:
                    # Fallback: will manually correct pose after reset
                    new_sampler = UniformRandomSampler(
                        name="RandomObjectSampler",
                        mujoco_objects=base_env.model.mujoco_objects,
                        x_range=[-0.15, 0.15],
                        y_range=[-0.15, 0.15],
                        rotation=(0, 2 * 3.14159),
                        rotation_axis='z',
                        ensure_object_boundary_in_range=True,
                        ensure_valid_placement=True,
                        reference_pos=[0, 0, 0.85],
                        z_offset=0.03,
                    )
                    print(f"⚠️ base_rotation failed: {e1}")
                    print("Will manually correct object pose after reset")
                
                # Replace the initializer
                base_env.placement_initializer = new_sampler
                print("✅ Successfully replaced with UniformRandomSampler!")
                
                # Add manual pose correction function for reset
                def correct_object_pose_after_reset(env):
                    """Manually correct object pose after reset"""
                    try:
                        sim = base_env.sim
                        for name_id in range(sim.model.nbody):
                            body_name = sim.model.body_id2name(name_id)
                            if body_name and 'payload_root' in body_name:
                                # Set lying pose + random rotation
                                import random
                                
                                # Random rotation angle around Z-axis
                                random_angle = random.uniform(0, 2 * np.pi)
                                
                                # Quaternion for Z-axis rotation: [cos(θ/2), 0, 0, sin(θ/2)]
                                cos_half = np.cos(random_angle / 2)
                                sin_half = np.sin(random_angle / 2)
                                z_rotation = np.array([cos_half, 0, 0, sin_half])
                                
                                # Base lying pose
                                base_lying = np.array([0.707, 0.707, 0, 0])
                                
                                # Quaternion multiplication: first lie down, then rotate around Z
                                def quat_multiply(q1, q2):
                                    w1, x1, y1, z1 = q1
                                    w2, x2, y2, z2 = q2
                                    return np.array([
                                        w1*w2 - x1*x2 - y1*y2 - z1*z2,
                                        w1*x2 + x1*w2 + y1*z2 - z1*y2,
                                        w1*y2 - x1*z2 + y1*w2 + z1*x2,
                                        w1*z2 + x1*y2 - y1*x2 + z1*w2
                                    ])
                                
                                correct_quat = quat_multiply(z_rotation, base_lying)
                                
                                for jnt_id in range(sim.model.njnt):
                                    if sim.model.jnt_bodyid[jnt_id] == name_id:
                                        joint_type = sim.model.jnt_type[jnt_id]
                                        if joint_type == 0:  # free joint
                                            qpos_addr = sim.model.jnt_qposadr[jnt_id]
                                            current_pos = sim.data.body_xpos[name_id].copy()
                                            # Set position and rotation [x,y,z,qw,qx,qy,qz]
                                            sim.data.qpos[qpos_addr:qpos_addr+3] = current_pos
                                            sim.data.qpos[qpos_addr+3:qpos_addr+7] = correct_quat
                                            break
                                break
                        sim.forward()
                    except Exception as e:
                        print(f"⚠️ Manual pose correction failed: {e}")
                
                # Store the correction function for later use
                base_env._correct_pose_fn = correct_object_pose_after_reset
            else:
                print("❌ Environment has no placement_initializer attribute")
                
        except Exception as e:
            print(f"⚠️ Failed to modify placement_initializer: {e}")
            print("🔄 Continuing with original placement behavior...")
    else:
        # No seed provided, use original deterministic environment
        env, _ = FileUtils.env_from_checkpoint(
            ckpt_dict=ckpt_dict, 
            env_name=args.env, 
            render=args.render, 
            render_offscreen=(args.video_path is not None), 
            verbose=True,
        )
    
    # Try to enable randomization in the environment if seed is provided
    if args.seed is not None:
        # For robosuite environments, try to enable randomization
        if hasattr(env, 'env'):  # wrapped environment
            base_env = env.env
        else:
            base_env = env
            
        # Try to set randomization parameters if they exist
        if hasattr(base_env, 'randomize_domain'):
            try:
                base_env.randomize_domain(True)
                print("Enabled domain randomization for varied initial states")
            except:
                pass
        
        # For robosuite, try to enable object placement randomization
        if hasattr(base_env, 'use_object_obs') and hasattr(base_env, '_get_reference'):
            try:
                # Enable randomization parameters if they exist
                if hasattr(base_env, 'placement_initializer'):
                    print("Environment has placement_initializer - initial states may vary")
                if hasattr(base_env, 'object_placement_initializer'):
                    print("Environment has object_placement_initializer - object positions may vary")
            except:
                pass

    # maybe create video writer
    video_writer = None
    if write_video:
        video_writer = imageio.get_writer(args.video_path, fps=20)

    # maybe open hdf5 to write rollouts
    write_dataset = (args.dataset_path is not None)
    if write_dataset:
        data_writer = h5py.File(args.dataset_path, "w")
        data_grp = data_writer.create_group("data")
        total_samples = 0

    rollout_stats = []
    for i in range(rollout_num_episodes):
        # set seed for each rollout if provided to ensure different initial states
        if args.seed is not None:
            episode_seed = args.seed + i  # different seed for each episode
            np.random.seed(episode_seed)
            torch.manual_seed(episode_seed)
            # also try to seed the environment if it has a seed method
            if hasattr(env, 'seed') and callable(getattr(env, 'seed', None)):
                env.seed(episode_seed)
            elif hasattr(env, 'env') and hasattr(env.env, 'seed') and callable(getattr(env.env, 'seed', None)):
                env.env.seed(episode_seed)
        
        stats, traj = rollout(
            policy=policy, 
            env=env, 
            horizon=rollout_horizon, 
            render=args.render, 
            video_writer=video_writer, 
            video_skip=args.video_skip, 
            return_obs=(write_dataset and args.dataset_obs),
            camera_names=args.camera_names,
        )
        rollout_stats.append(stats)

        if write_dataset:
            # store transitions
            ep_data_grp = data_grp.create_group("demo_{}".format(i))
            ep_data_grp.create_dataset("actions", data=np.array(traj["actions"]))
            ep_data_grp.create_dataset("states", data=np.array(traj["states"]))
            ep_data_grp.create_dataset("rewards", data=np.array(traj["rewards"]))
            ep_data_grp.create_dataset("dones", data=np.array(traj["dones"]))
            if args.dataset_obs:
                for k in traj["obs"]:
                    ep_data_grp.create_dataset("obs/{}".format(k), data=np.array(traj["obs"][k]))
                    ep_data_grp.create_dataset("next_obs/{}".format(k), data=np.array(traj["next_obs"][k]))

            # episode metadata
            if "model" in traj["initial_state_dict"]:
                ep_data_grp.attrs["model_file"] = traj["initial_state_dict"]["model"] # model xml for this episode
            ep_data_grp.attrs["num_samples"] = traj["actions"].shape[0] # number of transitions in this episode
            total_samples += traj["actions"].shape[0]

    rollout_stats = TensorUtils.list_of_flat_dict_to_dict_of_list(rollout_stats)
    avg_rollout_stats = { k : np.mean(rollout_stats[k]) for k in rollout_stats }
    avg_rollout_stats["Num_Success"] = np.sum(rollout_stats["Success_Rate"])
    print("Average Rollout Stats")
    print(json.dumps(avg_rollout_stats, indent=4))

    if write_video:
        video_writer.close()

    if write_dataset:
        # global metadata
        data_grp.attrs["total"] = total_samples
        data_grp.attrs["env_args"] = json.dumps(env.serialize(), indent=4) # environment info
        data_writer.close()
        print("Wrote dataset trajectories to {}".format(args.dataset_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Path to trained model
    parser.add_argument(
        "--agent",
        type=str,
        required=True,
        help="path to saved checkpoint pth file",
    )

    # number of rollouts
    parser.add_argument(
        "--n_rollouts",
        type=int,
        default=27,
        help="number of rollouts",
    )

    # maximum horizon of rollout, to override the one stored in the model checkpoint
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="(optional) override maximum horizon of rollout from the one in the checkpoint",
    )

    # Env Name (to override the one stored in model checkpoint)
    parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="(optional) override name of env from the one in the checkpoint, and use\
            it for rollouts",
    )

    # Whether to render rollouts to screen
    parser.add_argument(
        "--render",
        action='store_true',
        help="on-screen rendering",
    )

    # Dump a video of the rollouts to the specified path
    parser.add_argument(
        "--video_path",
        type=str,
        default=None,
        help="(optional) render rollouts to this video file path",
    )

    # How often to write video frames during the rollout
    parser.add_argument(
        "--video_skip",
        type=int,
        default=5,
        help="render frames to video every n steps",
    )

    # camera names to render
    parser.add_argument(
        "--camera_names",
        type=str,
        nargs='+',
        default=["agentview"],
        help="(optional) camera name(s) to use for rendering on-screen or to video",
    )

    # If provided, an hdf5 file will be written with the rollout data
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="(optional) if provided, an hdf5 file will be written at this path with the rollout data",
    )

    # If True and @dataset_path is supplied, will write possibly high-dimensional observations to dataset.
    parser.add_argument(
        "--dataset_obs",
        action='store_true',
        help="include possibly high-dimensional observations in output dataset hdf5 file (by default,\
            observations are excluded and only simulator states are saved)",
    )

    # for seeding before starting rollouts
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="(optional) set seed for rollouts",
    )

    args = parser.parse_args()
    run_trained_agent(args)

