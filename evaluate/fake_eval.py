import sys
import time
from tqdm import tqdm
sys.path.append('/data/share/1919650160032350208/sty/mirro')
from evaluate.eval_mirro import *
from PIL import Image

def eval_bc_custom(policy, deploy_env, policy_config, raw_lang=None):
    assert raw_lang is not None, "raw lang is None!!!!!!"
    global reasoning
    global check_s2
    global query_frequency
    set_seed(0)
    rand_crop_resize = True

    policy.eval()
    policy = policy.to("cuda")

    max_timesteps = int(1000 * 10)

    # >>>>> 初始化记录列表
    action_history = []
    state_history = []

    print("Start Evaluation")
    
    try:
        for t in tqdm(range(max_timesteps)):
            
            # 1. 获取观察
            obs = deploy_env.get_obs(['cam_left_wrist', 'cam_right_wrist', 'cam_top', 'joints'])
            cur_state_np_raw, traj_rgb_np = get_obs(obs, True)

            # 2. 转为 Tensor 并移动到 GPU
            curr_image = torch.from_numpy(traj_rgb_np).float().cuda()
            
            # >>>>>>>> 关键修复开始 >>>>>>>>
            # 检测是否为 5D 张量 (Batch, Views, Channels, H, W)
            # 报错原因是因为 interpolate 把 (1, 3, 3, H, W) 当作了 3D 体积数据
            original_shape = curr_image.shape
            is_5d = (curr_image.ndim == 5)
            
            if is_5d:
                b, n, c, h, w = original_shape
                # 合并 Batch 和 View 维度: (B*N, C, H, W) -> 变成标准的 4D 图片批次
                curr_image = curr_image.view(b * n, c, h, w)
            
            if rand_crop_resize:
                # 获取当前 H, W (现在 curr_image 肯定是 4D 或 3D)
                cur_h, cur_w = curr_image.shape[-2:]
                target_size = (480, 480) # 假设你想 Resize 到这个尺寸，或者用 original_size
                # 注意：你代码里 original_size 用的是 curr_image.shape[-2:]，这意味着 Resize 回原图大小？
                # 如果你是想 Resize 到特定大小（比如模型输入的 224x224 或 480x480），请在这里指定
                # 这里我保持你的逻辑：先 Crop，再 Resize 回 Crop 前的大小
                
                ratio = 0.95
                
                # 计算裁剪区域
                h_start = int(cur_h * (1 - ratio) / 2)
                h_end = int(cur_h * (1 + ratio) / 2)
                w_start = int(cur_w * (1 - ratio) / 2)
                w_end = int(cur_w * (1 + ratio) / 2)
                
                # 执行裁剪
                curr_image = curr_image[..., h_start:h_end, w_start:w_end]
                
                # 执行 Resize (现在输入是 4D，不会报错了)
                # 使用原始尺寸作为目标尺寸
                resize_transform = transforms.Resize((cur_h, cur_w), antialias=True)
                curr_image = resize_transform(curr_image)

            # 如果之前是 5D，处理完后恢复为 5D，以免后续 prepare_inputs 维度对不上
            if is_5d:
                # 获取新的 H, W (以防 Resize 改变了尺寸)
                new_h, new_w = curr_image.shape[-2:]
                curr_image = curr_image.view(b, n, c, new_h, new_w)
            # <<<<<<<< 关键修复结束 <<<<<<<<

            traj_rgb_np = curr_image.cpu().numpy()

            policy.reset()
            with torch.inference_mode():
                batch = prepare_inputs(traj_rgb_np, cur_state_np_raw, raw_lang, state_repr=getattr(policy.config, "state_repr", "continuous"))
                batch['is_s1'] = (not getattr(policy.config, "moe", False)) | (t % check_s2 != 0)
                batch['is_s1'] = False
                batch['is_vl_data'] = torch.tensor([False])
                batch['generate_reasoning'] = policy_config['generate_reasoning']

                action, outputs_text = policy.select_action(batch)
            
            time.sleep(0.02) 

            # 收集数据
            action_val = action.detach().cpu().float().numpy()[0]
            state_val = obs['joints']
            action_history.append(action_val)
            state_history.append(state_val)

    except KeyboardInterrupt:
        print("\n\n用户手动停止 (Ctrl+C)！正在保存已收集的数据...")
    except Exception as e:
        print(f"\n\n发生错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        plot_trajectory(action_history, state_history, save_path="result_plot.png")

class FakeRobotEnv():
    """Fake robot environment used for testing model evaluation, please replace this to your real environment."""
    def __init__(self, episode_name=None):
        self.real_data = False
        self.time_step = 0
        if episode_name is not None:
            import h5py
            data = h5py.File(episode_name, 'r')
            self.states = np.concatenate((data['state/joint_position/left'][:], data['state/joint_position/right'][:]), axis=1)
            self.images = data['observations']['images']
            self.real_data = True
            pass

    def step(self, action, mode=''):
        print("Execute action successfully!!!")

    def reset(self):
        print("Reset to home position.")

    def get_obs(self, keys):
        if self.real_data:
            obs = {}
            for k,v in self.images.items():
                if 'front' in k:
                    k = k.replace('front', 'bottom')
                if 'high' in k:
                    k = k.replace('high', 'top')
                image = v[self.time_step]
                obs[k] = cv2.imdecode(image, 1)
            states = self.states[self.time_step]
            self.time_step = (self.time_step + 100) % self.states.shape[0]
        else:
            img = cv2.imread('./test.png')
            obs = {k: img for k in keys[:-1]}
            states = np.zeros(14)
        print('states:', states)
        return {
            'images': obs,
            'joints': states,
        }

if __name__ == '__main__':
    policy_config = {
        # "model_path": "/data/share/1919650160032350208/foundation_model/easy-mirro/mirro_results/random_folding_shirts/checkpoint-20000",
        "model_path": "/data/share/1919650160032350208/sty/mirro/train_results/mirro_results_fast/pick_and_place/checkpoint-2000",
        "pretrain_vlm_path": "/data/share/1919650160032350208/zhuj/ckpt/pi0", # for loading tokenizer
        'control_mode': 'absolute',  # absolute
        'generate_reasoning': True,
        'query_frequency': 2,
    }
    global im_size
    im_size = 480  # default 480
    # raw_lang='Fold shirts.'
    raw_lang='Take objects and place on tray.'

    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>policy<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

    policy = AutoModel.from_pretrained(policy_config['model_path'],ignore_mismatched_sizes=True)
    policy.language_tokenizer = AutoTokenizer.from_pretrained(policy_config['pretrain_vlm_path'])
    p = '/'.join(policy_config['model_path'].split('/')[:-1])
    with open(os.path.join(p, "/data/private/2026/results/mirro_results/random_folding_shirts/dataset_stats.pkl"), 'rb') as f:
    #with open(os.path.join(p, "dataset_stats.pkl"), 'rb') as f:
        stats = pickle.load(f)
        print('action_mean', stats['action_mean'])
        print('action_std', stats['action_std'])
    policy.set_normalize(stats)
    if getattr(policy.config, "moe", False):
        policy._init_moe_for_inference()
    # print(policy)
    policy.model.state_proj.to(torch.bfloat16)
    policy.model.action_in_proj.to(torch.bfloat16)
    policy.model.action_out_proj.to(torch.bfloat16)
    policy.model.action_time_mlp_in.to(torch.bfloat16)
    policy.model.action_time_mlp_out.to(torch.bfloat16)
    policy.model.action_out_proj.to(torch.float32)

    hdf5_file = "/data/share/1919650160032350208/foundation_model/datasets/midea_folding_shirts/random_folding_shirts_basket_0folded_xdyna_zby_20251204_compressed/collection_1764813579.hdf5"
    # hdf5_file = "/data/share/1919650160032350208/efs/nas-backup/compressed_data/static_aloha_vr/random_folding_pants_blue_jjx_20250811_compressed/collection_1754875325.hdf5"
    agilex_bot = FakeRobotEnv(hdf5_file)
    eval_bc_custom(policy, agilex_bot, policy_config, raw_lang=raw_lang)

    print()
    exit()

