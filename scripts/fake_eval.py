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

    max_timesteps = int(1000 * 10)  # may increase for real-world tasks

    print("Start Evaluation")
    for t in tqdm(range(max_timesteps)):

        # image is need only when query is needed
        obs = deploy_env.get_obs(['cam_left_wrist', 'cam_right_wrist', 'cam_top', 'joints'])
        cur_state_np_raw, traj_rgb_np = get_obs(obs, True)

        # todo add resize&crop to wrist camera
        curr_image = torch.from_numpy(traj_rgb_np).float().cuda()
        if rand_crop_resize:
            # print('rand crop resize is used!')
            original_size = curr_image.shape[-2:]
            ratio = 0.95
            curr_image = curr_image[...,
                         int(original_size[0] * (1 - ratio) / 2): int(original_size[0] * (1 + ratio) / 2),
                         int(original_size[1] * (1 - ratio) / 2): int(original_size[1] * (1 + ratio) / 2)]
            curr_image = curr_image.squeeze(0)
            resize_transform = transforms.Resize(original_size, antialias=True)
            curr_image = resize_transform(curr_image)
            traj_rgb_np = curr_image.unsqueeze(0)
            traj_rgb_np = traj_rgb_np.cpu().numpy()

        policy.reset()
        with torch.inference_mode():
            batch = prepare_inputs(traj_rgb_np, cur_state_np_raw, raw_lang, state_repr=getattr(policy.config, "state_repr", "continuous"))
            batch['is_s1'] = (not getattr(policy.config, "moe", False)) | (t % check_s2 != 0)
            batch['is_s1'] = False
            batch['is_vl_data'] = torch.tensor([False])
            batch['generate_reasoning'] = policy_config['generate_reasoning']

            action, outputs_text = policy.select_action(batch)
        time.sleep(0.5)
        print(batch['task'], outputs_text)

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
        return {
            'images': obs,
            'joints': states,
        }

if __name__ == '__main__':
    policy_config = {
        "model_path": "/data/share/1919650160032350208/sty/easy-mirro/train_results/mirro_results/pick_and_place/checkpoint-4000",
        # "model_path": "/data/share/1919650160032350208/wenjj25/weights/paligemma-3b-pt-224",
        "pretrain_vlm_path": "/data/share/1919650160032350208/zhuj/ckpt/pi0", # for loading tokenizer
        'control_mode': 'absolute',  # absolute
        'generate_reasoning': True,
        'query_frequency': 2,
    }
    global im_size
    im_size = 480  # default 480
    raw_lang='Take objects and place on tray.'

    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>policy<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    #import ipdb; ipdb.set_trace()
    policy = AutoModel.from_pretrained(policy_config['model_path'],ignore_mismatched_sizes=True)
    #import ipdb; ipdb.set_trace()
    policy.language_tokenizer = AutoTokenizer.from_pretrained(policy_config['pretrain_vlm_path'])
    p = '/'.join(policy_config['model_path'].split('/')[:-1])
    with open(os.path.join(p, "dataset_stats.pkl"), 'rb') as f:
        stats = pickle.load(f)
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

    hdf5_file = "/data/share/1919650160032350208/sty/zby/pick_place_zby_20251224_compressed/collection_1766544851.hdf5"
    # hdf5_file = "/data/share/1919650160032350208/efs/nas-backup/compressed_data/static_aloha_vr/random_folding_pants_blue_jjx_20250811_compressed/collection_1754875325.hdf5"
    agilex_bot = FakeRobotEnv(hdf5_file)
    eval_bc_custom(policy, agilex_bot, policy_config, raw_lang=raw_lang)

    print()
    exit()