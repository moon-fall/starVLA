from starVLA.dataloader.json_vla_dataset import get_data_loader
from starVLA.model.qwenVLA.qwenVLA import QwenVLA
from omegaconf import OmegaConf
import torch

cfg = OmegaConf.load('starVLA/config/training/starvla_cotrain_libero_qwenVLA_new.yaml')
cfg.framework.framework_py = 'QwenPI'
cfg.framework.qwenvl.base_vlm = '/mnt/workspace/lf/Qwen2.5-VL-3B-Instruct'

vla = QwenVLA({
    'action_horizon': 20,
    'action_dim': 14,
    'vlm_path': '/mnt/workspace/lf/Qwen2.5-VL-3B-Instruct',
    'vlm': 'qwen2.5',
})

checkpoint_dir = '/mnt/workspace/lf/starVLA/results/QwenVLA_delta_lr_2.5e-5_continue/checkpoints/steps_100000_pytorch_model.pt'
model_state_dict = torch.load(checkpoint_dir, map_location='cpu')
vla.load_state_dict(model_state_dict, strict=True)
vla = vla.to('cuda').eval()

train_dataset = get_data_loader(cfg)
batch = next(iter(train_dataset))

vlm_inputs = vla.process_qwen_input(batch)
pv = vlm_inputs['pixel_values']
igt = vlm_inputs['image_grid_thw']

print('=== pixel_values shape:', pv.shape)
print('=== image_grid_thw shape:', igt.shape)

for i in range(min(2, len(pv))):
    inp = pv[i]
    grid = igt[i]
    print('')
    print('--- Sample', i, '---')
    print('input shape:', inp.shape, 'grid shape:', grid.shape)
    result = vla.qwenWithExpertModel.qwen_vlm.get_image_features(inp, grid)
    print('result type:', type(result).__name__)
    print('result len:', len(result) if hasattr(result, '__len__') else 'N/A')
    for j, emb in enumerate(result):
        etype = type(emb).__name__
        if isinstance(emb, torch.Tensor):
            print('  [' + str(j) + '] Tensor shape=' + str(emb.shape))
        elif isinstance(emb, tuple):
            print('  [' + str(j) + '] tuple len=' + str(len(emb)))
            for k, sub in enumerate(emb):
                if isinstance(sub, torch.Tensor):
                    print('    [' + str(k) + '] Tensor shape=' + str(sub.shape))
        else:
            print('  [' + str(j) + '] ' + etype)
