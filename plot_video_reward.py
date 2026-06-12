import os
import json
import shutil
import re
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Optional, Dict

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image

# VLLM & Transformers
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip

def plot_video_reward(episode_root: str, model_key: str = "QwenValueModel_429_all_fail_TD_30_16000"):
    """
    Generates a visualization video (reward_vis.mp4).
    Feature: Uses 'symlog' (Symmetric Log) scale for the Hop plot.
    Modified: Uses moviepy instead of cv2.VideoWriter for better compatibility.
    """
    pred_path = os.path.join(episode_root, "episode.json")

    with open(pred_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    if not items:
        return

    def get_fid(p):
        m = re.search(r"frame_(\d+)\.png", os.path.basename(p))
        return int(m.group(1)) if m else 0

    # Output path
    # Output path uses model_key to keep naming consistent with the values key
    out_path = os.path.join(episode_root, f"{model_key}_value_vis.mp4")

    # Layout dimensions
    W_panel, H_panel = 384, 288
    H_plot = 260
    W_total = 3 * W_panel
    H_total = H_panel + H_plot

    # Data containers
    # xs_step, ys_hop, c_hop = [], [], []
    xs_frame, ys_prog, c_prog = [], [], []
    
    # Buffer to store frames for moviepy (Must be RGB)
    frames_buffer = []

    def draw_plots():
        dpi = 100
        fig = plt.figure(figsize=(W_total / dpi, H_plot / dpi), dpi=dpi)

        ax2 = fig.add_subplot(1, 1, 1)  # 1行1列，唯一的图表

        # Plot 2: Frame vs Progress (Linear)
        if xs_frame:
            if len(xs_frame) > 1:
                ax2.plot(xs_frame, ys_prog, "-", color="#999999", alpha=0.6)
            ax2.scatter(xs_frame, ys_prog, c=c_prog, s=36, edgecolors="k", linewidths=0.5)
        
        ax2.set_ylim(-0.05, 1.05)
        ax2.set_title("Accumulated Progress")
        ax2.grid(True, linestyle="--", alpha=0.5)

        fig.tight_layout(pad=1.0)
        
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())
        plt.close(fig)
        
        # NOTE: Convert to RGB for moviepy (Matplotlib RGBA -> RGB)
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        return cv2.resize(img, (W_total, H_plot), interpolation=cv2.INTER_AREA)

    def read_images_rgb(paths):
        """Helper to read images and convert BGR to RGB immediately."""
        imgs = []
        for p in paths:
            im = cv2.imread(p)
            if im is None:
                return None
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            imgs.append(im)
        return imgs

    try:
        # --- Initial Frame ---
        # Images: [Goal, Start, Current] equivalent indices based on original logic

        right_image_folder = os.path.join(episode_root, 'right')
        top_image_folder = os.path.join(episode_root, 'top')
        left_image_folder = os.path.join(episode_root, 'left')
        i=1
        img_name = f"frame_{i:06d}.jpg"
        right_image_path = os.path.join(right_image_folder, img_name)
        top_image_path = os.path.join(top_image_folder, img_name)
        left_image_path = os.path.join(left_image_folder, img_name)

        imgs_top = read_images_rgb([top_image_path, left_image_path, right_image_path])
        
        if imgs_top:
            top_row = np.hstack([cv2.resize(im, (W_panel, H_panel)) for im in imgs_top])
            
            # Frame 0 setup
            
            xs_frame.append(0)
            ys_prog.append(0.0)
            c_prog.append("#00A000")
            
            bottom_plot = draw_plots()
            frame_comp = np.vstack([top_row, bottom_plot])
            
            if frame_comp.shape[:2] != (H_total, W_total):
                frame_comp = cv2.resize(frame_comp, (W_total, H_total))

            # Text (White is (255,255,255) in RGB as well)
            cv2.putText(frame_comp, "Start", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            
            frames_buffer.append(frame_comp)

        # --- Loop ---
        prev_prog = 0.0
        cum_frame = 0

        print("episode_root:",episode_root)

        # Use the provided model_key to read values from episode.json
        values = items.get(f"{model_key}_value")
        
        for i, value in enumerate(values):
            # Indices for standard display logic from original code
            img_name = f"frame_{i:06d}.jpg"
            right_image_path = os.path.join(right_image_folder, img_name)
            top_image_path = os.path.join(top_image_folder, img_name)
            left_image_path = os.path.join(left_image_folder, img_name)

            imgs_top = read_images_rgb([top_image_path, left_image_path, right_image_path])
            if not imgs_top:
                continue

            top_row = np.hstack([cv2.resize(im, (W_panel, H_panel)) for im in imgs_top])

            prog = float(value)
            print("prog:",prog)
            
            step_id = i + 1
            cum_frame += 10
            try:
                fid_curr = get_fid(item["image"][5])
                cum_frame = fid_curr
            except Exception:
                pass

            xs_frame.append(cum_frame)
            ys_prog.append(prog)
            c_prog.append("#00A000" if prog >= prev_prog else "#CC0000")
            prev_prog = prog

            bottom_plot = draw_plots()
            frame_comp = np.vstack([top_row, bottom_plot])
            
            if frame_comp.shape[:2] != (H_total, W_total):
                frame_comp = cv2.resize(frame_comp, (W_total, H_total))
            
            info_txt = f"Step={step_id} Prog={prog:.2f}"
            cv2.putText(frame_comp, info_txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            
            frames_buffer.append(frame_comp)

        # --- Write Video with MoviePy ---
        if frames_buffer:
            print(f"Generating video with {len(frames_buffer)} frames...")
            # Create clip from list of numpy arrays (RGB)
            clip = ImageSequenceClip(frames_buffer, fps=4.0)
            
            # Write file
            clip.write_videofile(str(out_path), logger=None)
            print(f"Video saved to: {out_path}")
        else:
            print("[WARN] No frames generated.")

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[ERROR] {e}")

# plot_video_reward(Path("/mnt/workspace/lf/Robo-Dopamine/results/20250326_IC_RL/episode_012"))

# plot_video_reward(Path("/mnt/workspace/lf/Robo-Dopamine/results/example_grm_finetune_absolute_checkpoint-28000_20260302_IC_RL/episode_001"))
# plot_video_reward(Path("/mnt/workspace/lf/Robo-Dopamine/results/example_grm_finetune_absolute_best_checkpoint-5000_20260302_IC_RL/episode_001"))

# data_path = "/mnt/workspace/lf/test_copy/20250413_IC_RL_deduplicate_0.5_fail/"

# data_path = "/mnt/workspace/lf/test_copy/20250413_IC_RL_deduplicate_0.5/"
# data_path = "/mnt/workspace/lf/test_copy/IC_T_RL_bak/"
data_path = "/mnt/workspace/lf/test_copy/validate/"
# data_path = "/mnt/workspace/lf/test_copy/20250419_IC_RL_deduplicate_0.5/"
# data_path = "/mnt/workspace/lf/test_copy/20250419_IC_RL_fail_deduplicate_0.5/"

# model_key = "QwenValueModel_aug_ColorJitter_fix_rotate_385_16000"
model_key = "QwenValueModel_aug_ColorJitter_fix_rotate_385_16000"
model_key = "QwenValueModel_429_all_fail_TD_30_aug_mask_16000"

model_key = "QwenValueModel_aug_ColorJitter_385_16000"

model_key = "QwenValueModel_385_16000"

for i in range(1,66):
    if not Path(f"{data_path}"+str(i)).exists():
        continue
    # plot_video_reward(Path(f"{data_path}"+str(i)))
    # plot_video_reward(Path(f"/mnt/workspace/lf/test_copy/IC_T_RL_bak/"+str(i)))
    plot_video_reward(Path(f"{data_path}"+str(i)),model_key)