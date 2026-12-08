import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_efficient_distloss import flatten_eff_distloss
from plyfile import PlyData, PlyElement
import pytorch_lightning as pl
from pytorch_lightning.utilities.rank_zero import rank_zero_info, rank_zero_debug
import math
import time
import cv2
import instant_nsr.models
from instant_nsr.models.utils import cleanup
from instant_nsr.models.ray_utils import get_rays
import instant_nsr.systems
from instant_nsr.systems.base import BaseSystem
from instant_nsr.systems.criterions import PSNR, binary_cross_entropy
from instant_nsr.utils.loss_utils import l1_loss, ssim
from gaussian_splatting import gaussian_renderer
import sys
from gaussian_splatting.scene import Scene, GaussianModel
from gaussian_splatting.utils.general_utils import safe_state
import uuid
from gaussian_splatting.utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from gaussian_splatting.arguments import ModelParams, PipelineParams, OptimizationParams
import os
import numpy as np
from random import randint
from tqdm import tqdm
from gaussian_splatting.scene.cameras import Camera
import torchvision
# from gaussian_splatting.utils.misc import config_to_primitive
import random
from gaussian_splatting.lpipsPyTorch import lpips
import json
from os import makedirs
from PIL import Image
import torchvision.transforms.functional as tf
from instant_nsr.systems import register
import torch.nn.functional as F
from instant_nsr.systems.utils import get_expon_lr_func
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
    print("found tf board")
except ImportError:
    TENSORBOARD_FOUND = False
    print("not found tf board")
opacity_loss_flag = True
alignment_loss_flag =True
add_new_gaussian = True
depth_inv_flag = True
self_super_face = True

def chunked_l1_loss(pred_sdf, gt_sdf, weight=None, chunk_size=10000):
    total_loss = 0.0
    num_chunks = (pred_sdf.numel() + chunk_size - 1) // chunk_size

    for i in range(num_chunks):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, pred_sdf.numel())

        pred_chunk = pred_sdf[start:end]
        gt_chunk = gt_sdf[start:end]

        abs_err = torch.abs(pred_chunk - gt_chunk)

        if weight is not None:
            weight_chunk = weight[start:end]
            abs_err = abs_err * weight_chunk

        total_loss += abs_err.sum()

    return total_loss / pred_sdf.numel()

def chunked_huber_loss(pred, target, delta=0.1, chunk_size=500):
    assert pred.shape == target.shape
    total_loss = 0.0
    numel = pred.numel()
    for i in range(0, numel, chunk_size):
        pred_chunk = pred[i:i+chunk_size]
        target_chunk = target[i:i+chunk_size]
        diff = pred_chunk - target_chunk
        abs_diff = diff.abs()
        mask = abs_diff < delta
        loss = torch.where(
            mask,
            0.5 * diff ** 2,
            delta * (abs_diff - 0.5 * delta)
        )
        total_loss += loss.sum()
    return total_loss / numel

def huber_loss(pred, target, delta=0.1):
    diff = pred - target
    abs_diff = diff.abs()
    mask = abs_diff < delta
    loss = torch.where(
        mask,
        0.5 * diff ** 2,
        delta * (abs_diff - 0.5 * delta)
    )
    return loss.mean()

def compute_patch_difference_map(depth1, depth2, normal1, normal2, patch_size=5):

    depth_diff = torch.abs(depth1 - depth2)
    normal_diff = torch.norm(normal1 - normal2, dim=-1)


    depth_patch_diff = F.avg_pool2d(depth_diff.unsqueeze(0).unsqueeze(0), kernel_size=patch_size, stride=1, padding=patch_size // 2).squeeze()
    normal_patch_diff = F.avg_pool2d(normal_diff.unsqueeze(0).unsqueeze(0), kernel_size=patch_size, stride=1, padding=patch_size // 2).squeeze()

    return depth_patch_diff, normal_patch_diff

def sdf_weight_map(sdf, sigma=0.01):
    return torch.exp(- (sdf ** 2) / (sigma ** 2))

def quat_apply(quat, vec):
    qvec = quat[:,1:]
    uv = torch.cross(qvec, vec, dim=1)
    uuv = torch.cross(qvec, uv, dim=1)
    return vec + 2 * (quat[:,0:1]*uv + uuv)

def batched_cdist(a, b, batch_size=10000):
    result = []
    for i in range(0, a.shape[0], batch_size):
        sub_a = a[i:i+batch_size]  
        dists = torch.cdist(sub_a, b)  
        result.append(dists)
        torch.cuda.empty_cache()
    return torch.cat(result, dim=0)

def find_nearest_neighbors(query_points, reference_points, query_batch=50, ref_batch=10000):
    device = query_points.device
    nearest_indices = torch.zeros(len(query_points), dtype=torch.long, device=device)
    
    for i in range(0, len(query_points), query_batch):
        batch_query = query_points[i:i+query_batch]
        min_dists = torch.full((len(batch_query),), float('inf'), device=device)
        min_indices = torch.zeros(len(batch_query), dtype=torch.long, device=device)
        

        for j in range(0, len(reference_points), ref_batch):
            current_ref_batch = reference_points[j:j+ref_batch]  # 避免变量名覆盖
            
            dists = torch.cdist(batch_query, current_ref_batch)  # 使用新变量名
            
            batch_min_dists, batch_min_indices = torch.min(dists, dim=1)
            batch_min_indices += j
            
            update_mask = batch_min_dists < min_dists
            min_dists[update_mask] = batch_min_dists[update_mask]
            min_indices[update_mask] = batch_min_indices[update_mask]
        
        nearest_indices[i:i+query_batch] = min_indices
    
    return nearest_indices

def forward_sdf_in_chunks(positions, model, chunk_size=50000):
    results = []
    for i in range(0, len(positions), chunk_size):
        chunk = positions[i:i+chunk_size]
        sdf = model.geometry(chunk, with_grad=False, with_feature=False)
        results.append(sdf.detach())
        del sdf
        torch.cuda.empty_cache()
    return torch.cat(results, dim=0)



def training_report(tb_writer, dataset_name, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, wandb=None, logger=None):
    if tb_writer:
        tb_writer.add_scalar(f'{dataset_name}/train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar(f'{dataset_name}/train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar(f'{dataset_name}/iter_time', elapsed, iteration)

    if wandb is not None:
        wandb.log({"train_l1_loss":Ll1, 'train_total_loss':loss, })
    
    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()},
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                
                if wandb is not None:
                    gt_image_list = []
                    render_image_list = []
                    errormap_list = []

                for idx, viewpoint in enumerate(config['cameras']):
                    voxel_visible_mask = gaussian_renderer.prefilter_voxel(viewpoint, scene.gaussians, *renderArgs)
                    
                    render_pkg = renderFunc(viewpoint, scene.gaussians, *renderArgs, visible_mask=voxel_visible_mask,out_depth=True,return_normal=True)
                    image = torch.clamp(render_pkg["render"], 0.0, 1.0)
                    depth_gs = render_pkg["depth_hand"]
                    depth_gs=depth_gs/depth_gs.max()
                    normal_gs = render_pkg["gs_normal"]
                    normal_gs_normal=(F.normalize(normal_gs, p=2, dim=0)+1)/2

                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 38):
                        tb_writer.add_images(f'{dataset_name}/'+config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        tb_writer.add_images(f'{dataset_name}/'+config['name'] + "_view_{}/normal".format(viewpoint.image_name), normal_gs_normal[None], global_step=iteration)
                        tb_writer.add_images(f'{dataset_name}/'+config['name'] + "_view_{}/depth".format(viewpoint.image_name), depth_gs[None], global_step=iteration)

                        tb_writer.add_images(f'{dataset_name}/'+config['name'] + "_view_{}/errormap".format(viewpoint.image_name), (gt_image[None]-image[None]).abs(), global_step=iteration)

                        if wandb:
                            render_image_list.append(image[None])
                            errormap_list.append((gt_image[None]-image[None]).abs())

                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(f'{dataset_name}/'+config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                            if wandb:
                                gt_image_list.append(gt_image[None])

                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
          
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                logger.info("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                
                if tb_writer:
                    tb_writer.add_scalar(f'{dataset_name}/'+config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(f'{dataset_name}/'+config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
                if wandb is not None:
                    wandb.log({f"{config['name']}_loss_viewpoint_l1_loss":l1_test, f"{config['name']}_PSNR":psnr_test})
                
        if tb_writer:
            tb_writer.add_scalar(f'{dataset_name}/'+'total_points', scene.gaussians.get_anchor.shape[0], iteration)
            
        torch.cuda.empty_cache()

def get_logger(path):
    import logging

    logger = logging.getLogger()
    logger.setLevel(logging.INFO) 
 
    fileinfo = logging.FileHandler(os.path.join(path, "outputs.log"))
    fileinfo.setLevel(logging.INFO) 

    controlshow = logging.StreamHandler()
    controlshow.setLevel(logging.INFO)

    formatter = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s")
    fileinfo.setFormatter(formatter)
    controlshow.setFormatter(formatter)

    logger.addHandler(fileinfo)
    logger.addHandler(controlshow)

    return logger

@register('neus-system')
class NeuSSystem(BaseSystem):
    """
    Two ways to print to console:
    1. self.print: correctly handle progress bar
    2. rank_zero_info: use the logging module
    """
    def __init__(self, config):
        super().__init__(config)
        self.current_epoch_set=0
        
        self.pretrain_step = 15000
        self.geometry_awared_control = True

        if self.config.model.if_gaussian:
            parser = ArgumentParser(description="Training script parameters")
            parser.source_path = config.dataset.root_dir
            print(parser.source_path)
            lp = ModelParams(parser)
            op = OptimizationParams(parser)
            pp = PipelineParams(parser)
            parser.add_argument('--ip', type=str, default="127.0.0.1")
            parser.add_argument('--port', type=int, default=6009)
            parser.add_argument('--debug_from', type=int, default=-1)
            parser.add_argument('--detect_anomaly', action='store_true', default=False)
            parser.add_argument("--test_iterations", nargs="+", type=int, default=[self.pretrain_step,self.pretrain_step+15000, self.pretrain_step+30000,self.pretrain_step+100000])
            parser.add_argument("--save_iterations", nargs="+", type=int, default=[self.pretrain_step,self.pretrain_step+15000, self.pretrain_step+30000,self.pretrain_step+100000])
            parser.add_argument("--quiet", action="store_true")
            parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
            parser.add_argument("--start_checkpoint", type=str, default = None)
            parser.add_argument('--if_merging', action='store_true', help="if using merging operator") 
            parser.add_argument('--config', required=True, help='path to config file')
            parser.add_argument('--gpu', default='0', help='GPU(s) to be used')
            # parser.add_argument('--normal_w', type=float, default=0.01, help='weight of normal loss')
            # parser.add_argument('--depth_w', type=float, default=0.01, help='weight of depth loss')
            # parser.add_argument('--growing_weight', type=float, default=0.0002, help='weight of growing operator')
            parser.add_argument('tag', default='test')
            parser.add_argument('--add', type=int, default=0)
            parser.add_argument('--exp_dir', default='./exp')
            group = parser.add_mutually_exclusive_group(required=True)
            group.add_argument('--train', action='store_true')
            out_path = "output/"+config.tag
            fake_input = ["--source_path",config.dataset.root_dir,"--model_path",out_path]
            fake_input.extend(sys.argv[1:])
            args = parser.parse_args(fake_input)
            os.makedirs(args.model_path, exist_ok=True)
            print(f'model_path: {args.model_path}')
            self.loggger = get_logger(args.model_path)
            self.loggger.info(f'args: {args}')
            self.tb_writer = self.prepare_output_and_logger(lp.extract(args))
            safe_state(args.quiet)                        
            # Start GUI server, configure and run training
            # network_gui.init(args.ip, args.port)
            torch.autograd.set_detect_anomaly(args.detect_anomaly)
            args.resolution = config.dataset.img_downscale
            self.args=args

            bg_color = [1, 1, 1] if lp.extract(args).white_background else [0, 0, 0]
            self.background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
            
            self.op =op.extract(args)
            self.piplin=pp.extract(args)
            self.lp = lp.extract(args)
            self.saving_iterations = args.save_iterations
            self.testing_iterations = args.test_iterations
            self.gaussians = GaussianModel(self.lp.feat_dim, self.lp.n_offsets, self.lp.voxel_size, self.lp.update_depth, self.lp.update_init_factor, self.lp.update_hierachy_factor, self.lp.use_feat_bank, self.lp.use_tcnn)
            self.ema_loss_for_log = 0.0
            self.ema_opacity_loss_for_log = 0.0
            self.ema_alignment_loss_for_log = 0.0
            self.ema_gs_sdf_depth_for_log = 0.0
            self.ema_gs_sdf_normal_for_log = 0.0
            self.ema_scaling_loss_for_log = 0.0
            self.ema_gs_depth_for_log = 0.0
            self.dataset_size=0
            self.last_iteration_time=0
            #Using a pretrained Scaffold-GS
            if self.config.model.using_pretrain:
                self.scene = Scene(self.lp, self.gaussians, load_iteration=self.pretrain_step, shuffle=False, if_pretrain=self.config.model.using_pretrain,pretrain_path=self.config.model.using_pretrain_path,given_scale=self.config.dataset.neuralangelo_scale,given_center=self.config.dataset.neuralangelo_center)
                self.gaussians.training_setup(self.op)
                self.gaussians.update_learning_rate(self.pretrain_step)
                self.progress_bar = tqdm(range(self.pretrain_step, self.op.iterations), desc="Training progress")
                self.viewpoint_stack = self.scene.getTrainCameras().copy()
                self.viewpoint_candidate = self.scene.getTrainCameras().copy()
            #Pretrain Scaffold-GS from scratch.
            else:
                self.progress_bar = tqdm(range(0, self.op.iterations), desc="Training progress")               
                self.scene = Scene(self.lp, self.gaussians, shuffle=False,given_scale=self.config.dataset.neuralangelo_scale,given_center=self.config.dataset.neuralangelo_center)
                
                self.gaussians.training_setup(self.op)
                self.viewpoint_stack = self.scene.getTrainCameras().copy()
                self.viewpoint_candidate = self.scene.getTrainCameras().copy()
                # pretrain scaffold gs
                self.pretrain_gs()

            # ------------------------------------------------------------
            # Filtered corrected depth for SDF sampling and SDF supervision.
            # ------------------------------------------------------------
            self.use_filtered_corrected_depth = bool(
                self.config.model.get("use_filtered_corrected_depth", False)
            )

            self.corrected_depth_dir = self.config.model.get(
                "corrected_depth_dir",
                os.path.join(self.config.dataset.root_dir, "depth_any")
            )

            self.corrected_depth_params_path = self.config.model.get(
                "corrected_depth_params",
                os.path.join(self.config.dataset.root_dir, "sparse/0/depth_params.json")
            )

            self.corrected_depth_is_inverse = bool(
                self.config.model.get("corrected_depth_is_inverse", True)
            )

            self.corrected_depth_blend = float(
                self.config.model.get("corrected_depth_blend", 1.0)
            )

            self.depth_filter_enable = bool(
                self.config.model.get("depth_filter_enable", True)
            )

            self.depth_filter_num_neighbors = int(
                self.config.model.get("depth_filter_num_neighbors", 4)
            )

            self.depth_filter_pixel_thresh = float(
                self.config.model.get("depth_filter_pixel_thresh", 1.0)
            )

            self.depth_filter_min_consistent = int(
                self.config.model.get("depth_filter_min_consistent", 2)
            )

            self.depth_filter_min_depth = float(
                self.config.model.get("depth_filter_min_depth", 1e-6)
            )

            self.corrected_depth_maps = None
            self.corrected_depth_masks = None

            if self.use_filtered_corrected_depth:
                self._prepare_filtered_corrected_depth()

    def prepare(self):
        self.criterions = {
            'psnr': PSNR()
        }
        self.train_num_samples = self.config.model.train_num_rays * (self.config.model.num_samples_per_ray + self.config.model.get('num_samples_per_ray_bg', 0))
        self.train_num_rays = self.config.model.train_num_rays

    def forward(self, batch, gs_depth=None, gs_normal=None, use_depth_guide=False):
        return self.model(batch['rays'], gs_depth, gs_normal, use_depth_guide)

    ########
    def _lookup_depth_param(self, image_name):
        base = os.path.splitext(os.path.basename(str(image_name)))[0]

        candidate_keys = [
            str(image_name),
            base,
            base + ".png",
            base + ".jpg",
            base + ".JPG",
            os.path.join("images", base + ".png"),
            os.path.join("images", base + ".jpg"),
            os.path.join("images", base + ".JPG"),
        ]

        for k in candidate_keys:
            if k in self.corrected_depth_params:
                return self.corrected_depth_params[k]

        for k, v in self.corrected_depth_params.items():
            kk = os.path.splitext(os.path.basename(str(k)))[0]
            if kk == base:
                return v

        return None

    def _find_corrected_depth_file(self, image_name):
        base = os.path.splitext(os.path.basename(str(image_name)))[0]

        candidates = [
            os.path.join(self.corrected_depth_dir, base + ".png"),
            os.path.join(self.corrected_depth_dir, base + ".jpg"),
            os.path.join(self.corrected_depth_dir, base + ".jpeg"),
            os.path.join(self.corrected_depth_dir, base + ".npy"),
        ]

        for p in candidates:
            if os.path.exists(p):
                return p

        return None

    def _camera_intrinsics_from_view(self, view):
        W = int(view.image_width)
        H = int(view.image_height)

        fx = 0.5 * W / math.tan(float(view.FoVx) * 0.5)
        fy = 0.5 * H / math.tan(float(view.FoVy) * 0.5)

        cx = W * 0.5
        cy = H * 0.5

        return fx, fy, cx, cy, W, H

    def _load_corrected_z_depth(self, view):
        """
        Load DepthAnything depth and convert it to normalized camera z-depth.

        Return:
            z_depth: torch.Tensor [H, W] on CPU.
                     Invalid pixels are set to 0.
        """
        depth_file = self._find_corrected_depth_file(view.image_name)
        depth_param = self._lookup_depth_param(view.image_name)

        _, _, _, _, W, H = self._camera_intrinsics_from_view(view)

        if depth_file is None or depth_param is None:
            print(f"[DepthPrior] Missing depth or depth_param for {view.image_name}")
            return torch.zeros((H, W), dtype=torch.float32)

        scale = float(depth_param["scale"])
        offset = float(depth_param["offset"])

        if depth_file.endswith(".npy"):
            depth_raw = np.load(depth_file).astype(np.float32)
        else:
            depth_raw = cv2.imread(depth_file, cv2.IMREAD_UNCHANGED)
            if depth_raw is None:
                print(f"[DepthPrior] Failed to load {depth_file}")
                return torch.zeros((H, W), dtype=torch.float32)

            if depth_raw.ndim != 2:
                depth_raw = depth_raw[..., 0]

            depth_raw = depth_raw.astype(np.float32)

            if depth_raw.max() > 255:
                depth_raw = depth_raw / 65535.0
            else:
                depth_raw = depth_raw / 255.0

        if depth_raw.shape[0] != H or depth_raw.shape[1] != W:
            depth_raw = cv2.resize(depth_raw, (W, H), interpolation=cv2.INTER_NEAREST)

        aligned = depth_raw * scale + offset

        if self.corrected_depth_is_inverse:
            valid = aligned > 1e-8
            z_depth = np.zeros_like(aligned, dtype=np.float32)
            z_depth[valid] = 1.0 / np.maximum(aligned[valid], 1e-8)
        else:
            z_depth = aligned.astype(np.float32)

        scene_scale = float(self.config.dataset.get("neuralangelo_scale", 1.0))
        if scene_scale == 0:
            scene_scale = 1.0

        z_depth = z_depth / scene_scale
        z_depth = np.nan_to_num(z_depth, nan=0.0, posinf=0.0, neginf=0.0)

        return torch.from_numpy(z_depth).float()

    def _z_depth_to_ray_depth(self, z_depth, view, device):
        """
        Convert camera z-depth to ray distance used by SDF sampling.
        """
        fx, fy, cx, cy, W, H = self._camera_intrinsics_from_view(view)

        y, x = torch.meshgrid(
            torch.arange(H, dtype=torch.float32),
            torch.arange(W, dtype=torch.float32),
            indexing="ij"
        )

        dirs = torch.stack(
            [(x - cx) / fx, (y - cy) / fy, torch.ones_like(x)],
            dim=-1
        )  # [H, W, 3]

        ray_norm = torch.linalg.norm(dirs, dim=-1)  # [H, W]
        ray_depth = z_depth * ray_norm

        return ray_depth.to(device)

    def _backproject_z_depth_to_world(self, z_depth, view, device):
        """
        Backproject camera z-depth to world coordinates.

        Return:
            pts_world: [H*W, 3]
            pixels:    [H*W, 2]
        """
        fx, fy, cx, cy, W, H = self._camera_intrinsics_from_view(view)

        y, x = torch.meshgrid(
            torch.arange(H, dtype=torch.float32, device=device),
            torch.arange(W, dtype=torch.float32, device=device),
            indexing="ij"
        )

        z = z_depth.to(device)
        X = (x - cx) / fx * z
        Y = (y - cy) / fy * z
        pts_cam = torch.stack([X, Y, z], dim=-1).reshape(-1, 3)

        R = torch.tensor(view.R, dtype=torch.float32, device=device)
        T = torch.tensor(view.T, dtype=torch.float32, device=device)

        # COLMAP convention used by Gaussian code:
        # p_cam = p_world @ R + T
        # p_world = (p_cam - T) @ R^T
        pts_world = (pts_cam - T) @ R.transpose(0, 1)

        pixels = torch.stack([x, y], dim=-1).reshape(-1, 2)

        return pts_world, pixels

    def _project_world_to_view(self, pts_world, view, device):
        fx, fy, cx, cy, W, H = self._camera_intrinsics_from_view(view)

        R = torch.tensor(view.R, dtype=torch.float32, device=device)
        T = torch.tensor(view.T, dtype=torch.float32, device=device)

        pts_cam = pts_world @ R + T

        z = pts_cam[:, 2]
        u = pts_cam[:, 0] * fx / (z + 1e-8) + cx
        v = pts_cam[:, 1] * fy / (z + 1e-8) + cy

        valid = (
                (z > self.depth_filter_min_depth) &
                (u >= 0) & (u <= W - 1) &
                (v >= 0) & (v <= H - 1)
        )

        pixels = torch.stack([u, v], dim=-1)

        return pixels, z, valid

    def _sample_depth_at_pixels(self, depth_map, pixels, view, device):
        """
        depth_map: [H, W]
        pixels: [N, 2], pixel coordinates in target view.
        """
        _, _, _, _, W, H = self._camera_intrinsics_from_view(view)

        grid = pixels.clone()
        grid[:, 0] = 2.0 * grid[:, 0] / max(W - 1, 1) - 1.0
        grid[:, 1] = 2.0 * grid[:, 1] / max(H - 1, 1) - 1.0
        grid = grid.view(1, -1, 1, 2)

        depth = depth_map.to(device).view(1, 1, H, W)

        sampled = F.grid_sample(
            depth,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True
        )[0, 0, :, 0]

        return sampled

    def _get_nearest_view_ids(self, views):
        centers = []
        for v in views:
            centers.append(v.camera_center.detach().cpu())
        centers = torch.stack(centers, dim=0)  # [N, 3]

        dists = torch.cdist(centers, centers)

        nearest_ids = []
        K = min(self.depth_filter_num_neighbors + 1, len(views))
        for i in range(len(views)):
            ids = torch.argsort(dists[i])[:K].tolist()
            ids = [j for j in ids if j != i]
            nearest_ids.append(ids[:self.depth_filter_num_neighbors])

        return nearest_ids

    def _compute_multiview_valid_mask(self, z_depth_maps, views):
        """
        Multi-view reprojection filtering following CityGS-X style.

        z_depth_maps:
            list of [H, W] corrected z-depth maps.

        Return:
            valid_masks:
                list of [H, W] bool masks.
        """
        device = torch.device("cuda")
        nearest_ids = self._get_nearest_view_ids(views)

        valid_masks = []

        for i, ref_view in enumerate(tqdm(views, desc="[DepthPrior] Multi-view depth filtering")):
            ref_z = z_depth_maps[i].to(device)

            fx, fy, cx, cy, W, H = self._camera_intrinsics_from_view(ref_view)

            ref_valid = ref_z > self.depth_filter_min_depth
            pts_world, ref_pixels = self._backproject_z_depth_to_world(ref_z, ref_view, device)

            consistent_count = torch.zeros((H * W,), dtype=torch.int32, device=device)

            for j in nearest_ids[i]:
                nei_view = views[j]
                nei_z = z_depth_maps[j].to(device)

                # Project reference points to neighbor view.
                nei_pixels, _, proj_valid = self._project_world_to_view(
                    pts_world,
                    nei_view,
                    device
                )

                sampled_nei_z = self._sample_depth_at_pixels(
                    nei_z,
                    nei_pixels,
                    nei_view,
                    device
                )

                sampled_valid = sampled_nei_z > self.depth_filter_min_depth
                valid = proj_valid & sampled_valid & ref_valid.reshape(-1)

                if valid.sum() == 0:
                    continue

                # Reconstruct points from neighbor depth at projected pixels.
                nfx, nfy, ncx, ncy, nW, nH = self._camera_intrinsics_from_view(nei_view)

                u = nei_pixels[:, 0]
                v = nei_pixels[:, 1]
                z = sampled_nei_z

                X = (u - ncx) / nfx * z
                Y = (v - ncy) / nfy * z
                pts_nei_cam = torch.stack([X, Y, z], dim=-1)

                Rn = torch.tensor(nei_view.R, dtype=torch.float32, device=device)
                Tn = torch.tensor(nei_view.T, dtype=torch.float32, device=device)
                pts_nei_world = (pts_nei_cam - Tn) @ Rn.transpose(0, 1)

                # Reproject neighbor-reconstructed points back to reference view.
                ref_pixels_back, _, back_valid = self._project_world_to_view(
                    pts_nei_world,
                    ref_view,
                    device
                )

                pixel_error = torch.linalg.norm(ref_pixels_back - ref_pixels, dim=-1)

                good = valid & back_valid & (pixel_error < self.depth_filter_pixel_thresh)

                consistent_count += good.int()

            mask = (
                    ref_valid.reshape(-1)
                    & (consistent_count >= self.depth_filter_min_consistent)
            )

            valid_masks.append(mask.reshape(H, W).detach().cpu())

        return valid_masks

    def _prepare_filtered_corrected_depth(self):
        """
        Prepare filtered corrected depth maps once before training.

        self.corrected_depth_maps:
            list of [H, W, 1] ray-depth maps.

        self.corrected_depth_masks:
            list of [H, W, 1] valid masks.
        """
        print("[DepthPrior] Preparing filtered corrected depth maps...")

        if not os.path.exists(self.corrected_depth_params_path):
            raise FileNotFoundError(
                f"depth_params.json not found: {self.corrected_depth_params_path}"
            )

        with open(self.corrected_depth_params_path, "r") as f:
            self.corrected_depth_params = json.load(f)

        views = self.scene.getTrainCameras()

        z_depth_maps = []
        for view in tqdm(views, desc="[DepthPrior] Loading corrected depth"):
            z_depth = self._load_corrected_z_depth(view)
            z_depth_maps.append(z_depth)

        if self.depth_filter_enable:
            valid_masks = self._compute_multiview_valid_mask(z_depth_maps, views)
        else:
            valid_masks = [
                (d > self.depth_filter_min_depth).cpu()
                for d in z_depth_maps
            ]

        ray_depth_maps = []
        for z_depth, view, mask in zip(z_depth_maps, views, valid_masks):
            ray_depth = self._z_depth_to_ray_depth(
                z_depth,
                view,
                device=torch.device("cpu")
            )

            ray_depth[~mask] = 0.0
            ray_depth_maps.append(ray_depth[..., None].cpu())

        self.corrected_depth_maps = ray_depth_maps
        self.corrected_depth_masks = [
            m[..., None].cpu()
            for m in valid_masks
        ]

        valid_ratios = [
            float(m.float().mean().item())
            for m in valid_masks
        ]

        print(
            f"[DepthPrior] Done. "
            f"Mean valid ratio: {np.mean(valid_ratios):.4f}, "
            f"min: {np.min(valid_ratios):.4f}, "
            f"max: {np.max(valid_ratios):.4f}"
        )
    ####################################
    
    def preprocess_data(self, batch, stage):
        
        if 'index' in batch: # validation / testing
            index = batch['index']
        else:
            if self.config.model.batch_image_sampling:
                index = torch.randint(0, len(self.dataset.all_images), size=(self.train_num_rays,), device=self.dataset.all_images.device)
                
            else:
                index = torch.randint(0, len(self.dataset.all_images), size=(1,), device=self.dataset.all_images.device)
        if stage in ['train']:
            c2w = self.dataset.all_c2w[index]
            x = torch.randint(
                0, self.dataset.w, size=(self.train_num_rays,), device=self.dataset.all_images.device
            )
            y = torch.randint(
                0, self.dataset.h, size=(self.train_num_rays,), device=self.dataset.all_images.device
            )
            if self.dataset.directions.ndim == 3: # (H, W, 3)
                directions = self.dataset.directions[y, x]
            elif self.dataset.directions.ndim == 4: # (N, H, W, 3)
                directions = self.dataset.directions[index, y, x]
            rays_o, rays_d = get_rays(directions, c2w)

            rgb = self.dataset.all_images[index, y, x].view(-1, self.dataset.all_images.shape[-1]).to(self.rank)
            fg_mask = self.dataset.all_fg_masks[index, y, x].view(-1).to(self.rank)

        else:
            c2w = self.dataset.all_c2w[index][0]
            if self.dataset.directions.ndim == 3: # (H, W, 3)
                directions = self.dataset.directions
            elif self.dataset.directions.ndim == 4: # (N, H, W, 3)
                directions = self.dataset.directions[index][0] 
            rays_o, rays_d = get_rays(directions, c2w)
            
            rgb = self.dataset.all_images[index].view(-1, self.dataset.all_images.shape[-1]).to(self.rank)
            fg_mask = self.dataset.all_fg_masks[index].view(-1).to(self.rank)

        rays = torch.cat([rays_o, F.normalize(rays_d, p=2, dim=-1)], dim=-1)

        if stage in ['train']:
            if self.config.model.background_color == 'white':
                self.model.background_color = torch.ones((3,), dtype=torch.float32, device=self.rank)
            elif self.config.model.background_color == 'random':
                self.model.background_color = torch.rand((3,), dtype=torch.float32, device=self.rank)
            else:
                raise NotImplementedError
        else:
            self.model.background_color = torch.ones((3,), dtype=torch.float32, device=self.rank)
        
        if self.dataset.apply_mask:
            rgb = rgb * fg_mask[...,None] + self.model.background_color * (1 - fg_mask[...,None])
        if stage in ['train']:
            batch.update({
                'rays': rays,
                'rgb': rgb,
                'fg_mask': fg_mask,
                'used_index': index,
                'used_y': y,
                'used_x': x,
            }) 
        else:
            batch.update({
                'rays': rays,
                'rgb': rgb,
                'fg_mask': fg_mask,
            })

    #Only training Scaffold-GS for the first 'pretrain_step' iterations
    def pretrain_gs(self):
        datasetname=self.args.source_path.split('/')[-1]
        for iteration in range(0, self.pretrain_step + 1): 
            iter_start = torch.cuda.Event(enable_timing = True)
            iter_end = torch.cuda.Event(enable_timing = True)
            iter_start.record()
            self.gaussians.update_learning_rate(iteration)

            if not self.viewpoint_stack:
                self.viewpoint_stack = self.scene.getTrainCameras().copy()
                self.dataset_size = len(self.viewpoint_stack)
                
            viewpoint_cam = self.viewpoint_stack.pop(randint(0, len(self.viewpoint_stack)-1))
            random_background = torch.rand(3).cuda()
            # voxel_visible_mask = gaussian_renderer.prefilter_voxel(viewpoint_cam, self.gaussians, self.piplin, self.background)
            voxel_visible_mask = gaussian_renderer.prefilter_voxel(viewpoint_cam, self.gaussians, self.piplin, random_background)

            retain_grad = (iteration < self.op.update_until and iteration >= 0)

            time2=time.time()

            render_pkg = gaussian_renderer.render(viewpoint_cam, self.gaussians, self.piplin, random_background, visible_mask=voxel_visible_mask, retain_grad=retain_grad, out_depth=True, return_normal=True, radius=self.config.model.radius)

            image, viewspace_point_tensor, visibility_filter, offset_selection_mask, radii, scaling, opacity, depth_rendered_inv = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["selection_mask"], render_pkg["radii"], render_pkg["scaling"], render_pkg["neural_opacity"], render_pkg["depth_hand"]
            
            time3=time.time()
            time_2=time3-time2
            depth_l1_weight = get_expon_lr_func(0.001, 0.0001,max_steps=self.pretrain_step)
            self.tb_writer.add_scalar(f'{datasetname}'+'/pure_gs_forward', time_2, iteration)
            if iteration <= self.op.iterations:
                gt_image = viewpoint_cam.original_image.cuda()
                Ll1 = l1_loss(image, gt_image)
                scaling_reg = scaling.prod(dim=1).mean()
                loss_gaussian= (1.0 - self.op.lambda_dssim) * Ll1 + self.op.lambda_dssim * (1.0 - ssim(image, gt_image)) + 0.01*scaling_reg
                
                if depth_inv_flag:
                    depth_rendered_inv = depth_rendered_inv.squeeze(0)
                    depth_gt_inv = viewpoint_cam.depth_gt.cuda()
                    l1_loss_depth = torch.abs(depth_gt_inv - depth_rendered_inv).mean()
                    loss_depth = depth_l1_weight(iteration) * l1_loss_depth
                    loss_gaussian += loss_depth
                    
                loss_gaussian.backward()

                time4=time.time()
                time_3=time4-time3
                self.tb_writer.add_scalar(f'{datasetname}'+'/pure_gs_backward', time_3, iteration)
                iter_end.record()

                with torch.no_grad():
                    self.ema_loss_for_log = 0.4 * loss_gaussian.item() + 0.6 * self.ema_loss_for_log
                    self.ema_gs_depth_for_log = 0.4 * loss_depth + 0.6 * self.ema_gs_depth_for_log
                    if iteration % 10 == 0:
                        loss_dict = {
                            "Loss": f"{self.ema_loss_for_log:.{7}f}",
                            "Depth": f"{self.ema_gs_depth_for_log:.{7}f}",
                            "Points": f"{len(self.gaussians.get_anchor)}"
                        }
                        self.progress_bar.set_postfix(loss_dict)
                        self.progress_bar.update(10)
                    if iteration == self.op.iterations:
                        self.progress_bar.close()
                    training_report(self.tb_writer, self.args.source_path.split('/')[-1], iteration, Ll1, loss_gaussian, l1_loss, iter_start.elapsed_time(iter_end), self.args.test_iterations, self.scene, gaussian_renderer.render, (self.piplin, self.background), None, self.loggger)
                    if (iteration in self.saving_iterations):
                        self.loggger.info("\n[ITER {}] Saving Gaussians".format(iteration))
                        self.scene.save(iteration)

                    if iteration < self.op.update_until and iteration > self.op.start_stat:
                        self.gaussians.training_statis(viewspace_point_tensor, opacity, visibility_filter, offset_selection_mask, voxel_visible_mask)
                        
                        # densification
                        if iteration > self.op.update_from and iteration % 100 ==0: # opt.update_intern_interval == 0:
                            self.gaussians.adjust_anchor(check_interval=self.op.update_interval, extent=self.scene.cameras_extent, success_threshold=self.op.success_threshold, grad_threshold=self.op.densify_grad_threshold, min_opacity=self.op.min_opacity)

                    # Optimizer step
                    if iteration < self.op.iterations:
                        self.gaussians.optimizer.step()
                        self.gaussians.optimizer.zero_grad(set_to_none = True)

                    if (iteration in self.args.checkpoint_iterations):
                        # if 'debug' not in scene.model_path:
                        self.loggger.info("\n[ITER {}] Saving Checkpoint".format(iteration))
                        torch.save((self.gaussians.capture(), iteration), self.scene.model_path + "/chkpnt" + str(iteration) + ".pth")
    
    # vector similarity
    def cos_similarity_loss(self, a, b):
        return 1.0-((a*b).sum(dim=-1) / (a.norm(dim=-1)*b.norm(dim=-1)+1e-8)).abs().mean()

    # Training step for both Scaffold-GS and Instant-nsr
    def training_step(self, batch, batch_idx):
        random_background = torch.rand(3).cuda()
        datasetname=self.args.source_path.split('/')[-1]
        time1=time.time()

        if self.last_iteration_time!=0:
            time_5=time1-self.last_iteration_time
            
            self.tb_writer.add_scalar(f'{datasetname}'+'/time_5', time_5, self.current_epoch_set)

        self.current_epoch_set=self.current_epoch_set+1

        #inite loss of gs
        loss_gaussian=0

        # Reducing the normal and depth loss weight in the later iterations
        if self.current_epoch_set > 15000:
        # if self.current_epoch_set > (self.op.iterations-15000)/2:
            self.config.system.loss.normal_w = self.config.system.loss.normal_w/10
            self.config.system.loss.depth_w = self.config.system.loss.depth_w/10

        if self.config.model.if_gaussian:
            current_epoch_gs = self.current_epoch_set + self.pretrain_step
            iter_start = torch.cuda.Event(enable_timing = True)
            iter_end = torch.cuda.Event(enable_timing = True)
            iter_start.record()
            self.gaussians.update_learning_rate(current_epoch_gs)

            # Get the same image index as Instant-nsr
            viewpoint_cam = self.scene.getTrainCameras()[batch['used_index']]

            # Get the same pixel indexes as Instant-nsr
            yy = batch['used_y']
            xx = batch['used_x']

            voxel_visible_mask = gaussian_renderer.prefilter_voxel(viewpoint_cam, self.gaussians, self.piplin, random_background)

            retain_grad = (current_epoch_gs < self.op.update_until and current_epoch_gs >= 0)
            render_pkg = gaussian_renderer.render(viewpoint_cam, self.gaussians, self.piplin, random_background, visible_mask=voxel_visible_mask, retain_grad=retain_grad, out_depth=True, return_normal=True, radius=self.config.model.radius)

            image, viewspace_point_tensor, visibility_filter, offset_selection_mask, radii, scaling, opacity_gs, gs_depth_hand,gs_normal = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["selection_mask"], render_pkg["radii"], render_pkg["scaling"], render_pkg["neural_opacity"], render_pkg["depth_hand"], render_pkg["gs_normal"]
            gs_depth = gs_depth_hand.mean(dim=0,keepdim=True).permute(1, 2, 0)
            
            gs_xyz = render_pkg["xyz"]
            rotation_repeat = render_pkg["rot"]
            visible_mask = render_pkg["visibility_filter"]
            picked_gs_depth = gs_depth[yy, xx]
            # ------------------------------------------------------------
            # Use filtered corrected depth for SDF sampling and SDF depth supervision.
            # Invalid pixels fall back to raw Gaussian depth.
            # ------------------------------------------------------------
            picked_depth_for_sdf = picked_gs_depth
            picked_depth_valid = torch.ones_like(picked_gs_depth, dtype=torch.bool)

            if self.use_filtered_corrected_depth and self.corrected_depth_maps is not None:
                view_idx = int(batch['used_index'].item()) if batch['used_index'].numel() == 1 else int(
                    batch['used_index'][0].item())

                depth_map = self.corrected_depth_maps[view_idx].to(picked_gs_depth.device)
                depth_mask = self.corrected_depth_masks[view_idx].to(picked_gs_depth.device)

                picked_corr_depth = depth_map[yy, xx]
                picked_corr_mask = depth_mask[yy, xx].bool()

                blend = self.corrected_depth_blend

                picked_depth_for_sdf = picked_gs_depth.clone()
                picked_depth_for_sdf[picked_corr_mask] = (
                        (1.0 - blend) * picked_gs_depth[picked_corr_mask]
                        + blend * picked_corr_depth[picked_corr_mask]
                )

                picked_depth_valid = picked_corr_mask

            gs_normal = gs_normal.permute(1, 2, 0)
            picked_gs_normal = gs_normal[yy,xx]
            depth_gt_inv = viewpoint_cam.depth_gt.cuda()
            picked_gt_depth = depth_gt_inv[yy, xx]
            time2=time.time()
            time_1=time2-time1
            
            self.tb_writer.add_scalar(f'{datasetname}'+'/time_1', time_1, self.current_epoch_set)
        # Using predicted depth of Scaffold-GS to guide the ray sampling of Instant-nsr after warm-up of Instant-nsr.

        picked_depth_for_sdf_dt = picked_depth_for_sdf.detach()
        picked_gs_normal_dt = picked_gs_normal.detach()

        if self.current_epoch_set > self.config.model.geometry.xyz_encoding_config.start_step:

            out = self(batch, gs_depth=picked_depth_for_sdf_dt, gs_normal=picked_gs_normal_dt, use_depth_guide=True)
        else:

            out = self(batch,None, None, use_depth_guide=False)
        time3=time.time()
        time_2=time3-time2
        self.tb_writer.add_scalar(f'{datasetname}'+'/time_2', time_2, self.current_epoch_set)

        # If all the sampled pixels are belong to background, skiping this training iteration. 
        if out['zero_samples']==True:
            return None
        
        # loss of Instant-NSR
        loss = 0.
        opacity_loss = 0.
        
        if self.current_epoch_set > self.config.model.geometry.xyz_encoding_config.start_step and self_super_face:
            valid_mask = ~torch.isnan(out['gt_distance']) & (out['weights'] > 0) & (out['gt_distance'] != 0)  # 更紧凑的筛选
            gt_sdf = out['gt_distance'][valid_mask].detach()
            pred_sdf = out['sdf_samples'][valid_mask]

            if gt_sdf.numel() > 10:  # 避免无样本时出错
                loss_sdf = chunked_huber_loss(pred_sdf, gt_sdf, delta=0.05)
                
                if self.config.system.get("surface_self_supervision_enabled", True):
                    loss += loss_sdf
            else:
                if valid_mask.sum() == 0:
                    print(">> Warning: No valid gt_sdf for this batch.")
                else:
                    gt_sdf = out['gt_distance'][valid_mask]
                    pred_sdf = out['sdf_samples'][valid_mask]
                    loss_sdf = huber_loss(pred_sdf, gt_sdf, delta=0.05)
                    if self.config.system.get("surface_self_supervision_enabled", True):
                        loss += loss_sdf * min(1.0, valid_mask.sum() / 10.0)

        # predicted normal and depth of Scaffold-GS, taken as GT of the Instant-NSR side

        # The depth loss for the Instant-nsr.
        valid_ray_mask = out['rays_valid'][..., 0]

        fixed_picked_gs_normal = picked_gs_normal[valid_ray_mask].detach()
        fixed_picked_depth_for_sdf = picked_depth_for_sdf[valid_ray_mask].detach()
        fixed_picked_depth_valid = picked_depth_valid[valid_ray_mask].detach()

        diff_neus = torch.abs(
            out['depth'][valid_ray_mask] - fixed_picked_depth_for_sdf
        )

        # Only use reliable corrected-depth pixels for SDF depth supervision.
        # If corrected depth is disabled, picked_depth_valid is all True.
        diff_neus[~fixed_picked_depth_valid.squeeze(-1)] = 0

        # Filter out the huge depth differents, which could be the impact of background.
        if self.current_epoch_set > self.config.model.geometry.xyz_encoding_config.start_step:
            depth_ratio = 10.0
        else:
            depth_ratio = 2.0
        diff_neus[diff_neus > self.config.model.radius/depth_ratio] = 0
        diff_neus_count = (diff_neus>0).sum()
        loss_depth_L1 = diff_neus.sum() / (diff_neus_count+1e-8)
        # normalzied the depth loss by the frontground size.
        loss += loss_depth_L1 * self.C(self.config.system.loss.depth_w)/self.config.model.radius
        self.log('train/loss_depth_L1_neus', float(loss_depth_L1/self.config.model.radius))

        # The normal loss for the Instant-nsr is only taken into account after the warmup period.
        if self.current_epoch_set > self.config.model.geometry.xyz_encoding_config.start_step:
            normal_diff = self.cos_similarity_loss(fixed_picked_gs_normal,out['comp_normal'][out['rays_valid'][...,0]])
            loss +=  normal_diff * self.config.system.loss.normal_w
        else:
            normal_diff = self.cos_similarity_loss(fixed_picked_gs_normal,out['comp_normal'][out['rays_valid'][...,0]])
            loss +=  normal_diff * 0.0
        self.log('train/normal_loss_neus', normal_diff)

        # update train_num_rays
        if self.config.model.dynamic_ray_sampling:
            train_num_rays = int(self.train_num_rays * (self.train_num_samples / out['num_samples_full'].sum().item()))        
            self.train_num_rays = min(int(self.train_num_rays * 0.9 + train_num_rays * 0.1), self.config.model.max_train_num_rays)
        self.log('train/num_rays', float(self.train_num_rays), prog_bar=True)

        # RGB L1 loss
        loss_rgb_l1 = F.l1_loss(out['comp_rgb_full'][out['rays_valid_full'][...,0]], batch['rgb'][out['rays_valid_full'][...,0]])
        self.log('train/loss_rgb', loss_rgb_l1)
        loss += loss_rgb_l1 * self.C(self.config.system.loss.lambda_rgb_l1)        

        # Eikonal loss
        loss_eikonal = ((torch.linalg.norm(out['sdf_grad_samples'], ord=2, dim=-1) - 1.)**2).mean()
        self.log('train/loss_eikonal', loss_eikonal)
        loss += loss_eikonal * 0.001

        # Curvature loss, Note that the curvature loss weight is adaptived to the training iteration.
        if self.C(self.config.system.loss.lambda_smoothing)>0:
            loss_smoothing = out['smoothing'].abs().mean()
            self.log('train/loss_smoothing', loss_smoothing)
            
            loss+=  loss_smoothing * self.C(self.config.system.loss.lambda_smoothing)
          
        losses_model_reg = self.model.regularizations(out)
        for name, value in losses_model_reg.items():
            self.log(f'train/loss_{name}', value)
            loss_ = value * self.C(self.config.system.loss[f"lambda_{name}"])
            loss += loss_
        
        for name, value in self.config.system.loss.items():
            if name.startswith('lambda'):
                self.log(f'train_params/{name}', self.C(value))

        # log
        self.log('train/inv_s', out['inv_s'], prog_bar=True)
        
        time4=time.time()
        time_3=time4-time3
        self.tb_writer.add_scalar(f'{datasetname}'+'/time_3', time_3, self.current_epoch_set)
        #
        eps1 = 0.0005
        #
        eps2 = 0.015
        #
        eps3 = 0.050

        # Calculate the loss of Scaffold-GS
        if self.config.model.if_gaussian:
            if current_epoch_gs <= self.op.iterations:
                gt_image = viewpoint_cam.original_image.cuda()

                # RGB L1 loss
                Ll1 = l1_loss(image, gt_image)
                self.log('train/GS_render_loss', Ll1)

                # Scalling loss 
                scaling_reg = scaling.prod(dim=1).mean()
                self.log('train/GS_scaling_reg', scaling_reg)
                
                # Predicted depth and normal of Instant-NSR, taken as GT of the GS side.
                fixed_neus_picked_depth = out['depth'][out['rays_valid'][...,0]].detach()
                fixed_neus_picked_normal = out['comp_normal'][out['rays_valid'][...,0]].detach()
               
                #SSIM loss
                ssim_loss = 1.0 - ssim(image, gt_image)
                self.log('train/GS_ssim_loss', ssim_loss)

                if alignment_loss_flag:
                    positions_visible = gs_xyz[visible_mask]
                    rotation_visible = rotation_repeat[visible_mask]

                    xyz_sdf = self.model.geometry(positions_visible, with_grad=False, with_feature=False)
                    xyz_sdf = torch.clamp(xyz_sdf, min=0)

                    sdf_mean = xyz_sdf.mean().item()
                    mask_align = xyz_sdf < eps1

                    if mask_align.sum() > 0:
                        positions_visible = positions_visible[mask_align]
                        rotation_visible = rotation_visible[mask_align]

                        alignment_loss = 0.0
                        batch_size = 20000
                        num_batches = (positions_visible.shape[0] + batch_size - 1) // batch_size

                        for i in range(num_batches):
                            start_idx = i * batch_size
                            end_idx = min((i + 1) * batch_size, positions_visible.shape[0])

                            batch_pos = positions_visible[start_idx:end_idx].detach().clone().requires_grad_(True)
                            batch_rot = rotation_visible[start_idx:end_idx]

                            local_axis = torch.tensor([1, 0, 0], device=batch_pos.device, dtype=batch_rot.dtype).expand(
                                batch_pos.shape[0], -1)
                            principal_dirs = quat_apply(batch_rot, local_axis)

                            _, gradients = self.model.geometry(batch_pos, with_grad=True, with_feature=False)
                            sdf_normals = F.normalize(gradients, dim=-1)

                            dot = torch.sum(principal_dirs * sdf_normals, dim=1)
                            batch_loss = (1 - torch.abs(dot)).mean()

                            alignment_loss += batch_loss.item() * (end_idx - start_idx)

                        alignment_loss = alignment_loss / positions_visible.shape[0]
                        alignment_loss = torch.tensor(alignment_loss, device=positions_visible.device)
                    else:
                        alignment_loss = torch.tensor(0.0, device=gs_xyz.device)
                else:
                    alignment_loss = torch.tensor(0.0, device=gs_xyz.device)
                    
                # Normal loss of the GS side.
                # Ignore normal loss in the warmup period of Instant-NSR 
                if self.current_epoch_set < self.config.model.geometry.xyz_encoding_config.start_step:                
                    normal_loss_gs = 0.0
                else:
                    normal_loss_gs = self.cos_similarity_loss(picked_gs_normal[out['rays_valid'][...,0]],fixed_neus_picked_normal)* self.config.system.loss.normal_w

                self.log('train/GS_normal_loss_gs', normal_loss_gs)
                # depth loss of GS side
                
                depth_l1_weight = get_expon_lr_func(0.001, 0.0001, max_steps=30000)
                if depth_inv_flag:
                    l1_loss_depth = torch.abs(picked_gt_depth - picked_gs_depth).mean()
                    loss_gaussian += depth_l1_weight(self.current_epoch_set) * l1_loss_depth
                    
                diff = torch.abs(fixed_neus_picked_depth - picked_gs_depth[out['rays_valid'][...,0]])
                
                # Filter out the huge depth differents, which could be the impact of background.
                depth_ratio = 10.0
                
                diff[diff > self.config.model.radius/depth_ratio] = 0
                
                diff_count = (diff>0.0).sum()

                loss_depth_L1_gs = diff.sum() / (diff_count+1e-8)
                self.log('train/GS_loss_depth', loss_depth_L1_gs)

                # normalzied the depth loss by the frontground size.
                depth_loss_gs = loss_depth_L1_gs * self.C(self.config.system.loss.depth_w)/self.config.model.radius

                if opacity_loss_flag:
                    sigma_weight = 0.02
                    scaling = self.gaussians.get_scaling[:, :3]
                    scaling_repeat = scaling.unsqueeze(dim=1).repeat([1, self.gaussians.n_offsets, 1]).view([-1, 3])
                    gs_positions = self.gaussians.get_anchor.unsqueeze(dim=1).repeat(
                        [1, self.gaussians.n_offsets, 1]).view([-1, 3]) + self.gaussians._offset.view(
                        [-1, 3]) * scaling_repeat

                    min_point = torch.tensor(
                        [-self.config.model.radius, -self.config.model.radius, -self.config.model.radius],
                        device=gs_positions.device)
                    max_point = torch.tensor(
                        [self.config.model.radius, self.config.model.radius, self.config.model.radius],
                        device=gs_positions.device)
                    inside_box = (gs_positions > min_point) & (gs_positions < max_point)
                    inside_box = inside_box.all(dim=1)

                    inside_positions = gs_positions[inside_box]
                    # set the sdf of 3D gaussians in the background to 100000.
                    xyz_sdf = torch.ones(gs_positions.shape[0]).to(gs_positions.device) * 100000
                    # calculate the sdf of 3D Gaussians in the frontground.
                    inside_xyz_sdf = forward_sdf_in_chunks(inside_positions, self.model, chunk_size=50000)

                        

                    xyz_sdf[inside_box] = inside_xyz_sdf
                    mask_opacity = (xyz_sdf >= eps3) & inside_box
                    if mask_opacity.sum() > 0:
                        sdf_values = xyz_sdf[mask_opacity].unsqueeze(1)
                        opacity_gt = sdf_weight_map(sdf_values)
                        opacity_pred = self.gaussians.get_opacity.unsqueeze(1).repeat(1, self.gaussians.n_offsets, 1).view(-1, 1)
                        opacity_pred_selected = opacity_pred[mask_opacity]
                        weights = torch.exp(- (sdf_values ** 2) / (sigma_weight ** 2))
                        mse = (opacity_pred_selected - opacity_gt) ** 2
                        opacity_loss = (weights * mse).sum() / (weights.sum() + 1e-8)
                    else:
                        opacity_loss = torch.tensor(0.0, device=gs_positions.device)

                # GS loss and backward
                loss_gaussian= (1.0 - self.op.lambda_dssim) * Ll1 + \
                    self.op.lambda_dssim * ssim_loss + 0.01*scaling_reg + \
                        depth_loss_gs  + \
                            normal_loss_gs + 0.01 * opacity_loss + 0.0001 * alignment_loss
                
                self.log('train/loss_gaussian', float(loss_gaussian))
                time41=time.time()
                time_41=time41-time4
                self.tb_writer.add_scalar(f'{datasetname}'+'/time_41', time_41, self.current_epoch_set)

                loss_gaussian.backward()
                iter_end.record()

                time42=time.time()
                time_42=time42-time41
                self.tb_writer.add_scalar(f'{datasetname}'+'/time_42', time_42, self.current_epoch_set)

                # GS densification
                with torch.no_grad():
                    self.ema_loss_for_log = 0.4 * loss_gaussian.item() + 0.6 * self.ema_loss_for_log
                    self.ema_scaling_loss_for_log = 0.4 * scaling_reg if scaling_reg is not None else 0.0 + 0.6 * self.ema_scaling_loss_for_log
                    self.ema_opacity_loss_for_log = 0.4 * opacity_loss if opacity_loss is not None else 0.0 + 0.6 * self.ema_opacity_loss_for_log
                    self.ema_alignment_loss_for_log = 0.4 * alignment_loss.item() if alignment_loss is not None else 0.0 + 0.6 * self.ema_alignment_loss_for_log
                    self.ema_gs_sdf_depth_for_log = 0.4 * depth_loss_gs if depth_loss_gs is not None else 0.0 + 0.6 * self.ema_gs_sdf_depth_for_log
                    self.ema_gs_sdf_normal_for_log = 0.4 * normal_loss_gs if normal_loss_gs is not None else 0.0 + 0.6 * self.ema_gs_sdf_normal_for_log
                    
                    if current_epoch_gs % 10 == 0:
                        loss_dict = {
                            "Loss": f"{self.ema_loss_for_log:.{5}f}",
                            "Scale": f"{self.ema_scaling_loss_for_log:.{12}f}",
                            "Opac": f"{self.ema_opacity_loss_for_log:.{5}f}",
                            "alig": f"{self.ema_alignment_loss_for_log:.{5}f}",
                            "Dep": f"{self.ema_gs_sdf_depth_for_log:.{12}f}",
                            "Nor": f"{self.ema_gs_sdf_normal_for_log:.{12}f}",
                            "Points": f"{len(self.gaussians.get_anchor)}"
                        }
                        self.progress_bar.set_postfix(loss_dict)
                        self.progress_bar.update(10)
                    
                    if current_epoch_gs == self.op.iterations:
                        self.progress_bar.close()
                    training_report(self.tb_writer, self.args.source_path.split('/')[-1], current_epoch_gs, Ll1, loss_gaussian, l1_loss, iter_start.elapsed_time(iter_end), self.args.test_iterations, self.scene, gaussian_renderer.render, (self.piplin, self.background), None, self.loggger)
                    if (current_epoch_gs in self.saving_iterations):
                        self.loggger.info("\n[ITER {}] Saving Gaussians".format(current_epoch_gs))
                        self.scene.save(current_epoch_gs)
                    time43=time.time()
                    time_43=time43-time42
                    self.tb_writer.add_scalar(f'{datasetname}'+'/time_43', time_43, self.current_epoch_set)
                    if current_epoch_gs < self.op.update_until and current_epoch_gs > self.op.start_stat: 
                        
                        self.gaussians.training_statis(viewspace_point_tensor, opacity_gs, visibility_filter, offset_selection_mask, voxel_visible_mask, grad_threshold=self.op.densify_grad_threshold)
                        
                        if current_epoch_gs > self.op.update_from and current_epoch_gs % 100 == 0: # opt.update_intern_interval == 0:
                            if self.geometry_awared_control:
                                # Original density control
                                self.gaussians.adjust_anchor(check_interval=self.op.update_interval, extent=self.scene.cameras_extent, success_threshold=self.op.success_threshold, grad_threshold=self.op.densify_grad_threshold, min_opacity=self.op.min_opacity, growing_weight=self.config.system.growing_weight)
                                
                            else:
                                #  Density control guided by predicted sdf
                                if self.current_epoch_set > self.config.model.geometry.xyz_encoding_config.start_step:
                                    # guide density control after warmup of Instant-nsr
                                    # Identify the 3D Gaussians in the frontground
                                    scaling = self.gaussians.get_scaling[:,:3]
                                    scaling_repeat = scaling.unsqueeze(dim=1).repeat([1, self.gaussians.n_offsets, 1]).view([-1, 3]) 
                                    gs_positions = self.gaussians.get_anchor.unsqueeze(dim=1).repeat([1, self.gaussians.n_offsets, 1]).view([-1, 3]) + self.gaussians._offset.view([-1, 3])*scaling_repeat

                                    min_point = torch.tensor([-self.config.model.radius, -self.config.model.radius, -self.config.model.radius],device=gs_positions.device)
                                    max_point = torch.tensor([self.config.model.radius, self.config.model.radius, self.config.model.radius],device=gs_positions.device)
                                    inside_box = (gs_positions > min_point) & (gs_positions < max_point)
                                    inside_box = inside_box.all(dim=1)

                                    inside_positions = gs_positions[inside_box]
                                    # set the sdf of 3D gaussians in the background to 100000.
                                    xyz_sdf = torch.ones(gs_positions.shape[0]).to(gs_positions.device)*100000
                                    # calculate the sdf of 3D Gaussians in the frontground.
                                    inside_xyz_sdf = self.model.geometry(inside_positions, with_grad=False, with_feature=False)

                                    xyz_sdf[inside_box] = inside_xyz_sdf
                                    # calculate the sdf of anchor points in the frontground
                                    anchor_positions = self.gaussians.get_anchor
                                    anchor_inside_box = (anchor_positions > min_point) & (anchor_positions < max_point)
                                    anchor_inside_box = anchor_inside_box.all(dim=1)
                                    anchor_sdf = self.model.geometry(anchor_positions, with_grad=False, with_feature=False)
                                      
                                else:
                                    # using the original density control in the warmup of Instant-nsr
                                    xyz_sdf=None
                                    anchor_sdf=None
                                    inside_box=None
                                    anchor_inside_box=None
                                self.gaussians.adjust_anchor(check_interval=self.op.update_interval, extent=self.scene.cameras_extent, success_threshold=self.op.success_threshold, grad_threshold=self.op.densify_grad_threshold, min_opacity=self.op.min_opacity, xyz_sdf=xyz_sdf, anchor_sdf=anchor_sdf, inside_box=inside_box, anchor_inside_box=anchor_inside_box, growing_weight=self.config.system.growing_weight)

                    elif current_epoch_gs == self.op.update_until:
                        del self.gaussians.anchor_demon
                        del self.gaussians.opacity_accum
                        del self.gaussians.offset_gradient_accum
                        del self.gaussians.offset_denom
                        torch.cuda.empty_cache()
                    time44=time.time()
                    time_44=time44-time43
                    self.tb_writer.add_scalar(f'{datasetname}'+'/time_44', time_44, self.current_epoch_set)
                    
                    # Optimizer step
                    if current_epoch_gs < self.op.iterations:
                        self.gaussians.optimizer.step()
                        self.gaussians.optimizer.zero_grad(set_to_none = True)

                    if (current_epoch_gs in self.args.checkpoint_iterations):
                        self.loggger.info("\n[ITER {}] Saving Checkpoint".format(current_epoch_gs))
                        torch.save((self.gaussians.capture(), current_epoch_gs), self.scene.model_path + "/chkpnt" + str(current_epoch_gs) + ".pth")
                    time45=time.time()
                    time_45=time45-time44
                    self.tb_writer.add_scalar(f'{datasetname}'+'/time_45', time_45, self.current_epoch_set)

                new_gaussians = []
                
                if self.op.add_iteration_begin < current_epoch_gs < self.op.add_iteration_after and (
                        current_epoch_gs % self.op.add_interval == 0) and add_new_gaussian:
                    print("adding anchor!!!")

                    scaling = self.gaussians.get_scaling[:, :3]
                    scaling_repeat = scaling.unsqueeze(dim=1).repeat([1, self.gaussians.n_offsets, 1]).view([-1, 3])
                    gs_positions = self.gaussians.get_anchor.unsqueeze(dim=1).repeat(
                        [1, self.gaussians.n_offsets, 1]).view([-1, 3]) + self.gaussians._offset.view(
                        [-1, 3]) * scaling_repeat

                    min_point = torch.tensor(
                        [-self.config.model.radius, -self.config.model.radius, -self.config.model.radius],
                        device=gs_positions.device)
                    max_point = torch.tensor(
                        [self.config.model.radius, self.config.model.radius, self.config.model.radius],
                        device=gs_positions.device)
                    inside_box = (gs_positions > min_point) & (gs_positions < max_point)
                    inside_box = inside_box.all(dim=1)

                    inside_positions = gs_positions[inside_box]
                    # set the sdf of 3D gaussians in the background to 100000.
                    xyz_sdf = torch.ones(gs_positions.shape[0]).to(gs_positions.device) * 100000
                    # calculate the sdf of 3D Gaussians in the frontground.
                    adjusted_centers, inside_xyz_sdf = self.gaussians.compute_adjusted_centers_in_chunks(self.model,
                                                                                                         inside_positions,
                                                                                                         chunk_size=10000)
                    xyz_sdf[inside_box] = inside_xyz_sdf
                    sdf_xyz_distance = torch.abs(inside_xyz_sdf.squeeze())

                    valid_mask_1 = sdf_xyz_distance <= eps2
                    valid_mask_2 = sdf_xyz_distance >= 0.0001
                    valid_mask = valid_mask_1 & valid_mask_2

                    if valid_mask.sum() > 0:

                        valid_positions = adjusted_centers[valid_mask]
                        existing_points = gs_positions.detach()
                        distance_filter_threshold = 0.01
                        valid_mask_final = self.gaussians.filter_duplicates(valid_positions, existing_points,
                                                                            chunk_size=5000,
                                                                            threshold=distance_filter_threshold)

                        valid_positions = valid_positions[valid_mask_final]

                        if len(valid_positions) > 0:

                            existing_anchors = self.gaussians.get_anchor  # (M, 3)
                            existing_feats = self.gaussians._anchor_feat  # (M, feat_dim)

                            # 对新 SDF 近零的点，找最近 anchor
                            with torch.no_grad():
                                nearest_idx = find_nearest_neighbors(valid_positions, existing_anchors, query_batch=20, ref_batch=5000)
                                sample_feats = existing_feats[nearest_idx]  # (N, feat_dim)
                            self.gaussians.lift_sdf_sample_points_to_anchors(
                                (valid_positions, sample_feats), self.model,
                                track_densification=(current_epoch_gs < self.op.update_until),
                            )
                            # 更新 CUDA cache
                            torch.cuda.empty_cache()

        self.last_iteration_time=time.time()

        return {
            'loss': loss
        }

    
    def validation_step(self, batch, batch_idx):
        out = self(batch)
        psnr = self.criterions['psnr'](out['comp_rgb_full'].to(batch['rgb']), batch['rgb'])
        W, H = self.dataset.img_wh
        self.save_image_grid(f"it{self.global_step}-{batch['index'][0].item()}.png", [
            {'type': 'rgb', 'img': batch['rgb'].view(H, W, 3), 'kwargs': {'data_format': 'HWC'}},
            {'type': 'rgb', 'img': out['comp_rgb_full'].view(H, W, 3), 'kwargs': {'data_format': 'HWC'}}
        ] + ([
            {'type': 'rgb', 'img': out['comp_rgb_bg'].view(H, W, 3), 'kwargs': {'data_format': 'HWC'}},
            {'type': 'rgb', 'img': out['comp_rgb'].view(H, W, 3), 'kwargs': {'data_format': 'HWC'}},
        ] if self.config.model.learned_background else []) + [
            {'type': 'grayscale', 'img': out['depth'].view(H, W), 'kwargs': {}},
            {'type': 'rgb', 'img': out['comp_normal'].view(H, W, 3), 'kwargs': {'data_format': 'HWC', 'data_range': (-1, 1)}}
        ])
        return {
            'psnr': psnr,
            'index': batch['index']
        }

    

    def validation_epoch_end(self, out):
        out_set = {}
        for step_out in out:
            out_set[step_out['index'].item()] = {'psnr': step_out['psnr']}

        psnr = torch.mean(torch.stack([o['psnr'] for o in out_set.values()]))
        self.log('val/psnr', psnr, prog_bar=True, rank_zero_only=True)
        self.export()

    def test_step(self, batch, batch_idx):
        out = self(batch)
        psnr = self.criterions['psnr'](out['comp_rgb_full'].to(batch['rgb']), batch['rgb'])
        W, H = self.dataset.img_wh
        self.save_image_grid(f"it{self.global_step}-test/{batch['index'][0].item()}.png", [
            {'type': 'rgb', 'img': batch['rgb'].view(H, W, 3), 'kwargs': {'data_format': 'HWC'}},
            {'type': 'rgb', 'img': out['comp_rgb_full'].view(H, W, 3), 'kwargs': {'data_format': 'HWC'}}
        ] + ([
            {'type': 'rgb', 'img': out['comp_rgb_bg'].view(H, W, 3), 'kwargs': {'data_format': 'HWC'}},
            {'type': 'rgb', 'img': out['comp_rgb'].view(H, W, 3), 'kwargs': {'data_format': 'HWC'}},
        ] if self.config.model.learned_background else []) + [
            {'type': 'grayscale', 'img': out['depth'].view(H, W), 'kwargs': {}},
            {'type': 'rgb', 'img': out['comp_normal'].view(H, W, 3), 'kwargs': {'data_format': 'HWC', 'data_range': (-1, 1)}}
        ])
        return {
            'psnr': psnr,
            'index': batch['index']
        }      

    def test_epoch_end(self, out):
        out_set = {}
        for step_out in out:
            out_set[step_out['index'].item()] = {'psnr': step_out['psnr']}

        psnr = torch.mean(torch.stack([o['psnr'] for o in out_set.values()]))
        self.log('val/psnr', psnr, prog_bar=True, rank_zero_only=True)
        self.export()

    def export(self):
        mesh = self.model.export(self.config.export)
        mesh_filename = (
            f"it{self.global_step}-"
            f"{self.config.model.geometry.isosurface.method}"
            f"{self.config.model.geometry.isosurface.resolution}.ply"
        )
        self.save_mesh(mesh_filename, **mesh)

    def prepare_output_and_logger(self,args):   

        if not args.model_path:
            if os.getenv('OAR_JOB_ID'):
                unique_str=os.getenv('OAR_JOB_ID')
            else:
                unique_str = str(uuid.uuid4())
            args.model_path = os.path.join("./output/", unique_str[0:10])
                
        # Set up output folder
        print("Output folder: {}".format(args.model_path))
        os.makedirs(args.model_path, exist_ok = True)
        with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
            cfg_log_f.write(str(Namespace(**vars(args))))

        # Create Tensorboard writer
        tb_writer = None
        if TENSORBOARD_FOUND:
            tb_writer = SummaryWriter(args.model_path)
        else:
            print("Tensorboard not available: not logging progress")
        return tb_writer

