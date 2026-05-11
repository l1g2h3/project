"""
CT图像重建 —— ASTRA Toolbox 优化版
====================================
优化：
  1. 探测器分辨率 489^2 → 800^2，像素尺寸 0.616mm → 0.3726mm（与体素匹配）
  2. 双边滤波保边去噪 + 自适应硬阈值

流程：
  1. 读取 DICOM 体数据
  2. 预处理：双边滤波 → 自适应阈值 → 硬阈值清零
  3. 正投影（800^2 探测器）
  4. FDK 重建
  5. 保存结果 + 可视化
"""

import numpy as np
import astra
import scipy.io as sio
import os
import pydicom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.restoration import denoise_bilateral

def read_dicom_volume(dicom_folder):
    file_list = [os.path.join(dicom_folder, f) for f in os.listdir(dicom_folder)]
    dicom_slices = []
    for file in file_list:
        try:
            dcm = pydicom.dcmread(file, force=True)
            dicom_slices.append(dcm)
        except:
            continue
    dicom_slices.sort(key=lambda x: float(x.ImagePositionPatient[2]))
    volume = np.stack([s.pixel_array for s in dicom_slices], axis=0).astype(np.float32)
    if volume.shape != (512, 512, 512):
        from scipy.ndimage import zoom
        volume = zoom(volume, (512/volume.shape[0], 512/volume.shape[1], 512/volume.shape[2]), order=1)
    print(f"DICOM read: shape={volume.shape}, range=[{volume.min():.0f}, {volume.max():.0f}]")
    return volume

def preprocess_vessel(volume):
    """
    预处理：双边滤波保边去噪 + 自适应硬阈值清零背景。
    1. 根据背景噪声统计自动计算阈值（3×背景std）
    2. 双边滤波降噪不损血管边缘
    3. CT < threshold 的体素硬清零
    """
    print(f"Preprocess: input range=[{volume.min():.0f}, {volume.max():.0f}]")

    # --- 1. 自适应阈值 ---
    neg_mask = volume < 0
    if np.any(neg_mask):
        bg_std = np.std(volume[neg_mask])
    else:
        bg_std = np.std(volume[volume < np.percentile(volume, 10)])
    threshold = max(3 * bg_std, 50)
    print(f"Preprocess: bg_std={bg_std:.1f}, adaptive_threshold={threshold:.0f} (floor=50)")

    # --- 2. 双边滤波：降噪不损边缘 ---
    # sigma_spatial=1（从2降低）：保护2-3体素宽的小血管不被模糊
    volume = volume.copy()
    volume = volume.astype(np.float64)
    for z in range(volume.shape[0]):
        volume[z] = denoise_bilateral(volume[z], sigma_color=50, sigma_spatial=1)
    volume = volume.astype(np.float32)
    print(f"Preprocess: bilateral filter applied (sigma_color=50, sigma_spatial=1)")

    # --- 3. 硬阈值（保留 CT > threshold 的体素，其余清零） ---
    processed = volume.copy()
    processed[processed < threshold] = 0

    vessel_pct = 100 * np.sum(processed > 0) / processed.size
    print(f"Preprocess: hard threshold={threshold:.0f}, kept {vessel_pct:.1f}% voxels > 0")
    print(f"Preprocess: output range=[{processed.min():.1f}, {processed.max():.1f}]")
    return processed

def setup_astra_geometry_vector(angles, offsetu, offsetv, DSD, DSO,
                                det_rows=800, det_cols=800, du=0.3726, dv=0.3726):
    """
    构建锥形束CT向量几何。
    优化点：det 800^2, pixel 0.3726mm，与体积体素 0.3726mm 匹配。
    """
    num_angles = len(angles)
    vectors = np.zeros((num_angles, 12))

    for i, angle in enumerate(angles):
        # 源位置
        vectors[i, 0] = np.sin(angles[i]) * DSO[i]
        vectors[i, 1] = -np.cos(angles[i]) * DSO[i]
        vectors[i, 2] = 0

        # 探测器中心
        vectors[i, 3] = -np.sin(angles[i]) * (DSD[i] - DSO[i]) + offsetu[i]
        vectors[i, 4] =  np.cos(angles[i]) * (DSD[i] - DSO[i]) + offsetv[i]
        vectors[i, 5] = 0

        # 探测器列方向 (水平)
        vectors[i, 6] = np.cos(angles[i]) * du
        vectors[i, 7] = np.sin(angles[i]) * du
        vectors[i, 8] = 0

        # 探测器行方向 (竖直)
        vectors[i, 9]  = 0
        vectors[i, 10] = 0
        vectors[i, 11] = dv

    proj_geom = astra.create_proj_geom('cone_vec', det_rows, det_cols, vectors)

    vol_shape = (512, 512, 512)
    voxel_size = 0.3726
    vol_geom = astra.create_vol_geom(
        vol_shape[0], vol_shape[1], vol_shape[2],
        -vol_shape[0]/2*voxel_size, vol_shape[0]/2*voxel_size,
        -vol_shape[1]/2*voxel_size, vol_shape[1]/2*voxel_size,
        -vol_shape[2]/2*voxel_size, vol_shape[2]/2*voxel_size
    )
    return proj_geom, vol_geom

def forward_project_astra(volume, vol_geom, proj_geom):
    vol_id = astra.data3d.create('-vol', vol_geom, volume)
    proj_id = astra.data3d.create('-sino', proj_geom, 0)
    cfg = astra.astra_dict('FP3D_CUDA')
    cfg['VolumeDataId'] = vol_id
    cfg['ProjectionDataId'] = proj_id
    alg_id = astra.algorithm.create(cfg)
    astra.algorithm.run(alg_id)
    forward_proj = astra.data3d.get(proj_id)
    astra.algorithm.delete(alg_id)
    astra.data3d.delete(vol_id)
    astra.data3d.delete(proj_id)
    return forward_proj

def fdk_reconstruction_astra(projections_astra, proj_geom, vol_geom):
    proj_id = astra.data3d.create('-sino', proj_geom, projections_astra)
    vol_id = astra.data3d.create('-vol', vol_geom)
    cfg = astra.astra_dict('FDK_CUDA')
    cfg['ProjectionDataId'] = proj_id
    cfg['ReconstructionDataId'] = vol_id
    cfg['FilterType'] = 'ram-lak'
    alg_id = astra.algorithm.create(cfg)
    astra.algorithm.run(alg_id)
    reconstruction = astra.data3d.get(vol_id)
    astra.algorithm.delete(alg_id)
    astra.data3d.delete(proj_id)
    return reconstruction, vol_id

def main():
    # ---- 路径 ----
    mat_path      = r"E:\dsa\DSA2_params.mat"
    recon_bin_path = r"E:\dsa\DSA3_fdk_v2.bin"
    proj_bin_path  = r"E:\dsa\DSA3_proj1_v2.bin"
    dicom_path = r"E:\dsa\3D-DSA数据15例_change.zip\3D-DSA数据15例_change\DongLei\2\1.2.156.14702.2.19.840.18015014515455173.98.20231024115927282.2"

    # ---- 1. 读取扫描参数 ----
    mat_data = sio.loadmat(mat_path)
    angles  = mat_data['fangle'].flatten()
    offsetu = mat_data['offset_u'].flatten()
    offsetv = mat_data['offset_v'].flatten()
    DSD     = mat_data['DSD1'].flatten()
    DSO     = mat_data['DSO1'].flatten()
    print(f"Angles: {len(angles)}, DSD: [{DSD.min():.1f}, {DSD.max():.1f}]mm, "
          f"DSO: [{DSO.min():.1f}, {DSO.max():.1f}]mm")

    # ---- 2. 读取 DICOM 体数据 ----
    data = read_dicom_volume(dicom_path)

    # ---- 3. 预处理：阈值去背景 ----
    data = preprocess_vessel(data)

    # ---- 4. 构建几何（800^2 探测器，0.3726mm 像素） ----
    proj_geom, vol_geom = setup_astra_geometry_vector(angles, offsetu, offsetv, DSD, DSO)
    print(f"Detector: 800x800, pixel: 0.3726mm, FOV: {800*0.3726:.0f}mm")

    # ---- 5. 正投影 ----
    print("Running forward projection...")
    forward_proj = forward_project_astra(data, vol_geom, proj_geom)
    print(f"Forward projection: shape={forward_proj.shape}, range=[{forward_proj.min():.0f}, {forward_proj.max():.0f}]")

    # 保存投影数据 (angles × rows × cols)
    forward_proj_save = np.transpose(forward_proj, (1, 0, 2))
    forward_proj_save.tofile(proj_bin_path)
    print(f"Projection saved: {proj_bin_path}")

    # ---- 6. FDK 重建 ----
    print("Running FDK reconstruction...")
    recon, vol_id = fdk_reconstruction_astra(forward_proj, proj_geom, vol_geom)
    recon.tofile(recon_bin_path)
    astra.data3d.delete(vol_id)
    print(f"Reconstruction saved: {recon_bin_path}")

    # ---- 7. 可视化 ----
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 上排：三帧投影图
    for col, idx in enumerate([0, 50, 100]):
        axes[0, col].imshow(forward_proj_save[idx], cmap='gray')
        axes[0, col].set_title(f'Projection angle #{idx}')
        axes[0, col].axis('off')

    # 下排：重建三正交切片
    mid = 256
    axes[1, 0].imshow(recon[mid, :, :], cmap='gray')
    axes[1, 0].set_title(f'Axial (Z={mid})')
    axes[1, 0].axis('off')
    axes[1, 1].imshow(recon[:, mid, :], cmap='gray')
    axes[1, 1].set_title(f'Sagittal (Y={mid})')
    axes[1, 1].axis('off')
    axes[1, 2].imshow(recon[:, :, mid], cmap='gray')
    axes[1, 2].set_title(f'Coronal (X={mid})')
    axes[1, 2].axis('off')

    plt.suptitle('recon_astra_v2: 800^2 detector + bilateral + adaptive hard-threshold',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    out_path = r"E:\dsa\recon_astra_v2_output.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Visualization saved: {out_path}")
    print("Done.")


if __name__ == "__main__":
    main()