"""
CT图像重建示例 —— 使用ASTRA Toolbox
====================================
背景知识：
  - CT（计算机断层扫描）通过从多个角度采集X射线投影数据，再用数学算法重建3D图像。
  - 本代码采用锥形束CT（Cone-Beam CT）几何，即X射线从点源出发形成锥形束照射探测器。
  - 重建算法为FDK（Feldkamp-Davis-Kress），是锥形束CT最经典的解析重建方法。
  - ASTRA Toolbox 是一个开源的CT重建库，支持GPU加速（CUDA）。

主要流程：
  1. 从.mat文件读取扫描参数（角度、源到探测器距离等）
  2. 读取3D体数据（phantom或真实CT体素数据）
  3. 调用正投影（Forward Projection）模拟X射线采集过程，得到投影图像（sinogram）
  4. 调用FDK算法对投影数据进行反投影重建，还原3D体数据
"""

import numpy as np
import astra
# import tifffile
import scipy.io as sio
import os
import pydicom
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

def read_dicom_volume(series_dir):
    files = [f for f in os.listdir(series_dir) if not f.startswith('.')]
    slices = []
    for f in files:
        try:
            dcm = pydicom.dcmread(os.path.join(series_dir, f), force=True)
            slices.append(dcm)
        except:
            continue
    slices.sort(key=lambda x: float(x.ImagePositionPatient[2]))
    vol = np.stack([s.pixel_array for s in slices], axis=0).astype(np.float32)
    desc = getattr(slices[0], 'SeriesDescription', '?')
    return vol


def setup_astra_geometry_vector(angles, offsetu, offsetv, DSD, DSO,
                                det_rows=800, det_cols=800, du=0.3726, dv=0.3726):
    """
    构建ASTRA锥形束CT的向量几何（Vector Geometry）。

    【为什么用向量几何？】
    标准几何假设每个角度的几何参数完全一致，但真实CT设备存在：
      - 每帧的源到探测器距离（DSD）可能不同（如心跳引起的运动）
      - 探测器中心偏移（offsetu, offsetv）
    向量几何允许每个投影角度独立指定完整的几何参数，更灵活准确。

    【锥形束CT几何说明】
    坐标系：右手坐标系，旋转在XY平面内进行，Z轴为探测器竖直方向。

      X射线源 ──→ 旋转中心（等中心）──→ 探测器中心
      |←── DSO ──→|←──── ODD ────→|
      |←────────── DSD ────────────→|

      DSO: 源到旋转中心的距离（Source to Object Distance）
      DSD: 源到探测器中心的距离（Source to Detector Distance）
      ODD = DSD - DSO: 旋转中心到探测器的距离

    参数：
      angles  : 每个投影角度值（弧度），shape=(num_angles,)
      offsetu : 探测器水平中心偏移量（mm），shape=(num_angles,)
      offsetv : 探测器竖直中心偏移量（mm），shape=(num_angles,)
      DSD     : 每帧源到探测器距离（mm），shape=(num_angles,)
      DSO     : 每帧源到旋转中心距离（mm），shape=(num_angles,)
      det_rows: 探测器行数（Z方向像素数）
      det_cols: 探测器列数（水平像素数）
      du      : 探测器水平像素尺寸（mm）
      dv      : 探测器竖直像素尺寸（mm）

    返回：
      proj_geom: ASTRA投影几何对象
      vol_geom : ASTRA体积几何对象
    """
    num_angles = len(angles)

    # vectors数组：每行描述一个投影角度的完整几何，共12个分量
    # 格式: [源位置(3), 探测器中心位置(3), 探测器列方向单位向量*像素宽(3), 探测器行方向单位向量*像素高(3)]
    vectors = np.zeros((num_angles, 12))

    for i, angle in enumerate(angles):
        # ========== 正确的几何 ==========

        # --- 1. 源的世界坐标（X射线球管位置）---
        # 源在XY平面以半径DSO绕Z轴旋转：
        #   x =  sin(angle) * DSO
        #   y = -cos(angle) * DSO
        # （约定angle=0时源在Y轴负方向，即正面朝向旋转中心）
        vectors[i, 0] = np.sin(angles[i]) * DSO[i]  # 源 x 坐标
        vectors[i, 1] = -np.cos(angles[i]) * DSO[i]  # 源 y 坐标
        vectors[i, 2] = 0  # 源 z 坐标（始终在XY平面）

        # --- 2. 探测器中心的世界坐标 ---
        # 探测器在源的对侧，距旋转中心 ODD = DSD - DSO，
        # 同时叠加每帧的横向偏移 offsetu（水平）和 offsetv（竖直）。
        vectors[i, 3] = -np.sin(angles[i]) * (DSD[i] - DSO[i]) + offsetu[i]  # 探测器中心 x
        vectors[i, 4] = np.cos(angles[i]) * (DSD[i] - DSO[i]) + offsetv[i]  # 探测器中心 y
        vectors[i, 5] = 0  # 探测器中心 z

        # --- 3. 探测器列方向向量（从像素(0,0)指向(0,1)，即水平方向） ---
        # 探测器平面与X射线束垂直，水平方向沿旋转切线方向（与源-旋转中心连线垂直）：
        #   u方向 = (cos(angle), sin(angle), 0) * du
        vectors[i, 6] = np.cos(angles[i]) * du  # u方向 x 分量
        vectors[i, 7] = np.sin(angles[i]) * du  # u方向 y 分量
        vectors[i, 8] = 0  # u方向 z 分量（始终水平）

        # --- 4. 探测器行方向向量（从像素(0,0)指向(1,0)，即竖直方向） ---
        # 探测器竖直方向始终沿Z轴（与旋转轴平行）
        vectors[i, 9] = 0  # v方向 x 分量
        vectors[i, 10] = 0  # v方向 y 分量
        vectors[i, 11] = dv  # v方向 z 分量 = 像素高度

    # 用向量数组创建锥形束投影几何（'cone_vec'表示向量形式的锥形束）
    proj_geom = astra.create_proj_geom('cone_vec', det_rows, det_cols, vectors)

    # 创建重建体积的几何描述
    # vol_shape: (Z切片数, Y行数, X列数)，此处为512³的立方体
    vol_shape = (512, 512, 512)
    voxel_size = 0.3726  # 每个体素的物理尺寸（mm）
    # create_vol_geom 参数：(nZ, nY, nX, xmin, xmax, ymin, ymax, zmin, zmax)
    # 物理坐标范围 = [-N/2 * voxel_size, N/2 * voxel_size]，使体积中心在原点
    vol_geom = astra.create_vol_geom(
        vol_shape[0], vol_shape[1], vol_shape[2],
        -vol_shape[0] / 2 * voxel_size, vol_shape[0] / 2 * voxel_size,
        -vol_shape[1] / 2 * voxel_size, vol_shape[1] / 2 * voxel_size,
        -vol_shape[2] / 2 * voxel_size, vol_shape[2] / 2 * voxel_size
    )

    return proj_geom, vol_geom


def forward_project_astra(volume, vol_geom, proj_geom):
    """
    正投影（Forward Projection）：将3D体数据模拟为X射线投影图像。

    【物理意义】
    正投影模拟X射线穿过物体的过程：
      投影值 p(u,v,θ) = ∫ f(x,y,z) ds
    即沿每条从源到探测器像素的射线，对体素值进行线积分。
    结果称为 sinogram（正弦图），因为点源的轨迹在投影图中呈正弦曲线。

    【ASTRA数据管理】
    ASTRA使用"数据对象ID"管理GPU内存：
      data3d.create('-vol',  geom, data) → 在GPU上分配体数据，返回整数ID
      data3d.create('-sino', geom, data) → 在GPU上分配投影数据，返回整数ID
    操作完成后必须手动 delete，避免GPU显存泄漏。

    参数：
      volume   : 3D体素数组，shape=(nZ, nY, nX)，dtype=float32
      vol_geom : 体积几何（由 setup_astra_geometry_vector 返回）
      proj_geom: 投影几何（由 setup_astra_geometry_vector 返回）

    返回：
      forward_proj: 正投影结果，shape=(det_rows, num_angles, det_cols)
    """
    # 将体数据上传到GPU，返回句柄ID
    vol_id = astra.data3d.create('-vol', vol_geom, volume)
    # 在GPU上分配投影数据空间，初始值为0（将被正投影结果覆盖）
    proj_id = astra.data3d.create('-sino', proj_geom, 0)

    # 配置正投影算法（GPU版本：FP3D_CUDA）
    cfg = astra.astra_dict('FP3D_CUDA')
    cfg['VolumeDataId'] = vol_id  # 输入：体数据
    cfg['ProjectionDataId'] = proj_id  # 输出：投影数据

    # 创建算法并执行
    alg_id = astra.algorithm.create(cfg)
    astra.algorithm.run(alg_id)

    # 从GPU取回投影数据，ASTRA格式：(det_rows, num_angles, det_cols)
    forward_proj = astra.data3d.get(proj_id)

    # 释放GPU资源，防止显存泄漏
    astra.algorithm.delete(alg_id)
    astra.data3d.delete(vol_id)
    astra.data3d.delete(proj_id)

    return forward_proj


def fdk_reconstruction_astra(projections_astra, proj_geom, vol_geom):
    """
    FDK重建（Feldkamp-Davis-Kress Algorithm）：从投影数据重建3D体数据。

    【FDK算法原理】
    FDK是锥形束CT最常用的解析重建算法，分三步：
      1. 加权（Weighting）：对每个投影像素按几何权重加权，补偿锥角引入的误差
      2. 滤波（Filtering）：沿探测器列方向做卷积滤波（此处用Ram-Lak滤波器）
         Ram-Lak滤波器 = |ω|（频域斜坡函数），增强高频细节、去除低频模糊
      3. 反投影（Backprojection）：将滤波后的投影数据沿各射线"涂抹"回体素空间
         每个体素累加所有角度对应的投影贡献

    【注意】FDK是圆形轨道的近似算法，对大锥角场景存在锥束伪影。

    参数：
      projections_astra: 投影数据，shape=(det_rows, num_angles, det_cols)，dtype=float32
      proj_geom        : 投影几何对象
      vol_geom         : 体积几何对象

    返回：
      reconstruction: 重建后的3D体数组，shape=(nZ, nY, nX)
      vol_id        : ASTRA体数据GPU句柄（调用者负责释放，或继续使用后再释放）
    """
    # 将投影数据上传到GPU
    proj_id = astra.data3d.create('-sino', proj_geom, projections_astra)
    # 分配重建体积的GPU内存（不传初始值，默认为0）
    vol_id = astra.data3d.create('-vol', vol_geom)

    # 配置FDK重建算法（GPU版本）
    cfg = astra.astra_dict('FDK_CUDA')
    cfg['ProjectionDataId'] = proj_id  # 输入：投影数据
    cfg['ReconstructionDataId'] = vol_id  # 输出：重建体数据
    cfg['FilterType'] = 'ram-lak'  # 滤波器类型：Ram-Lak（斜坡滤波器）

    # 执行重建
    alg_id = astra.algorithm.create(cfg)
    astra.algorithm.run(alg_id)

    # 从GPU取回重建结果
    reconstruction = astra.data3d.get(vol_id)

    # 释放算法和投影数据的GPU资源
    # 注意：vol_id 未在此处释放，由调用者决定何时释放
    astra.algorithm.delete(alg_id)
    astra.data3d.delete(proj_id)

    return reconstruction, vol_id


def main():
    """
    主函数：完整演示"正投影 → FDK重建"的流程。

    数据说明：
      DSA2_imgdata.bin  : 原始3D体数据（512³，float32），可理解为CT衰减系数图
      DSA2_params.mat   : 扫描参数（角度、DSD、DSO、探测器偏移等）
      DSA3_proj1.bin    : 正投影结果（用于验证或后续处理）
      DSA3_fdk.bin      : FDK重建结果
    """

    data_path = r"C:\Users\伏泓宇\PycharmProjects\PythonProject1\DSA2_imgdata.bin"  # 待投影体模路径
    mat_path = r"C:\Users\伏泓宇\PycharmProjects\PythonProject1\DSA2_params.mat"  # 正投影参数路径
    recon_bin_path = r"C:\Users\伏泓宇\PycharmProjects\PythonProject1\output\DSA3_fdk.bin"  # 重建图像保存路径
    proj_bin_path = r"C:\Users\伏泓宇\PycharmProjects\PythonProject1\output\DSA3_proj1.bin"  # 正投影数据保存路径
    dicom_path = r"C:\Users\伏泓宇\PycharmProjects\PythonProject1\DongLei\2\1.2.156.14702.2.19.840.18015014515455173.98.20231024115927282.2"

    # ---- 1. 读取扫描参数 ----
    mat_data = sio.loadmat(mat_path)  # mat文件路径
    num_angles = 152  # 投影角度数（即采集了多少帧投影）

    # 从.mat文件中提取各参数，flatten()将矩阵转为1D数组
    angles = mat_data['fangle'].flatten()  # 各角度值（弧度）
    offsetu = mat_data['offset_u'].flatten()  # 探测器水平偏移（mm）
    offsetv = mat_data['offset_v'].flatten()  # 探测器竖直偏移（mm）
    DSD = mat_data['DSD1'].flatten()  # 源到探测器距离（mm）
    DSO = mat_data['DSO1'].flatten()  # 源到旋转中心距离（mm）

    # ---- 2. 读取3D体数据 ----
    # fromfile读取二进制文件，reshape为512×512×512的三维数组
    data = read_dicom_volume(dicom_path)  # 读取dicom数据
    data = data.reshape(512, 512, 512)  # shape: (nZ, nY, nX)

    print("开始进行 3D 物理域预处理...")

    # 1. 轻度高斯平滑 (去除极高频散粒噪声，sigma调小一点保护细血管)
    vol_smooth = gaussian_filter(data, sigma=(1, 1, 1))

    # 2. 三维反锐化掩膜
    def unsharp_mask_3d(img, sigma=1, amount=1.5):
        blurred = gaussian_filter(img, sigma=sigma)
        return img + amount * (img - blurred)

    vol_sharp = unsharp_mask_3d(vol_smooth, sigma=1, amount=1.5)

    # 3. 严格的背景切除 (物理隔离)
    # 血管（造影剂）的 CT 值远高于普通组织。我们直接切掉前 90% 的低密度区域。
    # 这样既能保证背景全黑，又能留下更多小血管。
    bg_threshold = np.percentile(vol_sharp, 90)
    data_optimized = np.where(vol_sharp > bg_threshold, vol_sharp, 0.0)

    print("3D 预处理完成，准备进行 ASTRA 正投影...")
    proj_geom, vol_geom = setup_astra_geometry_vector(angles, offsetu, offsetv, DSD, DSO)
    # 构建ASTRA几何并进行正投影
    vol_id = astra.data3d.create('-vol', vol_geom, data_optimized)
    proj_id = astra.data3d.create('-sino', proj_geom, 0)
    cfg = astra.astra_dict('FP3D_CUDA')
    cfg['VolumeDataId'] = vol_id
    cfg['ProjectionDataId'] = proj_id
    alg_id = astra.algorithm.create(cfg)
    astra.algorithm.run(alg_id)

    # 取回正投影结果，shape = (det_rows, num_angles, det_cols)
    forward_proj = astra.data3d.get(proj_id)

    # 释放GPU内存
    astra.algorithm.delete(alg_id)
    astra.data3d.delete(vol_id)
    astra.data3d.delete(proj_id)

    print(forward_proj.shape)  # 预期输出：(489, 152, 489)

    # ---- 5. 保存正投影数据 ----
    # ASTRA格式 (det_rows, angles, det_cols) → 转置为 (angles, det_rows, det_cols)
    # 方便后续按角度索引读取每帧投影图
    forward_proj2 = np.transpose(forward_proj, (1, 0, 2))
    forward_proj2.tofile(proj_bin_path)

    # ---- 6. FDK重建并保存结果 ----
    recon, vol_id = fdk_reconstruction_astra(forward_proj, proj_geom, vol_geom)
    recon.tofile(recon_bin_path)  # 重建体数据保存为二进制文件（float32，512³）
    # ------------------------------------------------------
    # 投影bin文件路径
    bin_file = proj_bin_path
    show_index = 50
    # ------------------------------------------------------

    # 1. 读取二进制投影数据
    # 形状：152个角度 × 489行 × 489列
    proj_data = np.fromfile(bin_file, dtype=np.float32).reshape(152, 800, 800)

    # 2. 显示选中的投影图
    from skimage import exposure
    from skimage.filters import frangi

    # 抽取第 50 张
    img_2d = proj_data[show_index]


    img_2d_norm = (img_2d - np.min(img_2d)) / (np.max(img_2d) - np.min(img_2d))

    # 2. 柔和版 CLAHE
    # 把 clip_limit 从 0.03 降到 0.01，只做极轻微的对比度拉升，防止毛细血管爆炸
    img_clahe_mild = exposure.equalize_adapthist(img_2d_norm, clip_limit=0.01)

    # 3. Frangi 血管增强滤波
    # ======================================================
    # 2. 显示选中的投影图 (剔除假血管的纯净版)
    from skimage import exposure
    from skimage.filters import frangi

    # 抽取第 50 张
    img_2d = proj_data[show_index]

    # 1. 基础归一化到 0-1
    img_2d_norm = (img_2d - np.min(img_2d)) / (np.max(img_2d) - np.min(img_2d))

    # 2. 柔和版 CLAHE
    img_clahe_mild = exposure.equalize_adapthist(img_2d_norm, clip_limit=0.01)

    # 3. Frangi 血管增强滤波
    # 【优化 1】将 sigmas 从 range(1, 5) 改为 range(2, 6) 或 (2, 5)
    # sigma=1 对单像素级别的噪声太敏感，直接去掉，只捕捉稍微粗一点的真实血管
    print("正在提取大血管特征，过滤底层伪影...")
    img_frangi = frangi(img_clahe_mild, sigmas=range(2, 5, 1), black_ridges=False)

    # 归一化 Frangi 输出 (此时它代表 0~1 的血管概率得分)
    img_frangi_norm = (img_frangi - np.min(img_frangi)) / (np.max(img_frangi) - np.min(img_frangi))

    # 【优化 2】硬阈值概率截断 (消除假血管的核心)
    # 取概率图的前 90% 以下作为背景切除 (具体数值可根据实际画面在 80~95 之间微调)
    confidence_threshold = np.percentile(img_frangi_norm, 85)
    img_frangi_clean = np.where(img_frangi_norm > confidence_threshold, img_frangi_norm, 0.0)

    # ---- 绘图对比 ----
    plt.figure(figsize=(15,  8))

    plt.subplot(1, 3, 1)
    plt.imshow(img_2d_norm, cmap='gray')
    plt.title("1. Original")
    plt.axis('off')

    plt.subplot(1, 3, 2)
    # 对比上一版，展示清理掉假血管后的效果
    plt.imshow(img_frangi_clean ** 0.5, cmap='gray')
    plt.title("2. Frangi Cleaned (No Fake Vessels)")
    plt.axis('off')

    plt.subplot(1, 3, 3)
    # 【进阶技巧】特征融合：将纯净的血管骨架(概率)乘以原图
    # 这样既有真实的灰度分布，又只有主干血管，极其适合 DL 识别重叠！
    img_dl_fusion = img_2d_norm * (img_frangi_clean > 0)
    plt.imshow(img_dl_fusion, cmap='gray')
    plt.title("3. DL Input (Fusion Mask)")
    plt.axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
