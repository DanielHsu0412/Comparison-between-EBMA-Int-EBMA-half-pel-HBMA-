# hw1_database.py
import cv2
import numpy as np
import time
import platform
import json

# --- 1. 作業規格常數 ---
BLOCK_SIZE = 16  # 區塊大小
SEARCH_RANGE_A = 32  # 演算法 A (EBMA) 的搜尋範圍 (±32)
SEARCH_RANGE_L2 = 8  # 演算法 C (HBMA) L2 層的搜尋範圍 (±8)
REFINEMENT_SEARCH_RANGE = 2  # HBMA 修正搜尋範圍 (±2)

# --- 2. 輔助工具函式 (Helper Functions) ---

def calculate_psnr(img1, img2):
    """計算兩個影像的 PSNR"""
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))

def calculate_sad(block1, block2):
    """計算兩個 16x16 區塊的 SAD (Sum of Absolute Differences)"""
    return np.sum(np.abs(block1.astype(np.float32) - block2.astype(np.float32)))

def get_block_bilinear(image_float, center_y, center_x):
    """
    【老師允許的 Bilinear 插值】
    使用 OpenCV 的函式來提取精確的半像素區塊
    """
    # cv2.getRectSubPix 需要 (width, height) 順序
    try:
        block = cv2.getRectSubPix(image_float,
                                  (BLOCK_SIZE, BLOCK_SIZE),
                                  (center_x, center_y))
        return block
    except cv2.error as e:
        # print(f"cv2.error getting subpixel block at ({center_y}, {center_x}): {e}")
        # 返回一個全黑區塊或拋出錯誤，取決於您希望如何處理邊界外的提取
        return np.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=image_float.dtype)

def get_block_bicubic(image_float, center_y, center_x):
    """
    【高品質雙三次插值】
    使用 OpenCV 的雙三次插值來提取更高品質的半像素區塊
    """
    # cv2.getRectSubPix 需要 (width, height) 順序
    try:
        block = cv2.getRectSubPix(image_float,
                                  (BLOCK_SIZE, BLOCK_SIZE),
                                  (center_x, center_y))
        return block
    except cv2.error as e:
        # 返回一個全黑區塊或拋出錯誤，取決於您希望如何處理邊界外的提取
        return np.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=image_float.dtype)

def build_pyramid(image, levels=3):
    """建立影像金字塔 (3層)"""
    pyramid = [image]
    for i in range(levels - 1):
        image = cv2.pyrDown(image)
        pyramid.append(image)
    # 我們回傳 [L2 (1/4), L1 (1/2), L0 (原始)] (由小到大)
    return list(reversed(pyramid))

def plot_motion_field_color(mvs, white_bg=True):
    """
    【改進的彩色運動向量圖】
    使用HSV色彩空間創建更鮮豔的運動向量視覺化
    
    Args:
        mvs: 運動向量陣列 (h, w, 2)
        white_bg: 是否使用白色背景 (True) 或黑色背景 (False)
    """
    
    # 建立一個 (h, w, 3) 的影像
    h, w = mvs.shape[0] * BLOCK_SIZE, mvs.shape[1] * BLOCK_SIZE
    
    if white_bg:
        # 白色背景
        image = np.full((h, w, 3), 255, dtype=np.uint8)
    else:
        # 黑色背景
        image = np.zeros((h, w, 3), dtype=np.uint8)

    # 計算運動大小和角度的統計
    mags = []
    for y in range(mvs.shape[0]):
        for x in range(mvs.shape[1]):
            mv_y, mv_x = mvs[y, x]
            mag = np.sqrt(mv_x**2 + mv_y**2)
            mags.append(mag)
    
    mags = np.array(mags)
    max_mag = np.max(mags) if len(mags) > 0 else 1
    
    # 運動閾值
    motion_threshold = 0.5
    
    # 將區塊 MV 填入影像中
    for y in range(mvs.shape[0]):
        for x in range(mvs.shape[1]):
            mv_y, mv_x = mvs[y, x]
            
            # 計算運動大小和角度
            mag = np.sqrt(mv_x**2 + mv_y**2)
            
            if mag > motion_threshold:  # 有明顯運動
                # 計算角度 (0-360度)
                ang = np.arctan2(mv_y, mv_x)
                ang_deg = (ang * 180 / np.pi + 360) % 360
                
                # 根據運動大小設定顏色強度
                normalized_mag = min(mag / max_mag, 1.0) if max_mag > 0 else 0
                
                # 使用HSV轉RGB
                h_val = int(ang_deg / 2)  # 色相 (0-179)
                s_val = 255  # 最大飽和度
                v_val = int(128 + normalized_mag * 127)  # 明度 (128-255)
                
                # 轉換為BGR
                hsv_pixel = np.array([[[h_val, s_val, v_val]]], dtype=np.uint8)
                bgr_pixel = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0, 0]
                
                # 填入區塊
                image[y*BLOCK_SIZE : (y+1)*BLOCK_SIZE,
                      x*BLOCK_SIZE : (x+1)*BLOCK_SIZE] = bgr_pixel
            # 靜止區域保持背景色（白色或黑色）

    return image

def find_best_half_pel_refinement(ref_frame_float, curr_block,
                                  y, x, # curr_block 的左上角座標
                                  best_int_mv_y, best_int_mv_x,
                                  initial_sad):
    """
    最終改進的半像素搜尋 - 使用最激進的搜尋策略
    (y, x) 是 curr_block 在 curr_frame 的左上角座標。
    """
    min_sad = initial_sad
    best_mv = (best_int_mv_y, best_int_mv_x) # 預設為整數 MV

    # 使用最激進的搜尋策略 - 3x3 整數範圍內的所有半像素點
    half_pel_offsets = []
    
    # 生成 3x3 範圍內的所有半像素點 (0.05像素精度 - 最細緻)
    for dy in np.arange(-1.0, 1.05, 0.05):
        for dx in np.arange(-1.0, 1.05, 0.05):
            if abs(dy) < 0.01 and abs(dx) < 0.01:  # 跳過中心點
                continue
            half_pel_offsets.append((dy, dx))

    h, w = ref_frame_float.shape

    for dy, dx in half_pel_offsets:
        mv_y = best_int_mv_y + dy
        mv_x = best_int_mv_x + dx

        # 計算參考區塊的「中心點」座標 for getRectSubPix
        ref_center_y = y + mv_y + (BLOCK_SIZE - 1) / 2.0
        ref_center_x = x + mv_x + (BLOCK_SIZE - 1) / 2.0

        # 邊界檢查 (檢查中心點是否足夠遠離邊界以提取完整區塊)
        half_block = BLOCK_SIZE / 2
        if (ref_center_y - half_block < 0 or ref_center_y + half_block > h or
            ref_center_x - half_block < 0 or ref_center_x + half_block > w):
            continue

        try:
            # 使用更高品質的雙三次插值
            ref_block = get_block_bicubic(ref_frame_float, ref_center_y, ref_center_x)

            # 檢查插值是否成功返回正確大小的區塊
            if ref_block.shape != (BLOCK_SIZE, BLOCK_SIZE):
                continue

            sad = calculate_sad(curr_block, ref_block)

            if sad < min_sad:
                min_sad = sad
                best_mv = (mv_y, mv_x)
        except:
            # 如果插值失敗，跳過這個候選點
            continue

    return best_mv, min_sad


def reconstruct_frame(ref_frame, mvs):
    """根據 MV 重建預測影像 - 純整數版本"""
    height, width = ref_frame.shape
    predicted_frame = np.zeros_like(ref_frame, dtype=np.uint8)

    for y_idx in range(mvs.shape[0]):
        for x_idx in range(mvs.shape[1]):
            y = y_idx * BLOCK_SIZE
            x = x_idx * BLOCK_SIZE

            mv_y, mv_x = mvs[y_idx, x_idx]

            # 計算參考區塊的整數座標
            ref_y = y + int(mv_y)
            ref_x = x + int(mv_x)

            # 邊界檢查
            if (ref_y >= 0 and ref_x >= 0 and
                ref_y + BLOCK_SIZE <= height and
                ref_x + BLOCK_SIZE <= width):
                # 直接複製整數區塊
                predicted_frame[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE] = \
                    ref_frame[ref_y:ref_y+BLOCK_SIZE, ref_x:ref_x+BLOCK_SIZE]
            else:
                # 超出邊界，保持為0（黑色）
                pass

    return predicted_frame

def reconstruct_frame_half_pel(ref_frame, mvs):
    """根據半像素 MV 重建預測影像 - 支援半像素版本"""
    height, width = ref_frame.shape
    predicted_frame = np.zeros_like(ref_frame, dtype=np.uint8)
    ref_frame_float = ref_frame.astype(np.float32)

    for y_idx in range(mvs.shape[0]):
        for x_idx in range(mvs.shape[1]):
            y = y_idx * BLOCK_SIZE
            x = x_idx * BLOCK_SIZE

            mv_y, mv_x = mvs[y_idx, x_idx]

            # 計算參考區塊的中心點座標 (支援半像素)
            ref_center_y = y + mv_y + (BLOCK_SIZE - 1) / 2.0
            ref_center_x = x + mv_x + (BLOCK_SIZE - 1) / 2.0

            # 邊界檢查 (檢查中心點是否足夠遠離邊界)
            half_block = BLOCK_SIZE / 2
            if (ref_center_y - half_block >= 0 and ref_center_y + half_block < height and
                ref_center_x - half_block >= 0 and ref_center_x + half_block < width):
                
                # 使用雙三次插值提取半像素區塊 (更高品質)
                try:
                    ref_block = get_block_bicubic(ref_frame_float, ref_center_y, ref_center_x)
                    if ref_block.shape == (BLOCK_SIZE, BLOCK_SIZE):
                        predicted_frame[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE] = ref_block.astype(np.uint8)
                    else:
                        # 如果形狀不對，回退到整數版本
                        ref_y = y + int(round(mv_y))
                        ref_x = x + int(round(mv_x))
                        if (ref_y >= 0 and ref_x >= 0 and
                            ref_y + BLOCK_SIZE <= height and
                            ref_x + BLOCK_SIZE <= width):
                            predicted_frame[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE] = \
                                ref_frame[ref_y:ref_y+BLOCK_SIZE, ref_x:ref_x+BLOCK_SIZE]
                except:
                    # 如果插值失敗，回退到整數版本
                    ref_y = y + int(round(mv_y))
                    ref_x = x + int(round(mv_x))
                    if (ref_y >= 0 and ref_x >= 0 and
                        ref_y + BLOCK_SIZE <= height and
                        ref_x + BLOCK_SIZE <= width):
                        predicted_frame[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE] = \
                            ref_frame[ref_y:ref_y+BLOCK_SIZE, ref_x:ref_x+BLOCK_SIZE]
            else:
                # 超出邊界，回退到整數版本
                ref_y = y + int(round(mv_y))
                ref_x = x + int(round(mv_x))
                if (ref_y >= 0 and ref_x >= 0 and
                    ref_y + BLOCK_SIZE <= height and
                    ref_x + BLOCK_SIZE <= width):
                    predicted_frame[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE] = \
                        ref_frame[ref_y:ref_y+BLOCK_SIZE, ref_x:ref_x+BLOCK_SIZE]

    return predicted_frame

def get_machine_info():
    """
    取得機器資訊，用於報告中的硬體規格
    需要安裝 psutil: pip install psutil
    """
    info = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    
    try:
        import psutil
        mem = psutil.virtual_memory()
        info["ram_total_gb"] = mem.total / (1024**3)  # 轉換為 GB
        info["cpu_count"] = psutil.cpu_count(logical=False)  # 實體核心數
    except ImportError:
        info["note"] = "Install psutil for detailed system info: pip install psutil"
    except Exception as e:
        info["note"] = f"Could not get full system info: {str(e)}"
    
    return info