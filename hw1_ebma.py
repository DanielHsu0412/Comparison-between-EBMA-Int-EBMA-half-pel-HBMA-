# hw1_A_ebma_int.py
import cv2
import numpy as np
import time
from hw1_database import * # 匯入所有輔助函式和常數

def algorithm_A_ebma_int(curr_frame, ref_frame):
    """
    標準的 EBMA (Exhaustive Block Matching Algorithm)
    - 只在原始解析度上執行
    - 只做整數像素搜尋
    - 搜尋範圍: ±32
    - 區塊大小: 16x16
    """
    
    height, width = curr_frame.shape
    num_blocks_y = height // BLOCK_SIZE
    num_blocks_x = width // BLOCK_SIZE

    motion_vectors = np.zeros((num_blocks_y, num_blocks_x, 2)) # 儲存 (dy, dx)

    start_time = time.time()

    # 遍歷 curr_frame 的每一個 16x16 區塊
    for y_idx in range(num_blocks_y):
        for x_idx in range(num_blocks_x):
            y = y_idx * BLOCK_SIZE
            x = x_idx * BLOCK_SIZE
            curr_block = curr_frame[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE]

            min_sad = float('inf')
            best_mv = (0, 0) # 初始化為 (0,0)

            # 標準的 ±32 整數搜尋
            for sy in range(-SEARCH_RANGE_A, SEARCH_RANGE_A + 1):
                for sx in range(-SEARCH_RANGE_A, SEARCH_RANGE_A + 1):
                    ref_y = y + sy
                    ref_x = x + sx

                    # 邊界檢查
                    if (ref_y < 0 or ref_x < 0 or
                        ref_y + BLOCK_SIZE > height or
                        ref_x + BLOCK_SIZE > width):
                        continue

                    # 提取參考區塊
                    ref_block = ref_frame[ref_y:ref_y+BLOCK_SIZE, ref_x:ref_x+BLOCK_SIZE]

                    # 計算 SAD
                    sad = calculate_sad(curr_block, ref_block)

                    # 更新最佳結果
                    if sad < min_sad:
                        min_sad = sad
                        best_mv = (sy, sx)

            motion_vectors[y_idx, x_idx] = best_mv

    processing_time = time.time() - start_time

    # 重建預測影像
    predicted_frame = reconstruct_frame(ref_frame, motion_vectors)

    # 計算 PSNR
    psnr = calculate_psnr(curr_frame, predicted_frame)

    return predicted_frame, motion_vectors, psnr, processing_time

def algorithm_B_ebma_half(curr_frame, ref_frame):
    """演算法 B: 進階版 EBMA (整數 + 半像素)"""
    height, width = curr_frame.shape
    num_blocks_y = height // BLOCK_SIZE
    num_blocks_x = width // BLOCK_SIZE

    motion_vectors = np.zeros((num_blocks_y, num_blocks_x, 2), dtype=np.float32)
    ref_frame_float = ref_frame.astype(np.float32)

    start_time = time.time()

    for y_idx in range(num_blocks_y):
        for x_idx in range(num_blocks_x):
            y = y_idx * BLOCK_SIZE
            x = x_idx * BLOCK_SIZE
            curr_block = curr_frame[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE]

            min_sad_int = float('inf')
            best_mv_int = (0, 0) # (dy, dx)

            # 第一階段：整數搜尋 (與演算法 A 相同)
            for sy in range(-SEARCH_RANGE_A, SEARCH_RANGE_A + 1):
                for sx in range(-SEARCH_RANGE_A, SEARCH_RANGE_A + 1):
                    ref_y = y + sy
                    ref_x = x + sx

                    # 邊界檢查
                    if (ref_y < 0 or ref_x < 0 or
                        ref_y + BLOCK_SIZE > height or
                        ref_x + BLOCK_SIZE > width):
                        continue

                    ref_block = ref_frame[ref_y:ref_y+BLOCK_SIZE, ref_x:ref_x+BLOCK_SIZE]
                    sad = calculate_sad(curr_block, ref_block)

                    if sad < min_sad_int:
                        min_sad_int = sad
                        best_mv_int = (sy, sx)

            # 第二階段：半像素修正
            best_mv_half, min_sad_half = find_best_half_pel_refinement(
                ref_frame_float,
                curr_block,
                y, x, # 目前區塊的左上角座標
                best_mv_int[0], best_mv_int[1], # 最佳整數 MV (dy, dx)
                min_sad_int # 整數搜尋找到的最小 SAD
            )

            motion_vectors[y_idx, x_idx] = best_mv_half

    processing_time = time.time() - start_time

    # 重建預測影像 (使用半像素重建函式)
    predicted_frame = reconstruct_frame_half_pel(ref_frame, motion_vectors)

    # 計算 PSNR
    psnr = calculate_psnr(curr_frame, predicted_frame)

    return predicted_frame, motion_vectors, psnr, processing_time

def algorithm_C_hbma_half(curr_frame, ref_frame):
    """
    演算法 C: 三層式階層式塊匹配演算法 (Hierarchical Block Matching Algorithm) with Half-Pixel Refinement
    
    HBMA 是一種 coarse-to-fine 的運動估計方法，通過多層解析度金字塔來減少計算量：
    
    1. **L2 層 (1/4 解析度)**: 在低解析度上進行完整搜尋 (±8 像素，對應原圖 ±32)
       - 使用較大的搜尋範圍來捕捉粗略的運動模式
       - 計算量相對較小，因為解析度低
    
    2. **L1 層 (1/2 解析度)**: 將 L2 的運動向量放大2倍作為初始估計
       - 在預測位置附近進行小範圍修正 (±2 像素)
       - 不需要重新進行完整搜尋，只需局部 refinement
    
    3. **L0 層 (原始解析度)**: 將 L1 的運動向量放大2倍作為初始估計
       - 先進行小範圍整數修正 (±2 像素)
       - 最後進行半像素精煉，使用雙線性插值在 ±0.5 像素範圍內搜尋
    
    為什麼 HBMA 比 EBMA 快？
    - L2 層的搜尋點數: 17×17 = 289 個候選點
    - L1 和 L0 層的搜尋點數: 5×5 = 25 個候選點 (每層)
    - 總計算量遠小於單層完整搜尋的 65×65 = 4225 個候選點
    
    適用場景：需要平衡速度與精度的即時視訊編碼場景
    """

    start_time = time.time()

    # 1. 建立金字塔 [L2 (1/4), L1 (1/2), L0 (原始)]
    curr_pyramid = build_pyramid(curr_frame)
    ref_pyramid = build_pyramid(ref_frame)

    mvs_L2 = None
    mvs_L1 = None
    mvs_L0 = None

    # --- 2. Level 2 搜尋 (最上層, 1/4 解析度) ---
    curr_L2, ref_L2 = curr_pyramid[0], ref_pyramid[0]
    height_L2, width_L2 = curr_L2.shape
    num_blocks_y_L2 = height_L2 // BLOCK_SIZE
    num_blocks_x_L2 = width_L2 // BLOCK_SIZE
    mvs_L2 = np.zeros((num_blocks_y_L2, num_blocks_x_L2, 2))

    for y_idx in range(num_blocks_y_L2):
        for x_idx in range(num_blocks_x_L2):
            y, x = y_idx * BLOCK_SIZE, x_idx * BLOCK_SIZE
            # 邊界處理: 如果區塊超出範圍，則跳過
            if y + BLOCK_SIZE > height_L2 or x + BLOCK_SIZE > width_L2:
                continue
            curr_block = curr_L2[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE]

            min_sad = float('inf')
            best_mv = (0, 0) # (dy, dx)

            # 在 L2 影像上執行 ±8 的整數搜尋
            for sy in range(-SEARCH_RANGE_L2, SEARCH_RANGE_L2 + 1):
                 for sx in range(-SEARCH_RANGE_L2, SEARCH_RANGE_L2 + 1):
                    ref_y = y + sy
                    ref_x = x + sx
                    # 邊界檢查
                    if (ref_y < 0 or ref_x < 0 or
                        ref_y + BLOCK_SIZE > height_L2 or
                        ref_x + BLOCK_SIZE > width_L2):
                        continue
                    ref_block = ref_L2[ref_y:ref_y+BLOCK_SIZE, ref_x:ref_x+BLOCK_SIZE]
                    sad = calculate_sad(curr_block, ref_block)
                    if sad < min_sad:
                        min_sad = sad
                        best_mv = (sy, sx)

            mvs_L2[y_idx, x_idx] = best_mv

    # --- 3. Level 1 搜尋 (中間層, 1/2 解析度) ---
    curr_L1, ref_L1 = curr_pyramid[1], ref_pyramid[1]
    height_L1, width_L1 = curr_L1.shape
    num_blocks_y_L1 = height_L1 // BLOCK_SIZE
    num_blocks_x_L1 = width_L1 // BLOCK_SIZE
    mvs_L1 = np.zeros((num_blocks_y_L1, num_blocks_x_L1, 2))

    for y_idx in range(num_blocks_y_L1):
        for x_idx in range(num_blocks_x_L1):
            y, x = y_idx * BLOCK_SIZE, x_idx * BLOCK_SIZE
            if y + BLOCK_SIZE > height_L1 or x + BLOCK_SIZE > width_L1:
                continue
            curr_block = curr_L1[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE]

            # 將 L2 的 MV 放大兩倍, 作為預測中心
            l2_y_idx = min(y_idx // 2, mvs_L2.shape[0] - 1)
            l2_x_idx = min(x_idx // 2, mvs_L2.shape[1] - 1)
            pred_mv_y, pred_mv_x = mvs_L2[l2_y_idx, l2_x_idx] * 2

            min_sad = float('inf')
            best_mv = (pred_mv_y, pred_mv_x) # 預設為預測 MV

            # 在 L1 上, 以 pred_mv 為中心, 進行小範圍修正整數搜尋
            for sy in range(-REFINEMENT_SEARCH_RANGE, REFINEMENT_SEARCH_RANGE + 1):
                for sx in range(-REFINEMENT_SEARCH_RANGE, REFINEMENT_SEARCH_RANGE + 1):
                    current_mv_y = pred_mv_y + sy
                    current_mv_x = pred_mv_x + sx
                    ref_y = int(round(y + current_mv_y)) # 四捨五入取整數座標
                    ref_x = int(round(x + current_mv_x))

                    # 邊界檢查
                    if (ref_y < 0 or ref_x < 0 or
                        ref_y + BLOCK_SIZE > height_L1 or
                        ref_x + BLOCK_SIZE > width_L1):
                        continue

                    ref_block = ref_L1[ref_y:ref_y+BLOCK_SIZE, ref_x:ref_x+BLOCK_SIZE]
                    sad = calculate_sad(curr_block, ref_block)

                    if sad < min_sad:
                        min_sad = sad
                        best_mv = (current_mv_y, current_mv_x) # 儲存實際的 MV (可能是 float)

            mvs_L1[y_idx, x_idx] = best_mv

    # --- 4. Level 0 搜尋 (原始層) ---
    curr_L0, ref_L0 = curr_pyramid[2], ref_pyramid[2]
    height_L0, width_L0 = curr_L0.shape
    num_blocks_y_L0 = height_L0 // BLOCK_SIZE
    num_blocks_x_L0 = width_L0 // BLOCK_SIZE
    mvs_L0 = np.zeros((num_blocks_y_L0, num_blocks_x_L0, 2), dtype=np.float32) # 使用 float
    ref_L0_float = ref_L0.astype(np.float32)

    for y_idx in range(num_blocks_y_L0):
        for x_idx in range(num_blocks_x_L0):
            y, x = y_idx * BLOCK_SIZE, x_idx * BLOCK_SIZE
            if y + BLOCK_SIZE > height_L0 or x + BLOCK_SIZE > width_L0:
                continue
            curr_block = curr_L0[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE]

            # 將 L1 的 MV 放大兩倍, 作為預測中心
            l1_y_idx = min(y_idx // 2, mvs_L1.shape[0] - 1)
            l1_x_idx = min(x_idx // 2, mvs_L1.shape[1] - 1)
            pred_mv_y, pred_mv_x = mvs_L1[l1_y_idx, l1_x_idx] * 2

            min_sad_int = float('inf')
            best_mv_int = (pred_mv_y, pred_mv_x) # 預設為預測 MV

            # 在 L0 上, 進行小範圍修正整數搜尋
            for sy in range(-REFINEMENT_SEARCH_RANGE, REFINEMENT_SEARCH_RANGE + 1):
                 for sx in range(-REFINEMENT_SEARCH_RANGE, REFINEMENT_SEARCH_RANGE + 1):
                    current_mv_y = pred_mv_y + sy
                    current_mv_x = pred_mv_x + sx
                    ref_y = int(round(y + current_mv_y))
                    ref_x = int(round(x + current_mv_x))

                    # 邊界檢查
                    if (ref_y < 0 or ref_x < 0 or
                        ref_y + BLOCK_SIZE > height_L0 or
                        ref_x + BLOCK_SIZE > width_L0):
                        continue

                    ref_block = ref_L0[ref_y:ref_y+BLOCK_SIZE, ref_x:ref_x+BLOCK_SIZE]
                    sad = calculate_sad(curr_block, ref_block)

                    if sad < min_sad_int:
                         min_sad_int = sad
                         best_mv_int = (current_mv_y, current_mv_x)

            # 執行最終的半像素修正
            # 重要：先將 best_mv_int 四捨五入成整數，作為 half-pel refinement 的基準點
            rounded_mv_y = int(round(best_mv_int[0]))
            rounded_mv_x = int(round(best_mv_int[1]))
            
            # 重新計算這個 rounded MV 的 SAD（作為半像素修正的 baseline）
            ref_y_rounded = y + rounded_mv_y
            ref_x_rounded = x + rounded_mv_x
            if (ref_y_rounded < 0 or ref_x_rounded < 0 or
                ref_y_rounded + BLOCK_SIZE > height_L0 or
                ref_x_rounded + BLOCK_SIZE > width_L0):
                rounded_sad = float('inf')
            else:
                ref_block_rounded = ref_L0[ref_y_rounded:ref_y_rounded+BLOCK_SIZE, 
                                            ref_x_rounded:ref_x_rounded+BLOCK_SIZE]
                rounded_sad = calculate_sad(curr_block, ref_block_rounded)
            
            # 傳入 rounded MV 作為 half-pel refinement 的起點
            best_mv_half, min_sad_half = find_best_half_pel_refinement(
                ref_L0_float,
                curr_block,
                y, x,
                rounded_mv_y, rounded_mv_x, # 使用 round 後的整數 MV
                rounded_sad # 對應的 SAD
            )

            mvs_L0[y_idx, x_idx] = best_mv_half

    processing_time = time.time() - start_time

    # 重建預測影像 (使用半像素重建，因為 mvs_L0 包含半像素精度的運動向量)
    predicted_frame = reconstruct_frame_half_pel(ref_L0, mvs_L0)

    # 檢查預測影像與當前影像的差異（用於偵錯）
    diff = np.abs(curr_L0.astype(np.float32) - predicted_frame.astype(np.float32))
    mean_diff = np.mean(diff)
    max_diff = np.max(diff)

    # 計算 PSNR
    psnr = calculate_psnr(curr_L0, predicted_frame)

    return predicted_frame, mvs_L0, psnr, processing_time

# --- 主程式 (Main) ---
def run_experiment_A(video_path):
    """
    主執行函式：執行演算法 A (EBMA Integer)
    
    演算法說明：
    - 方法：Exhaustive Block Matching Algorithm (整數像素)
    - 搜尋策略：每個 16x16 區塊在參考幀中進行 ±32 完整搜尋
    - 優點：精度高、邏輯簡單
    - 缺點：計算量龐大（每個區塊需搜尋 65x65 = 4225 個候選點）
    - 適用場景：測試基準、對速度要求不高的場景
    """
    

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"錯誤: 無法開啟影片 {video_path}")
        return None

    # 讀取連續兩幀 (frame)
    ret1, frame1 = cap.read()
    if not ret1:
        print("錯誤: 無法讀取第一幀")
        cap.release()
        return None
    
    ret2, frame2 = cap.read()
    if not ret2:
        print("錯誤: 無法讀取第二幀 (影片太短)")
        cap.release()
        return None
    
    # 對於 akiyo，嘗試使用更遠的幀對來增加運動
    if "akiyo" in video_path.lower():
        # 檢查前兩幀的差異
        temp_ref = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        temp_curr = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        temp_diff = np.abs(temp_ref.astype(np.float32) - temp_curr.astype(np.float32))
        temp_mean_diff = np.mean(temp_diff)
        
        if temp_mean_diff < 1.0:  # 如果前兩幀差異太小
            # 動態尋找有足夠運動的幀
            best_frame = frame2
            best_diff = temp_mean_diff
            best_frame_idx = 2
            
            for frame_idx in range(2, 50):
                ret, new_frame = cap.read()
                if not ret:
                    break
                
                # 檢查這個幀的差異
                test_curr = cv2.cvtColor(new_frame, cv2.COLOR_BGR2GRAY)
                test_diff = np.abs(temp_ref.astype(np.float32) - test_curr.astype(np.float32))
                test_mean_diff = np.mean(test_diff)
                
                # 如果差異更大，更新最佳選擇
                if test_mean_diff > best_diff:
                    best_diff = test_mean_diff
                    best_frame = new_frame
                    best_frame_idx = frame_idx
                
                # 如果差異已經足夠大，可以停止
                if test_mean_diff > 3.0:
                    break
            
            frame2 = best_frame

    cap.release()

    # 轉換為灰階
    ref_frame = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    curr_frame = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    
    # 保持原始解析度，不做任何調整
    height, width = curr_frame.shape
    
    # --- 執行演算法 A (整數) ---
    pred_A, mvs_A, psnr_A, time_A = algorithm_A_ebma_int(curr_frame, ref_frame)
    
    # --- 執行演算法 B (半像素) ---
    pred_B, mvs_B, psnr_B, time_B = algorithm_B_ebma_half(curr_frame, ref_frame)
    
    # --- 執行演算法 C (HBMA) ---
    pred_C, mvs_C, psnr_C, time_C = algorithm_C_hbma_half(curr_frame, ref_frame)
    
    # 根據影片檔名顯示對應的CIF名稱和設定輸出檔名
    if "akiyo" in video_path.lower():
        video_name = "akiyo.cif"
        base_filename = "akiyo"
    elif "foreman" in video_path.lower():
        video_name = "foreman.cif"
        base_filename = "foreman"
    else:
        video_name = video_path
        base_filename = video_path.replace('\\', '/').split('/')[-1].split('.')[0]
    
    print(f"{video_name}:")
    print(f"  EBMA(Integer): PSNR: {psnr_A:.2f} dB, Processing Time: {time_A:.3f} sec")
    print(f"  EBMA(Half-Pel): PSNR: {psnr_B:.2f} dB, Processing Time: {time_B:.3f} sec")
    print(f"  HBMA: PSNR: {psnr_C:.2f} dB, Processing Time: {time_C:.3f} sec")

    # --- 產生報告用的影像 ---
    
    # 儲存 reference, current
    cv2.imwrite(f"{base_filename}_0_reference.png", ref_frame)
    cv2.imwrite(f"{base_filename}_1_current.png", curr_frame)
    
    # 儲存演算法 A 的結果
    cv2.imwrite(f"{base_filename}_A_2_predicted.png", pred_A)
    motion_field_color_A = plot_motion_field_color(mvs_A)
    cv2.imwrite(f"{base_filename}_A_3_motion.png", motion_field_color_A)
    
    # 儲存演算法 B 的結果
    cv2.imwrite(f"{base_filename}_B_2_predicted.png", pred_B)
    motion_field_color_B = plot_motion_field_color(mvs_B, white_bg=True)
    cv2.imwrite(f"{base_filename}_B_3_motion.png", motion_field_color_B)
    
    # 儲存演算法 C 的結果
    cv2.imwrite(f"{base_filename}_C_2_predicted.png", pred_C)
    motion_field_color_C = plot_motion_field_color(mvs_C, white_bg=True)
    cv2.imwrite(f"{base_filename}_C_3_motion.png", motion_field_color_C)
    
    print(f"影像結果已儲存至 {base_filename}_*.png")

    # 回傳結果字典
    result_dict = {
        "video": base_filename,
        "method": "A_int",
        "PSNR_dB": float(psnr_A),
        "runtime_sec": float(time_A),
        "frame_w": int(width),
        "frame_h": int(height),
        "block_size": BLOCK_SIZE,
        "search_desc": "full ±32 integer search",
        "machine_info": get_machine_info()
    }
    
    return result_dict


if __name__ == "__main__":
    VIDEO_PATH_1 = "akiyo.y4m"  # akiyo 測試影片
    VIDEO_PATH_2 = "foreman.y4m" # foreman 測試影片

    run_experiment_A(VIDEO_PATH_1)
    run_experiment_A(VIDEO_PATH_2)