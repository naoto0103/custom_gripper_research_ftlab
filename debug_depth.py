import pyrealsense2 as rs
import numpy as np
import cv2

def debug_depth():
    pipeline = rs.pipeline()
    config = rs.config()
    
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    
    try:
        pipeline.start(config)
        print("カメラ開始...")
        
        # 数フレーム安定化
        for _ in range(30):
            pipeline.wait_for_frames()
            
        frames = pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        
        if depth_frame and color_frame:
            depth_data = np.asanyarray(depth_frame.get_data())
            color_data = np.asanyarray(color_frame.get_data())
            
            print(f"深度データ形状: {depth_data.shape}")
            print(f"深度データ型: {depth_data.dtype}")
            print(f"深度最小値: {np.min(depth_data)}")
            print(f"深度最大値: {np.max(depth_data)}")
            print(f"ゼロでない深度点数: {np.count_nonzero(depth_data)}")
            print(f"深度データ例（中央部分）: {depth_data[240:250, 320:330]}")
            
            # 深度値の分布確認
            valid_depths = depth_data[depth_data > 0]
            if len(valid_depths) > 0:
                print(f"有効深度の平均: {np.mean(valid_depths):.1f}mm")
                print(f"有効深度の範囲: {np.min(valid_depths)} - {np.max(valid_depths)}mm")
            else:
                print("有効な深度データがありません")
                
        else:
            print("フレーム取得に失敗")
            
    except Exception as e:
        print(f"エラー: {e}")
    finally:
        pipeline.stop()

if __name__ == "__main__":
    debug_depth()
