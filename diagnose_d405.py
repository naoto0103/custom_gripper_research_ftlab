import pyrealsense2 as rs
import numpy as np

def diagnose_d405():
    try:
        # デバイス情報の詳細取得
        ctx = rs.context()
        devices = ctx.query_devices()
        
        if len(devices) == 0:
            print("デバイスが見つかりません")
            return
            
        device = devices[0]
        print("=== デバイス情報 ===")
        print(f"名前: {device.get_info(rs.camera_info.name)}")
        print(f"シリアル: {device.get_info(rs.camera_info.serial_number)}")
        print(f"ファームウェア: {device.get_info(rs.camera_info.firmware_version)}")
        print(f"USB型番: {device.get_info(rs.camera_info.usb_type_descriptor)}")
        
        # センサー情報の確認
        print("\n=== 利用可能なセンサー ===")
        for sensor in device.query_sensors():
            print(f"センサー: {sensor.get_info(rs.camera_info.name)}")
            
        # 深度センサーの詳細確認
        print("\n=== 深度センサー設定確認 ===")
        pipeline = rs.pipeline()
        config = rs.config()
        
        # D405用の推奨設定を試す
        try:
            config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            
            profile = pipeline.start(config)
            
            # 深度センサーの設定確認
            depth_sensor = profile.get_device().first_depth_sensor()
            depth_scale = depth_sensor.get_depth_scale()
            print(f"深度スケール: {depth_scale}")
            print(f"深度単位: {1/depth_scale:.1f}mm per unit")
            
            # 深度範囲確認
            depth_stream = profile.get_stream(rs.stream.depth)
            depth_intrinsics = depth_stream.as_video_stream_profile().get_intrinsics()
            print(f"深度解像度: {depth_intrinsics.width}x{depth_intrinsics.height}")
            print(f"焦点距離: fx={depth_intrinsics.fx:.1f}, fy={depth_intrinsics.fy:.1f}")
            
            # 数フレーム取得して実際の深度値を確認
            print("\n=== 実際の深度測定 ===")
            print("カメラの前7-50cmに手を置いてください...")
            
            for i in range(100):  # 安定化
                frames = pipeline.wait_for_frames()
            
            # 中央部分の深度値を測定
            for i in range(10):
                frames = pipeline.wait_for_frames()
                depth_frame = frames.get_depth_frame()
                
                if depth_frame:
                    # 生の深度データ（単位変換前）
                    depth_data = np.asanyarray(depth_frame.get_data())
                    
                    # 中央部分（100x100ピクセル）の深度値
                    center_y, center_x = depth_data.shape[0]//2, depth_data.shape[1]//2
                    center_region = depth_data[center_y-50:center_y+50, center_x-50:center_x+50]
                    
                    valid_depths = center_region[center_region > 0]
                    if len(valid_depths) > 0:
                        raw_depth = np.median(valid_depths)
                        actual_depth = raw_depth * depth_scale * 1000  # mm単位
                        
                        print(f"フレーム {i+1}:")
                        print(f"  生深度値: {raw_depth}")
                        print(f"  実際の距離: {actual_depth:.1f}mm ({actual_depth/10:.1f}cm)")
                    else:
                        print(f"フレーム {i+1}: 有効な深度データなし")
                        
            pipeline.stop()
            
        except Exception as e:
            print(f"パイプライン設定エラー: {e}")
            
    except Exception as e:
        print(f"診断エラー: {e}")

if __name__ == "__main__":
    diagnose_d405()
