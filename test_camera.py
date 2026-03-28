import pyrealsense2 as rs
import numpy as np
import cv2

def test_camera():
    # RealSenseパイプライン設定
    pipeline = rs.pipeline()
    config = rs.config()
    
    # ストリーム設定
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    
    try:
        # パイプライン開始
        pipeline.start(config)
        print("カメラ接続成功！スペースキーで画像保存、qで終了")
        
        while True:
            frames = pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                continue
                
            # 画像データに変換
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            
            # 深度画像の可視化
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_image, alpha=0.03), 
                cv2.COLORMAP_JET
            )
            
            # 画像表示
            cv2.imshow('Color', color_image)
            cv2.imshow('Depth', depth_colormap)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):  # スペースキーで保存
                cv2.imwrite('color_image.jpg', color_image)
                cv2.imwrite('depth_image.jpg', depth_colormap)
                print("画像を保存しました")
            elif key == ord('q'):
                break
                
    except Exception as e:
        print(f"エラー: {e}")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print("カメラテスト終了")

if __name__ == "__main__":
    test_camera()
