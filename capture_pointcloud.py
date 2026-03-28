import pyrealsense2 as rs
import numpy as np
import open3d as o3d
import cv2

class RealSenseCapture:
    def __init__(self):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        
        # 高解像度設定
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        
        # アライメント設定（深度とカラーの位置合わせ）
        self.align = rs.align(rs.stream.color)
        
    def start(self):
        self.pipeline.start(self.config)
        
        # カメラの安定化（最初の数フレームを破棄）
        for _ in range(30):
            self.pipeline.wait_for_frames()
        print("カメラ準備完了")
    
    def capture_single_frame(self):
        frames = self.pipeline.wait_for_frames()
        
        # アライメント適用
        aligned_frames = self.align.process(frames)
        
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        
        if not depth_frame or not color_frame:
            return None
            
        # 内部パラメータ取得
        depth_intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
        
        return {
            'depth': np.asanyarray(depth_frame.get_data()),
            'color': np.asanyarray(color_frame.get_data()),
            'intrinsics': depth_intrinsics
        }
    
    def create_pointcloud(self, frame_data):
        depth_image = frame_data['depth']
        color_image = frame_data['color']
        intrinsics = frame_data['intrinsics']
        
        # Open3D形式に変換
        depth_o3d = o3d.geometry.Image(depth_image)
        color_o3d = o3d.geometry.Image(color_image)
        
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d,
            depth_scale=1000.0,  # RealSenseの深度スケール
            depth_trunc=1.0,     # 1m以内のみ
            convert_rgb_to_intensity=False
        )
        
        # カメラ内部パラメータ設定
        camera_intrinsic = o3d.camera.PinholeCameraIntrinsic(
            intrinsics.width, intrinsics.height,
            intrinsics.fx, intrinsics.fy,
            intrinsics.ppx, intrinsics.ppy
        )
        
        # 点群生成
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd, camera_intrinsic
        )
        
        return pcd
    
    def stop(self):
        self.pipeline.stop()

def main():
    # カメラ初期化
    camera = RealSenseCapture()
    camera.start()
    
    print("操作方法:")
    print("- スペースキー: 点群取得")
    print("- q: 終了")
    
    try:
        while True:
            # プレビュー表示
            frame_data = camera.capture_single_frame()
            if frame_data:
                cv2.imshow('Color Preview', frame_data['color'])
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord(' '):  # スペースキーで取得
                    print("点群取得中...")
                    pcd = camera.create_pointcloud(frame_data)
                    print(f"取得完了: {len(pcd.points)} 点")
                    
                    # 点群表示
                    print("点群を表示中（ウィンドウを閉じると次に進みます）")
                    o3d.visualization.draw_geometries([pcd])
                    
                    # 保存するか確認
                    save = input("点群を保存しますか？ (y/n): ")
                    if save.lower() == 'y':
                        filename = f"pointcloud_{len(pcd.points)}_points.ply"
                        o3d.io.write_point_cloud(filename, pcd)
                        print(f"保存しました: {filename}")
                
                elif key == ord('q'):
                    break
                    
    finally:
        camera.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
