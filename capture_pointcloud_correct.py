import pyrealsense2 as rs
import numpy as np
import open3d as o3d
import cv2

class RealSenseCapture:
    def __init__(self):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.depth_scale = None
        
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        
        self.align = rs.align(rs.stream.color)
        
    def start(self):
        profile = self.pipeline.start(self.config)
        
        # 正しい深度スケールを取得
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        print(f"取得した深度スケール: {self.depth_scale}")
        print(f"深度単位: {1/self.depth_scale:.1f}mm per unit")
        
        # 安定化
        for _ in range(30):
            self.pipeline.wait_for_frames()
        print("カメラ準備完了")
    
    def capture_single_frame(self):
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        
        if not depth_frame or not color_frame:
            return None
            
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
        
        # 深度データの統計（実際の距離単位）
        valid_depths = depth_image[depth_image > 0]
        actual_depths_mm = valid_depths * self.depth_scale * 1000  # mm単位
        
        print(f"深度データ統計:")
        print(f"  有効点数: {len(valid_depths)}")
        print(f"  実際の距離範囲: {np.min(actual_depths_mm):.1f} - {np.max(actual_depths_mm):.1f}mm")
        print(f"  実際の距離範囲: {np.min(actual_depths_mm)/10:.1f} - {np.max(actual_depths_mm)/10:.1f}cm")
        print(f"  平均距離: {np.mean(actual_depths_mm):.1f}mm ({np.mean(actual_depths_mm)/10:.1f}cm)")
        
        # Open3D形式に変換
        depth_o3d = o3d.geometry.Image(depth_image)
        color_o3d = o3d.geometry.Image(color_image)
        
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d,
            depth_scale=1.0/self.depth_scale,  # 正しい深度スケールを使用
            depth_trunc=0.5,  # 50cm以内（D405の範囲）
            convert_rgb_to_intensity=False
        )
        
        camera_intrinsic = o3d.camera.PinholeCameraIntrinsic(
            intrinsics.width, intrinsics.height,
            intrinsics.fx, intrinsics.fy,
            intrinsics.ppx, intrinsics.ppy
        )
        
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd, camera_intrinsic
        )
        
        print(f"生成された点群: {len(pcd.points)} 点")
        
        return pcd
    
    def stop(self):
        self.pipeline.stop()

def main():
    camera = RealSenseCapture()
    camera.start()
    
    print("\n操作方法:")
    print("- スペースキー: 点群取得")
    print("- q: 終了")
    print("\n※ カメラから7-50cmの範囲に物体を置いて撮影してください")
    
    try:
        while True:
            frame_data = camera.capture_single_frame()
            if frame_data:
                cv2.imshow('Color Preview', frame_data['color'])
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord(' '):
                    print("\n点群取得中...")
                    pcd = camera.create_pointcloud(frame_data)
                    
                    if len(pcd.points) > 0:
                        print("点群を表示中...")
                        o3d.visualization.draw_geometries([pcd])
                        
                        save = input("点群を保存しますか？ (y/n): ")
                        if save.lower() == 'y':
                            filename = f"pointcloud_{len(pcd.points)}_points.ply"
                            o3d.io.write_point_cloud(filename, pcd)
                            print(f"保存しました: {filename}")
                    else:
                        print("点群データが空です")
                
                elif key == ord('q'):
                    break
                    
    finally:
        camera.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
