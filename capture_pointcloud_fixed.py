import pyrealsense2 as rs
import numpy as np
import open3d as o3d
import cv2

class RealSenseCapture:
    def __init__(self):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        
        self.align = rs.align(rs.stream.color)
        
    def start(self):
        self.pipeline.start(self.config)
        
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
        
        print(f"深度データ統計:")
        valid_depths = depth_image[depth_image > 0]
        print(f"  有効点数: {len(valid_depths)}")
        print(f"  深度範囲: {np.min(valid_depths)} - {np.max(valid_depths)}mm")
        print(f"  平均深度: {np.mean(valid_depths):.1f}mm")
        
        # Open3D形式に変換
        depth_o3d = o3d.geometry.Image(depth_image)
        color_o3d = o3d.geometry.Image(color_image)
        
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d,
            depth_scale=1000.0,  # RealSenseの深度スケール（mm単位）
            depth_trunc=20.0,    # 20m以内（前回の1.0から変更）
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
    
    print("操作方法:")
    print("- スペースキー: 点群取得")
    print("- q: 終了")
    
    try:
        while True:
            frame_data = camera.capture_single_frame()
            if frame_data:
                cv2.imshow('Color Preview', frame_data['color'])
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord(' '):
                    print("点群取得中...")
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
