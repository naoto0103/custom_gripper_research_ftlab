import pyrealsense2 as rs
import numpy as np
import open3d as o3d
import cv2

class MeshGenerator:
    def __init__(self):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.depth_scale = None
        
        # 高品質設定
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        
        self.align = rs.align(rs.stream.color)
        
    def start(self):
        profile = self.pipeline.start(self.config)
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        
        print(f"深度スケール: {self.depth_scale}")
        for _ in range(30):
            self.pipeline.wait_for_frames()
        print("カメラ準備完了")
    
    def capture_pointcloud(self):
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        
        # フィルタ適用（ノイズ除去）
        depth_frame = rs.decimation_filter(2).process(depth_frame)
        depth_frame = rs.disparity_transform(True).process(depth_frame)
        depth_frame = rs.spatial_filter().process(depth_frame)
        depth_frame = rs.temporal_filter().process(depth_frame)
        depth_frame = rs.disparity_transform(False).process(depth_frame)
        
        depth_intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
        
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())
        
        # Open3D点群生成
        depth_o3d = o3d.geometry.Image(depth_image)
        color_o3d = o3d.geometry.Image(color_image)
        
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d,
            depth_scale=1.0/self.depth_scale,
            depth_trunc=0.5,  # 50cm以内
            convert_rgb_to_intensity=False
        )
        
        camera_intrinsic = o3d.camera.PinholeCameraIntrinsic(
            depth_intrinsics.width, depth_intrinsics.height,
            depth_intrinsics.fx, depth_intrinsics.fy,
            depth_intrinsics.ppx, depth_intrinsics.ppy
        )
        
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd, camera_intrinsic
        )
        
        return pcd, color_image
    
    def preprocess_pointcloud(self, pcd):
        """点群の前処理"""
        print(f"前処理前: {len(pcd.points)} 点")
        
        # 統計的外れ値除去
        pcd_clean, _ = pcd.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=2.0
        )
        print(f"外れ値除去後: {len(pcd_clean.points)} 点")
        
        # ダウンサンプリング
        pcd_down = pcd_clean.voxel_down_sample(voxel_size=0.002)  # 2mm
        print(f"ダウンサンプリング後: {len(pcd_down.points)} 点")
        
        return pcd_down
    
    def remove_table_plane(self, pcd):
        """机平面の除去"""
        print("机平面除去中...")
        
        plane_model, inliers = pcd.segment_plane(
            distance_threshold=0.01,  # 1cm
            ransac_n=3,
            num_iterations=1000
        )
        
        normal = np.array(plane_model[:3])
        print(f"検出された平面の法線: {normal}")
        
        # 上向き平面（机）の場合のみ除去
        if normal[2] > 0.7:  # z軸成分が大きい = ほぼ水平
            object_pcd = pcd.select_by_index(inliers, invert=True)
            print(f"机除去: {len(pcd.points)} -> {len(object_pcd.points)} 点")
            return object_pcd
        else:
            print("水平面が検出されませんでした")
            return pcd
    
    def generate_mesh(self, pcd):
        """メッシュ生成"""
        print("メッシュ生成中...")
        
        # 法線推定
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=0.01, max_nn=30
            )
        )
        
        # 法線の向きを統一
        pcd.orient_normals_consistent_tangent_plane(k=30)
        
        # Poisson Surface Reconstruction
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=9, width=0, scale=1.1, linear_fit=False
        )
        
        print(f"生成されたメッシュ: {len(mesh.vertices)} 頂点, {len(mesh.triangles)} 三角形")
        
        # 低密度領域の除去
        vertices_to_remove = densities < np.quantile(densities, 0.1)
        mesh.remove_vertices_by_mask(vertices_to_remove)
        
        # メッシュの平滑化
        mesh = mesh.filter_smooth_laplacian(number_of_iterations=5)
        mesh.compute_vertex_normals()
        
        return mesh
    
    def stop(self):
        self.pipeline.stop()

def main():
    generator = MeshGenerator()
    generator.start()
    
    print("\n=== 3Dメッシュ生成テスト ===")
    print("1. 机の上に物体を置いてください")
    print("2. カメラから15-30cmの距離に置いてください")
    print("3. スペースキーで撮影・メッシュ生成")
    print("4. qで終了")
    
    try:
        while True:
            # リアルタイムプレビュー
            pcd, color_image = generator.capture_pointcloud()
            cv2.imshow('Color Preview', color_image)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                print("\n=== メッシュ生成開始 ===")
                
                # 点群取得
                pcd, _ = generator.capture_pointcloud()
                print(f"点群取得: {len(pcd.points)} 点")
                
                if len(pcd.points) < 1000:
                    print("点群が少なすぎます。物体をカメラに近づけてください。")
                    continue
                
                # 前処理
                pcd_clean = generator.preprocess_pointcloud(pcd)
                
                # 机除去
                pcd_object = generator.remove_table_plane(pcd_clean)
                
                if len(pcd_object.points) < 500:
                    print("物体の点群が少なすぎます。")
                    continue
                
                # メッシュ生成
                mesh = generator.generate_mesh(pcd_object)
                
                print("\n=== 結果表示 ===")
                
                # 結果の可視化
                mesh.paint_uniform_color([0.7, 0.7, 0.7])
                o3d.visualization.draw_geometries([mesh], window_name="Generated Mesh")
                
                # 保存
                save = input("メッシュを保存しますか？ (y/n): ")
                if save.lower() == 'y':
                    mesh_filename = "object_mesh.ply"
                    stl_filename = "object_mesh.stl"
                    
                    o3d.io.write_triangle_mesh(mesh_filename, mesh)
                    o3d.io.write_triangle_mesh(stl_filename, mesh)
                    
                    print(f"保存完了:")
                    print(f"  PLY形式: {mesh_filename}")
                    print(f"  STL形式: {stl_filename}")
                
            elif key == ord('q'):
                break
                
    finally:
        generator.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
