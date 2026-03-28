import pyrealsense2 as rs
import numpy as np
import open3d as o3d
import cv2
import copy

class MultiViewCapture:
    def __init__(self):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.depth_scale = None
        self.captured_pcds = []  # 撮影済み点群のリスト
        self.view_count = 0
        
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
    
    def capture_single_view(self):
        """単一視点の点群を取得"""
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        
        # 軽量フィルタ適用
        depth_frame = rs.spatial_filter().process(depth_frame)
        depth_frame = rs.temporal_filter().process(depth_frame)
        
        depth_intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
        
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())
        
        # Open3D点群生成
        depth_o3d = o3d.geometry.Image(depth_image)
        color_o3d = o3d.geometry.Image(color_image)
        
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d,
            depth_scale=1.0/self.depth_scale,
            depth_trunc=0.5,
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
        # 統計的外れ値除去
        pcd_clean, _ = pcd.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=2.0
        )
        
        # 適度なダウンサンプリング
        pcd_down = pcd_clean.voxel_down_sample(voxel_size=0.003)  # 3mm
        
        return pcd_down
    
    def register_pointclouds(self, source, target, threshold=0.02):
        """2つの点群を位置合わせ"""
        print("点群の位置合わせ中...")
        
        # 法線推定
        source.estimate_normals()
        target.estimate_normals()
        
        # FPFH特徴量計算
        source_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            source, o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=100)
        )
        target_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            target, o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=100)
        )
        
        # 粗い位置合わせ（RANSAC）
        result_ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            source, target, source_fpfh, target_fpfh,
            mutual_filter=True,
            max_correspondence_distance=threshold,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            ransac_n=3,
            checkers=[
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(threshold)
            ],
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999)
        )
        
        # 精密位置合わせ（ICP）
        result_icp = o3d.pipelines.registration.registration_icp(
            source, target, threshold, result_ransac.transformation,
            o3d.pipelines.registration.TransformationEstimationPointToPoint()
        )
        
        print(f"位置合わせ品質（fitness）: {result_icp.fitness:.3f}")
        
        return result_icp.transformation
    
    def remove_table_from_combined(self, pcd):
        """統合点群から机を除去"""
        print("統合点群から机平面除去中...")
        
        plane_model, inliers = pcd.segment_plane(
            distance_threshold=0.01,
            ransac_n=3,
            num_iterations=1000
        )
        
        normal = np.array(plane_model[:3])
        print(f"検出された平面の法線: {normal}")
        
        if normal[2] > 0.7:  # 上向き平面
            object_pcd = pcd.select_by_index(inliers, invert=True)
            print(f"机除去: {len(pcd.points)} -> {len(object_pcd.points)} 点")
            return object_pcd
        
        return pcd
    
    def generate_final_mesh(self, pcd):
        """最終メッシュ生成"""
        print("最終メッシュ生成中...")
        
        # 法線推定
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=0.01, max_nn=30
            )
        )
        
        # 法線方向統一
        pcd.orient_normals_consistent_tangent_plane(k=30)
        
        # 高品質Poissonメッシュ生成
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=10, width=0, scale=1.1, linear_fit=False
        )
        
        print(f"生成されたメッシュ: {len(mesh.vertices)} 頂点, {len(mesh.triangles)} 三角形")
        
        # 低密度領域除去
        vertices_to_remove = densities < np.quantile(densities, 0.05)
        mesh.remove_vertices_by_mask(vertices_to_remove)
        
        # メッシュ平滑化
        mesh = mesh.filter_smooth_laplacian(number_of_iterations=10)
        mesh.compute_vertex_normals()
        
        return mesh
    
    def stop(self):
        self.pipeline.stop()

def main():
    capture = MultiViewCapture()
    capture.start()
    
    print("\n=== 複数視点3Dスキャン ===")
    print("推奨撮影手順:")
    print("1. 正面から撮影")
    print("2. カメラまたは物体を30-45度回転")
    print("3. 左側面から撮影")
    print("4. さらに回転して背面から撮影")
    print("5. 右側面から撮影")
    print("6. 必要に応じて上方から撮影")
    print()
    print("操作:")
    print("- スペースキー: 現在の視点を撮影")
    print("- c: 撮影完了・統合処理開始")
    print("- r: 撮影リセット")
    print("- q: 終了")
    
    try:
        while True:
            # リアルタイムプレビュー
            pcd, color_image = capture.capture_single_view()
            
            # 情報表示
            info_text = f"Views captured: {capture.view_count}"
            cv2.putText(color_image, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow('Multi-View Capture', color_image)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):  # 撮影
                print(f"\n--- 視点 {capture.view_count + 1} 撮影中 ---")
                
                pcd, _ = capture.capture_single_view()
                print(f"点群取得: {len(pcd.points)} 点")
                
                if len(pcd.points) < 1000:
                    print("点群が少なすぎます。物体をカメラに近づけてください。")
                    continue
                
                # 前処理
                pcd_clean = capture.preprocess_pointcloud(pcd)
                
                # 撮影済みリストに追加
                capture.captured_pcds.append(pcd_clean)
                capture.view_count += 1
                
                print(f"視点 {capture.view_count} 保存完了")
                print("物体またはカメラを回転させて次の角度から撮影してください")
                
            elif key == ord('c'):  # 統合処理
                if len(capture.captured_pcds) < 2:
                    print("少なくとも2つの視点が必要です")
                    continue
                
                print(f"\n=== {len(capture.captured_pcds)}視点の統合処理開始 ===")
                
                # 最初の点群をベースとして使用
                combined_pcd = copy.deepcopy(capture.captured_pcds[0])
                
                # 残りの点群を順次位置合わせして統合
                for i in range(1, len(capture.captured_pcds)):
                    print(f"視点 {i+1} を統合中...")
                    
                    source = capture.captured_pcds[i]
                    transformation = capture.register_pointclouds(source, combined_pcd)
                    
                    # 変換適用
                    source.transform(transformation)
                    
                    # 統合
                    combined_pcd += source
                
                print(f"統合完了: {len(combined_pcd.points)} 点")
                
                # 重複点除去
                combined_pcd = combined_pcd.voxel_down_sample(voxel_size=0.002)
                print(f"重複除去後: {len(combined_pcd.points)} 点")
                
                # 机除去
                object_pcd = capture.remove_table_from_combined(combined_pcd)
                
                if len(object_pcd.points) < 1000:
                    print("オブジェクトの点群が少なすぎます")
                    continue
                
                # 最終メッシュ生成
                final_mesh = capture.generate_final_mesh(object_pcd)
                
                # 結果表示
                print("\n=== 最終結果表示 ===")
                final_mesh.paint_uniform_color([0.7, 0.7, 0.7])
                o3d.visualization.draw_geometries([final_mesh], 
                                               window_name="Multi-View Reconstructed Object")
                
                # 保存
                save = input("最終メッシュを保存しますか？ (y/n): ")
                if save.lower() == 'y':
                    mesh_filename = f"multiview_object_{capture.view_count}views.ply"
                    stl_filename = f"multiview_object_{capture.view_count}views.stl"
                    
                    o3d.io.write_triangle_mesh(mesh_filename, final_mesh)
                    o3d.io.write_triangle_mesh(stl_filename, final_mesh)
                    
                    print(f"保存完了:")
                    print(f"  PLY形式: {mesh_filename}")
                    print(f"  STL形式: {stl_filename}")
                
            elif key == ord('r'):  # リセット
                capture.captured_pcds.clear()
                capture.view_count = 0
                print("撮影データをリセットしました")
                
            elif key == ord('q'):
                break
                
    finally:
        capture.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
