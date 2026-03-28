import pyrealsense2 as rs
import numpy as np
import open3d as o3d
import cv2
import copy

class Fixed8ViewCapture:
    def __init__(self):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.depth_scale = None
        
        # 8視点の定義
        self.view_definitions = [
            {"id": 1, "name": "水平正面", "angle": "0°", "instruction": "物体の正面から撮影"},
            {"id": 2, "name": "水平左側", "angle": "-90°", "instruction": "物体の左側面から撮影"},
            {"id": 3, "name": "水平背面", "angle": "180°", "instruction": "物体の背面から撮影"},
            {"id": 4, "name": "水平右側", "angle": "90°", "instruction": "物体の右側面から撮影"},
            {"id": 5, "name": "上方正面", "angle": "45°,0°", "instruction": "物体の正面上方45°から撮影"},
            {"id": 6, "name": "上方左側", "angle": "45°,-90°", "instruction": "物体の左側上方45°から撮影"},
            {"id": 7, "name": "上方背面", "angle": "45°,180°", "instruction": "物体の背面上方45°から撮影"},
            {"id": 8, "name": "上方右側", "angle": "45°,90°", "instruction": "物体の右側上方45°から撮影"}
        ]
        
        self.captured_views = {}  # 視点IDをキーとした点群辞書
        self.current_view_index = 0
        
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
    
    def get_current_view_info(self):
        """現在撮影すべき視点の情報を取得"""
        if self.current_view_index >= len(self.view_definitions):
            return None
        return self.view_definitions[self.current_view_index]
    
    def capture_single_view(self):
        """単一視点の点群を取得"""
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        
        # フィルタ適用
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
        
        # ダウンサンプリング
        pcd_down = pcd_clean.voxel_down_sample(voxel_size=0.003)
        
        return pcd_down
    
    def register_to_reference(self, source, reference, threshold=0.02):
        """基準視点（正面）に対して位置合わせ"""
        print("位置合わせ中...")
        
        # 法線推定
        source.estimate_normals()
        reference.estimate_normals()
        
        # FPFH特徴量計算
        source_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            source, o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=100)
        )
        reference_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            reference, o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=100)
        )
        
        # RANSAC位置合わせ
        result_ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            source, reference, source_fpfh, reference_fpfh,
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
        
        # ICP精密位置合わせ
        result_icp = o3d.pipelines.registration.registration_icp(
            source, reference, threshold, result_ransac.transformation,
            o3d.pipelines.registration.TransformationEstimationPointToPoint()
        )
        
        print(f"位置合わせ品質: {result_icp.fitness:.3f}")
        return result_icp.transformation, result_icp.fitness
    
    def integrate_all_views(self):
        """全視点を統合"""
        print("\n=== 8視点統合処理開始 ===")
        
        if 1 not in self.captured_views:
            print("基準視点（正面）が撮影されていません")
            return None
        
        # 基準視点（正面）をベースとする
        reference_pcd = copy.deepcopy(self.captured_views[1])
        combined_pcd = copy.deepcopy(reference_pcd)
        
        print("基準視点（正面）を設定")
        
        # 他の視点を順次統合
        for view_id in [2, 3, 4, 5, 6, 7, 8]:
            if view_id not in self.captured_views:
                print(f"視点{view_id}がスキップされました")
                continue
                
            view_info = self.view_definitions[view_id-1]
            print(f"視点{view_id}（{view_info['name']}）を統合中...")
            
            source_pcd = copy.deepcopy(self.captured_views[view_id])
            transformation, fitness = self.register_to_reference(source_pcd, reference_pcd)
            
            if fitness > 0.3:  # 位置合わせ成功の閾値
                source_pcd.transform(transformation)
                combined_pcd += source_pcd
                print(f"✓ 統合成功（fitness: {fitness:.3f}）")
            else:
                print(f"✗ 位置合わせ失敗（fitness: {fitness:.3f}）- スキップ")
        
        print(f"統合完了: {len(combined_pcd.points)} 点")
        
        # 重複点除去
        combined_pcd = combined_pcd.voxel_down_sample(voxel_size=0.002)
        print(f"重複除去後: {len(combined_pcd.points)} 点")
        
        return combined_pcd
    
    def remove_table_plane(self, pcd):
        """机平面除去"""
        print("机平面除去中...")
        
        plane_model, inliers = pcd.segment_plane(
            distance_threshold=0.01,
            ransac_n=3,
            num_iterations=1000
        )
        
        normal = np.array(plane_model[:3])
        
        if normal[2] > 0.7:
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
        
        pcd.orient_normals_consistent_tangent_plane(k=30)
        
        # 高品質Poissonメッシュ
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=10, width=0, scale=1.1, linear_fit=False
        )
        
        print(f"生成メッシュ: {len(mesh.vertices)} 頂点, {len(mesh.triangles)} 三角形")
        
        # 品質向上
        vertices_to_remove = densities < np.quantile(densities, 0.05)
        mesh.remove_vertices_by_mask(vertices_to_remove)
        
        mesh = mesh.filter_smooth_laplacian(number_of_iterations=10)
        mesh.compute_vertex_normals()
        
        return mesh
    
    def stop(self):
        self.pipeline.stop()

def main():
    capture = Fixed8ViewCapture()
    capture.start()
    
    print("\n=== 8視点固定撮影システム ===")
    print("指定された8つの視点から順番に撮影します")
    print("\n撮影予定:")
    for view in capture.view_definitions:
        print(f"  {view['id']}. {view['name']} ({view['angle']})")
    
    print("\n操作:")
    print("- スペースキー: 現在指示されている視点を撮影")
    print("- s: 現在の視点をスキップ")
    print("- 全視点撮影完了後、自動で統合処理")
    print("- q: 終了")
    
    try:
        while True:
            current_view = capture.get_current_view_info()
            
            if current_view is None:
                # 全視点撮影完了 - 統合処理
                print("\n=== 全視点撮影完了 ===")
                
                if len(capture.captured_views) < 3:
                    print("撮影された視点が少なすぎます（最低3視点必要）")
                    break
                
                # 統合処理
                combined_pcd = capture.integrate_all_views()
                
                if combined_pcd is None:
                    print("統合処理に失敗しました")
                    break
                
                # 机除去
                object_pcd = capture.remove_table_plane(combined_pcd)
                
                if len(object_pcd.points) < 1000:
                    print("オブジェクトの点群が不十分です")
                    break
                
                # 最終メッシュ生成
                final_mesh = capture.generate_final_mesh(object_pcd)
                
                # 結果表示
                print("\n=== 8視点統合結果 ===")
                final_mesh.paint_uniform_color([0.7, 0.7, 0.7])
                o3d.visualization.draw_geometries([final_mesh], 
                                               window_name="8-View Reconstructed Object")
                
                # 保存
                save = input("最終メッシュを保存しますか？ (y/n): ")
                if save.lower() == 'y':
                    mesh_filename = "8view_object_mesh.ply"
                    stl_filename = "8view_object_mesh.stl"
                    
                    o3d.io.write_triangle_mesh(mesh_filename, final_mesh)
                    o3d.io.write_triangle_mesh(stl_filename, final_mesh)
                    
                    print(f"保存完了:")
                    print(f"  PLY: {mesh_filename}")
                    print(f"  STL: {stl_filename}")
                
                break
            
            # 現在の撮影指示表示
            pcd, color_image = capture.capture_single_view()
            
            # 画面に情報表示
            info_lines = [
                f"View {current_view['id']}/8: {current_view['name']}",
                f"Angle: {current_view['angle']}",
                f"Captured: {len(capture.captured_views)}/8",
                current_view['instruction']
            ]
            
            for i, line in enumerate(info_lines):
                y_pos = 30 + i * 30
                cv2.putText(color_image, line, (10, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('8-View Fixed Capture', color_image)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):  # 撮影
                print(f"\n--- 視点{current_view['id']}: {current_view['name']} 撮影 ---")
                
                pcd, _ = capture.capture_single_view()
                print(f"点群取得: {len(pcd.points)} 点")
                
                if len(pcd.points) < 1000:
                    print("点群が少なすぎます。距離を調整してください。")
                    continue
                
                # 前処理
                pcd_clean = capture.preprocess_pointcloud(pcd)
                
                # 保存
                capture.captured_views[current_view['id']] = pcd_clean
                capture.current_view_index += 1
                
                print(f"✓ 視点{current_view['id']} 撮影完了")
                
                if capture.current_view_index < len(capture.view_definitions):
                    next_view = capture.view_definitions[capture.current_view_index]
                    print(f"次: 視点{next_view['id']} - {next_view['instruction']}")
                else:
                    print("全視点撮影完了！統合処理を開始します...")
                
            elif key == ord('s'):  # スキップ
                print(f"視点{current_view['id']}をスキップしました")
                capture.current_view_index += 1
                
            elif key == ord('q'):
                break
                
    finally:
        capture.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
