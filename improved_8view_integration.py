import pyrealsense2 as rs
import numpy as np
import open3d as o3d
import cv2
import copy
from typing import Dict, List, Tuple, Optional

class Improved8ViewCapture:
    def __init__(self):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.depth_scale = None
        
        # 8視点の定義（改善版）
        self.view_definitions = [
            {"id": 1, "name": "Front", "angle": "0°", "instruction": "Capture from front of object", "expected_angle": 0},
            {"id": 2, "name": "Left Side", "angle": "-90°", "instruction": "Capture from left side of object", "expected_angle": -90},
            {"id": 3, "name": "Back", "angle": "180°", "instruction": "Capture from back of object", "expected_angle": 180},
            {"id": 4, "name": "Right Side", "angle": "90°", "instruction": "Capture from right side of object", "expected_angle": 90},
            {"id": 5, "name": "Front Top", "angle": "45°,0°", "instruction": "Capture from front-top 45° angle", "expected_angle": 0},
            {"id": 6, "name": "Left Top", "angle": "45°,-90°", "instruction": "Capture from left-top 45° angle", "expected_angle": -90},
            {"id": 7, "name": "Back Top", "angle": "45°,180°", "instruction": "Capture from back-top 45° angle", "expected_angle": 180},
            {"id": 8, "name": "Right Top", "angle": "45°,90°", "instruction": "Capture from right-top 45° angle", "expected_angle": 90}
        ]
        
        # 視点間の優先順位（隣接する視点を優先）
        self.registration_pairs = [
            (1, 2), (2, 3), (3, 4), (4, 1),  # 水平方向の隣接ペア
            (1, 5), (2, 6), (3, 7), (4, 8),  # 垂直方向のペア
            (5, 6), (6, 7), (7, 8), (8, 5),  # 上部の隣接ペア
        ]
        
        self.captured_views = {}
        self.current_view_index = 0
        
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        
        self.align = rs.align(rs.stream.color)
        
    def start(self):
        profile = self.pipeline.start(self.config)
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        
        print(f"Depth scale: {self.depth_scale}")
        for _ in range(30):
            self.pipeline.wait_for_frames()
        print("Camera ready")
    
    def get_current_view_info(self):
        if self.current_view_index >= len(self.view_definitions):
            return None
        return self.view_definitions[self.current_view_index]
    
    def capture_single_view(self):
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        
        # より強力なフィルタリング（decimation_filterは削除）
        depth_frame = rs.spatial_filter().process(depth_frame)
        depth_frame = rs.temporal_filter().process(depth_frame)
        depth_frame = rs.hole_filling_filter().process(depth_frame)
        
        depth_intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
        
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())
        
        depth_o3d = o3d.geometry.Image(depth_image)
        color_o3d = o3d.geometry.Image(color_image)
        
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d,
            depth_scale=1.0/self.depth_scale,
            depth_trunc=0.8,  # 距離制限を少し緩める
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
        """改善された点群前処理"""
        # より厳密な外れ値除去
        pcd_clean, _ = pcd.remove_statistical_outlier(
            nb_neighbors=30, std_ratio=1.5
        )
        
        # 適応的なダウンサンプリング
        pcd_down = pcd_clean.voxel_down_sample(voxel_size=0.002)
        
        # 法線の計算
        pcd_down.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=0.01, max_nn=30
            )
        )
        
        return pcd_down
    
    def robust_registration(self, source: o3d.geometry.PointCloud, 
                          target: o3d.geometry.PointCloud, 
                          threshold: float = 0.01) -> Tuple[np.ndarray, float]:
        """より堅牢な位置合わせ"""
        
        # より密度の高いFPFH特徴量計算
        source_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            source, o3d.geometry.KDTreeSearchParamHybrid(radius=0.03, max_nn=100)
        )
        target_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            target, o3d.geometry.KDTreeSearchParamHybrid(radius=0.03, max_nn=100)
        )
        
        # RANSAC位置合わせ（改善されたパラメータ）
        result_ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            source, target, source_fpfh, target_fpfh,
            mutual_filter=True,
            max_correspondence_distance=threshold * 3,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            ransac_n=4,
            checkers=[
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(threshold * 2)
            ],
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(500000, 0.999)
        )
        
        # マルチスケールICP
        thresholds = [threshold * 4, threshold * 2, threshold]
        transformation = result_ransac.transformation
        
        for th in thresholds:
            result_icp = o3d.pipelines.registration.registration_icp(
                source, target, th, transformation,
                o3d.pipelines.registration.TransformationEstimationPointToPoint()
            )
            transformation = result_icp.transformation
        
        print(f"Registration fitness: {result_icp.fitness:.3f}, RMSE: {result_icp.inlier_rmse:.4f}")
        return transformation, result_icp.fitness
    
    def progressive_integration(self) -> Optional[o3d.geometry.PointCloud]:
        """段階的な視点統合"""
        print("\n=== Progressive Integration of 8 Views ===")
        
        if len(self.captured_views) < 3:
            print("Insufficient views captured (minimum 3 required)")
            return None
        
        # 変換行列を記録
        transformations = {view_id: np.eye(4) for view_id in self.captured_views.keys()}
        registration_success = {}
        
        # 1. 隣接視点のペア位置合わせ
        print("Phase 1: Pairwise registration of adjacent views")
        for source_id, target_id in self.registration_pairs:
            if source_id not in self.captured_views or target_id not in self.captured_views:
                continue
                
            source_pcd = copy.deepcopy(self.captured_views[source_id])
            target_pcd = copy.deepcopy(self.captured_views[target_id])
            
            transformation, fitness = self.robust_registration(source_pcd, target_pcd)
            
            # より厳しい閾値を使用
            if fitness > 0.6:
                registration_success[(source_id, target_id)] = {
                    'transformation': transformation,
                    'fitness': fitness
                }
                print(f"✓ Views {source_id}-{target_id}: fitness={fitness:.3f}")
            else:
                print(f"✗ Views {source_id}-{target_id}: fitness={fitness:.3f} - failed")
        
        # 2. グローバル最適化（簡易版）
        print("Phase 2: Global optimization")
        reference_id = 1  # Frontを基準とする
        optimized_transformations = self.optimize_global_poses(
            reference_id, registration_success, transformations
        )
        
        # 3. 点群の統合
        print("Phase 3: Point cloud integration")
        combined_pcd = o3d.geometry.PointCloud()
        
        for view_id, pcd in self.captured_views.items():
            transformed_pcd = copy.deepcopy(pcd)
            transformed_pcd.transform(optimized_transformations[view_id])
            combined_pcd += transformed_pcd
            print(f"View {view_id} integrated")
        
        # 重複点の除去
        combined_pcd = combined_pcd.voxel_down_sample(voxel_size=0.001)
        print(f"Final point count: {len(combined_pcd.points)}")
        
        return combined_pcd
    
    def optimize_global_poses(self, reference_id: int, 
                            registration_success: Dict, 
                            initial_transforms: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        """グローバルポーズ最適化（簡易版）"""
        
        optimized = copy.deepcopy(initial_transforms)
        
        # 基準視点は変換なし
        optimized[reference_id] = np.eye(4)
        
        # BFS的にポーズを伝播
        visited = {reference_id}
        queue = [reference_id]
        
        while queue:
            current_id = queue.pop(0)
            
            for (source_id, target_id), reg_data in registration_success.items():
                if source_id == current_id and target_id not in visited:
                    optimized[target_id] = optimized[current_id] @ reg_data['transformation']
                    visited.add(target_id)
                    queue.append(target_id)
                    print(f"Pose propagated: {current_id} -> {target_id}")
                    
                elif target_id == current_id and source_id not in visited:
                    # 逆変換を適用
                    inv_transform = np.linalg.inv(reg_data['transformation'])
                    optimized[source_id] = optimized[current_id] @ inv_transform
                    visited.add(source_id)
                    queue.append(source_id)
                    print(f"Pose propagated: {current_id} -> {source_id} (inverse)")
        
        return optimized
    
    def validate_integration_quality(self, combined_pcd: o3d.geometry.PointCloud) -> bool:
        """統合品質の検証"""
        print("Validating integration quality...")
        
        # 点群密度の確認
        if len(combined_pcd.points) < 5000:
            print("Warning: Low point density")
            return False
        
        # 外れ値の確認
        _, inlier_indices = combined_pcd.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=2.0
        )
        outlier_ratio = 1 - len(inlier_indices) / len(combined_pcd.points)
        
        if outlier_ratio > 0.3:
            print(f"Warning: High outlier ratio ({outlier_ratio:.2f})")
            return False
        
        print(f"✓ Integration quality validated (outlier ratio: {outlier_ratio:.2f})")
        return True
    
    def remove_table_plane(self, pcd):
        """改善されたテーブル面除去"""
        print("Removing table plane...")
        
        # より厳密な平面検出
        plane_model, inliers = pcd.segment_plane(
            distance_threshold=0.005,  # より厳密な閾値
            ransac_n=3,
            num_iterations=2000
        )
        
        normal = np.array(plane_model[:3])
        
        # 水平面の検出（法線がZ軸方向）
        if abs(normal[2]) > 0.8:
            object_pcd = pcd.select_by_index(inliers, invert=True)
            print(f"Table removed: {len(pcd.points)} -> {len(object_pcd.points)} points")
            return object_pcd
        
        print("No horizontal plane detected")
        return pcd
    
    def generate_final_mesh(self, pcd):
        """改善されたメッシュ生成"""
        print("Generating final mesh...")
        
        # より精密な法線計算
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=0.008, max_nn=30
            )
        )
        
        pcd.orient_normals_consistent_tangent_plane(k=20)
        
        # Poisson再構成（高品質設定）
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=11, width=0, scale=1.05, linear_fit=False
        )
        
        print(f"Generated mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")
        
        # より保守的な密度フィルタリング
        vertices_to_remove = densities < np.quantile(densities, 0.02)
        mesh.remove_vertices_by_mask(vertices_to_remove)
        
        # メッシュのクリーニング
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_duplicated_vertices()
        mesh.remove_non_manifold_edges()
        
        # 適度な平滑化
        mesh = mesh.filter_smooth_laplacian(number_of_iterations=5)
        mesh.compute_vertex_normals()
        
        return mesh
    
    def stop(self):
        self.pipeline.stop()

# メイン実行部分は元のコードとほぼ同じですが、integrate_all_viewsをprogressive_integrationに変更
def main():
    capture = Improved8ViewCapture()
    capture.start()
    
    print("\n=== Improved 8-View Fixed Capture System ===")
    print("Capture from 8 predefined viewpoints with enhanced integration")
    print("\nPlanned views:")
    for view in capture.view_definitions:
        print(f"  {view['id']}. {view['name']} ({view['angle']})")
    
    print("\nControls:")
    print("- SPACE: Capture current view")
    print("- s: Skip current view")  
    print("- Auto integration after all views")
    print("- q: Quit")
    
    try:
        while True:
            current_view = capture.get_current_view_info()
            
            if current_view is None:
                print("\n=== All views captured ===")
                
                if len(capture.captured_views) < 3:
                    print("Too few views captured (minimum 3 required)")
                    break
                
                # 改善された統合処理
                combined_pcd = capture.progressive_integration()
                
                if combined_pcd is None:
                    print("Integration failed")
                    break
                
                # 品質検証
                if not capture.validate_integration_quality(combined_pcd):
                    print("Integration quality check failed")
                    save_anyway = input("Continue anyway? (y/n): ")
                    if save_anyway.lower() != 'y':
                        break
                
                object_pcd = capture.remove_table_plane(combined_pcd)
                
                if len(object_pcd.points) < 1000:
                    print("Insufficient object points")
                    break
                
                final_mesh = capture.generate_final_mesh(object_pcd)
                
                print("\n=== Improved 8-View Integration Result ===")
                o3d.visualization.draw_geometries([final_mesh], 
                                               window_name="Improved 8-View Reconstructed Object")
                
                save = input("Save final mesh? (y/n): ")
                if save.lower() == 'y':
                    mesh_filename = "improved_8view_object_mesh.ply"
                    stl_filename = "improved_8view_object_mesh.stl"
                    
                    o3d.io.write_triangle_mesh(mesh_filename, final_mesh)
                    o3d.io.write_triangle_mesh(stl_filename, final_mesh)
                    
                    print(f"Saved:")
                    print(f"  PLY: {mesh_filename}")
                    print(f"  STL: {stl_filename}")
                
                break
            
            pcd, color_image = capture.capture_single_view()
            
            # 情報表示
            info_lines = [
                f"View {current_view['id']}/8: {current_view['name']}",
                f"Angle: {current_view['angle']}",
                f"Captured: {len(capture.captured_views)}/8",
                current_view['instruction']
            ]
            
            for i, line in enumerate(info_lines):
                y_pos = 30 + i * 25
                cv2.putText(color_image, line, (10, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow('Improved 8-View Fixed Capture', color_image)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):
                print(f"\n--- View {current_view['id']}: {current_view['name']} ---")
                
                pcd, _ = capture.capture_single_view()
                print(f"Points captured: {len(pcd.points)}")
                
                if len(pcd.points) < 1000:
                    print("Too few points. Adjust distance.")
                    continue
                
                pcd_clean = capture.preprocess_pointcloud(pcd)
                
                capture.captured_views[current_view['id']] = pcd_clean
                capture.current_view_index += 1
                
                print(f"✓ View {current_view['id']} captured")
                
                if capture.current_view_index < len(capture.view_definitions):
                    next_view = capture.view_definitions[capture.current_view_index]
                    print(f"Next: View {next_view['id']} - {next_view['instruction']}")
                else:
                    print("All views captured! Starting integration...")
                
            elif key == ord('s'):
                print(f"View {current_view['id']} skipped")
                capture.current_view_index += 1
                
            elif key == ord('q'):
                break
                
    finally:
        capture.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
